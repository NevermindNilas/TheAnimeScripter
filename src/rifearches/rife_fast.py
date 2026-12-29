"""
The one RIFE 4.x implementation (4.6, 4.15-lite, 4.16-lite, 4.17, 4.18, 4.20,
4.21, 4.22, 4.22-lite, 4.25, 4.25-lite, 4.25-heavy, 4.26, 4.26-heavy,
4.26-ultra).

- CUDA / ROCm / MPS, fp16 and fp32: the variant classes below (_FastIFNet),
  v1 API: cache(), cacheReset(frame), forward(img0, img1, timestep).
- TensorRT: exportArch(variant) (_ExportIFNet), the same blocks and rewrites
  lowered for ONNX; forward(img0, img1, timestep[, f0]).

Load-time transforms (original checkpoints load unchanged): ResConv beta folded
into the conv; ConvTranspose2d(4, 2, 1) tails repacked into Conv2d + a single
PixelShuffle(4); conv0 input channels permuted / zero-padded per the lowering
profile (see _FastIFNet). Forward rewrites -- block inputs concatenated at block
resolution in persistent channels_last buffers, timestep planes sliced, mask and
feature kept at block resolution between blocks, warps sampled only where the
next block's downsample reads -- are exact in real arithmetic; fp32 matches the
reference arches (IFNet_rife*) to rounding.
"""

import struct
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_scale import pickScale

# -----------------------------------------------------------------------------
# shared modules
# -----------------------------------------------------------------------------


def _conv(
    inPlanes,
    outPlanes,
    kernelSize=3,
    stride=1,
    padding=1,
    dilation=1,
    paddingMode="zeros",
):
    return nn.Sequential(
        nn.Conv2d(
            inPlanes,
            outPlanes,
            kernel_size=kernelSize,
            stride=stride,
            padding=padding,
            padding_mode=paddingMode,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, inplace=True),
    )


_DECONV_MAPPING = {
    (0, 0): [((0, 0), (3, 3)), ((0, 1), (3, 1)), ((1, 0), (1, 3)), ((1, 1), (1, 1))],
    (0, 1): [((0, 1), (3, 2)), ((0, 2), (3, 0)), ((1, 1), (1, 2)), ((1, 2), (1, 0))],
    (1, 0): [((1, 0), (2, 3)), ((1, 1), (2, 1)), ((2, 0), (0, 3)), ((2, 1), (0, 1))],
    (1, 1): [((1, 1), (2, 2)), ((1, 2), (2, 0)), ((2, 1), (0, 2)), ((2, 2), (0, 0))],
}


def _repackDeconv(deconvW, deconvB):
    """ConvTranspose2d(Cin, Cout, 4, 2, 1) -> Conv2d(Cin, 4*Cout, 3, 1, 1)."""
    Cin, Cout, _, _ = deconvW.shape
    device, dtype = deconvW.device, deconvW.dtype
    newK = torch.zeros(4 * Cout, Cin, 3, 3, dtype=dtype, device=device)
    newB = (
        torch.zeros(4 * Cout, dtype=dtype, device=device)
        if deconvB is not None
        else None
    )
    for (s, t), positions in _DECONV_MAPPING.items():
        sub = s * 2 + t
        for (a, b), (ky, kx) in positions:
            newK[sub::4, :, a, b] = deconvW[:, :, ky, kx].t()
        if deconvB is not None:
            newB[sub::4] = deconvB
    return newK, newB


# -----------------------------------------------------------------------------
# depth-to-space
#
# After _repackDeconv a lastconv emits 16*C channels laid out for two nested
# PixelShuffle(2)s: channel (c*4 + 2*i2 + j2)*4 + 2*i1 + j1 lands on output pixel
# (4y + 2*i1 + i2, 4x + 2*j1 + j2). Permuting the conv's output channels at load
# to c*16 + 4a + b turns that into ONE PixelShuffle(4) (ONNX: one DepthToSpace)
# -- math identical, a conv's output channels are independent. One shuffle
# instead of two strided permute-copies on CUDA; one DepthToSpace instead of
# DepthToSpace+Shuffle+DepthToSpace in TensorRT. (A channel order giving a
# coalesced channels_last copy was measured -11..-15% end to end: the strided
# result slowed every consumer.)
# -----------------------------------------------------------------------------


def _d2sPerm(C):
    """perm[dst] = src: repacked 4x4/s2 deconv tail -> single PixelShuffle(4)."""
    perm = [0] * (16 * C)
    for c in range(C):
        for a in range(4):
            for b in range(4):
                i1, i2 = divmod(a, 2)
                j1, j2 = divmod(b, 2)
                perm[c * 16 + 4 * a + b] = (c * 4 + 2 * i2 + j2) * 4 + 2 * i1 + j1
    return perm


def _clView(t):
    """A 1-channel NCHW-contiguous plane re-strided as channels_last (same memory).

    torch.cat emits NCHW as soon as one input does not suggest channels_last, and
    a [N,1,H,W] NCHW tensor never does -- the timestep plane was turning every
    block-input concat NCHW, which cuDNN then copied back to channels_last."""
    if t.dim() == 4 and t.size(1) == 1 and t.is_contiguous():
        n, _, h, w = t.shape
        return t.as_strided((n, 1, h, w), (h * w, 1, w, 1))
    return t


def _isPow2Int(s):
    return s >= 1 and s == int(s) and (int(s) & (int(s) - 1)) == 0


# -----------------------------------------------------------------------------
# fused conv epilogue (CUDA, opt-in: _FastIFNet.enableFusedEpilogue)
#
# cuDNN runs a biased conv as the conv plus a separate in-place bias add, and
# every conv but the tails is followed by LeakyReLU(0.2) (in _ResConv after a
# residual add too): two or three full passes over each activation, ~20% of a
# 1080p pair. One jiterator kernel (NVRTC; torch compiles it once per machine
# and caches it on disk) does the bias add, the residual add and the LeakyReLU
# in one pass. jiterator computes fp16 inputs in float, so each add is rounded
# back to fp16 where the unfused add_/add kernels store it: bit-identical.
# -----------------------------------------------------------------------------

_EPILOGUES: dict = {}


def _epilogues(dtype):
    """(bias+LeakyReLU, bias+residual+LeakyReLU) kernels for fp16 or fp32."""
    kernels = _EPILOGUES.get(dtype)
    if kernels is None:
        if dtype == torch.float16:
            tag = "Half"

            def rnd(e):
                return f"static_cast<float>(at::Half({e}))"
        elif dtype == torch.float32:
            tag = "Float"

            def rnd(e):
                return f"({e})"
        else:
            raise TypeError(f"no fused epilogue for {dtype}")
        biasAdd = rnd("static_cast<float>(y) + static_cast<float>(b)")
        # torch's leaky_relu: x > 0 ? x : x * float(negative_slope)
        leaky = "return v > 0.f ? v : v * 0.2f;"
        create = torch.cuda.jiterator._create_jit_fn
        kernels = (
            create(
                f"template <typename T> T tasBiasLeaky{tag}(T y, T b) "
                f"{{ float v = {biasAdd}; {leaky} }}"
            ),
            create(
                f"template <typename T> T tasBiasResLeaky{tag}(T y, T b, T x) "
                f"{{ float s = {biasAdd}; "
                f"float v = {rnd('s + static_cast<float>(x)')}; {leaky} }}"
            ),
        )
        _EPILOGUES[dtype] = kernels
    return kernels


@torch.no_grad()
def _epiloguesMatch(dtype, device) -> bool:
    """Whether the fused kernels reproduce the unfused ops bit for bit here.

    Probed once per model on channels_last activations with a broadcast bias,
    the layout the blocks run (signed zeros and an fp16 overflow included),
    which also compiles the kernels before any CUDA-graph capture."""
    g = torch.Generator(device="cpu").manual_seed(0)
    y = (torch.randn((2, 24, 9, 11), generator=g) * 300).to(device, dtype)
    x = (torch.randn((2, 24, 9, 11), generator=g) * 300).to(device, dtype)
    b = (torch.randn((24,), generator=g) * 300).to(device, dtype)
    y[0, :, 0] = 0.0
    y[0, :, 1] = -0.0
    y[1, :, 0] = 60000.0
    x[1, :, 0] = 60000.0
    y = y.contiguous(memory_format=torch.channels_last)
    x = x.contiguous(memory_format=torch.channels_last)
    b4 = b.view(1, -1, 1, 1)
    biasLeaky, biasResLeaky = _epilogues(dtype)
    ref = F.leaky_relu(y.clone().add_(b4), 0.2, inplace=True)
    refRes = F.leaky_relu(y.clone().add_(b4) + x, 0.2, inplace=True)
    return torch.equal(biasLeaky(y, b4), ref) and torch.equal(
        biasResLeaky(y, b4, x), refRes
    )


def _convBiasLeaky(conv, x, residual=None):
    """LeakyReLU(0.2)(conv(x) [+ residual]) with the epilogue in one kernel."""
    y = conv._conv_forward(x, conv.weight, None)
    biasLeaky, biasResLeaky = _epilogues(y.dtype)
    b = conv.bias.view(1, -1, 1, 1)
    if residual is None:
        return biasLeaky(y, b)
    return biasResLeaky(y, b, residual)


# -----------------------------------------------------------------------------
# one-pass block-input pack (CUDA, opt-in: _FastIFNet.enableFusedEpilogue)
#
# A block's input parts (warped img|feat per side, timestep plane, mask|feat,
# flow) each fill a 1..9-channel slice of every pixel's 16..32-channel
# channels_last vector, and most come in NCHW, so one copy_ per part was a
# transposing pass over the whole buffer (1x32x1088x1920 fp16 = 134 MB, far
# beyond L2): ~28% of a 1080p pair. One NVRTC kernel per channel layout reads
# every part and writes each pixel's whole vector once. A pure copy.
# -----------------------------------------------------------------------------

_PACK_BLOCK = 128


def _packSource(name, T, cout, ks):
    """Kernel ``name``: parts of ``ks`` channels side by side, then zeros up to
    ``cout``, into one channels_last [N, cout, H, W] buffer. Part strides come
    in at launch (NCHW, channels_last, sliced and broadcast parts alike)."""
    args = "".join(
        f", const {T}* __restrict__ p{i}, int n{i}, int c{i}, int h{i}, int w{i}"
        for i in range(len(ks))
    )
    body = [
        f'extern "C" __global__ void {name}({T}* __restrict__ out, int H, int W{args}) {{',
        "  int x = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (x >= W) return;",
        "  long long y = blockIdx.y, n = blockIdx.z;",
    ]
    o = 0
    for i, k in enumerate(ks):
        body.append(
            f"  const {T}* b{i} = p{i} + n * n{i} + y * h{i} + x * (long long)w{i};"
        )
        body += [f"  {T} v{o + c} = b{i}[{c} * (long long)c{i}];" for c in range(k)]
        o += k
    body += [f"  {T} v{c} = 0;" for c in range(o, cout)]
    body.append(f"  {T}* d = out + ((n * H + y) * W + x) * {cout};")
    esize = 2 if T == "unsigned short" else 4
    if (cout * esize) % 16 == 0:  # buffer base and every pixel 16-byte aligned
        per = 16 // esize
        for q in range(cout // per):
            if esize == 2:
                words = [
                    f"(unsigned)v{q * per + 2 * j} | ((unsigned)v{q * per + 2 * j + 1} << 16)"
                    for j in range(4)
                ]
            else:
                words = [f"__float_as_uint(v{q * per + j})" for j in range(4)]
            body.append(
                f"  reinterpret_cast<uint4*>(d)[{q}] = make_uint4({', '.join(words)});"
            )
    else:
        body += [f"  d[{c}] = v{c};" for c in range(cout)]
    body.append("}")
    return "\n".join(body) + "\n"


_KERNELS: dict = {}


def _cachedKernel(key, build):
    """One compiled kernel per key for the process (eager paths call per frame)."""
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = _KERNELS[key] = build()
    return kernel


def _packKernel(dtype, cout, ks, device):
    return _cachedKernel(
        ("pack", dtype, str(device), cout, tuple(ks)),
        lambda: _buildPackKernel(dtype, cout, ks, device),
    )


def _buildPackKernel(dtype, cout, ks, device):
    if dtype == torch.float16:
        T, tag = "unsigned short", "h"
    elif dtype == torch.float32:
        T, tag = "float", "f"
    else:
        raise TypeError(f"no pack kernel for {dtype}")
    from src.model.nvrtcKernels import compileModule

    name = f"tasPack_{tag}{cout}_" + "_".join(map(str, ks))
    return compileModule(_packSource(name, T, cout, ks), [name], device)[name]


def _packInto(buf, parts):
    """Write ``parts`` side by side into channels_last ``buf`` (zeros after them)
    in one kernel; == one ``buf[:, o:o+k].copy_(part)`` per part."""
    n, cout, h, w = buf.shape
    ks = [p.size(1) for p in parts]
    kernel = _packKernel(buf.dtype, cout, ks, buf.device)
    args = [buf, h, w]
    for p in parts:
        if p.dtype != buf.dtype:
            raise TypeError("pack parts must share the buffer's dtype")
        args.append(p.expand(n, -1, h, w))
        args += list(args[-1].stride())
    kernel(((w + _PACK_BLOCK - 1) // _PACK_BLOCK, h, n), (_PACK_BLOCK, 1, 1), args)
    return buf


@torch.no_grad()
def _packMatches(dtype, device) -> bool:
    """Whether the pack kernel reproduces per-part copy_ here, on the part
    layouts the blocks hand it: channels_last, NCHW, a channel slice, a strided
    plane slice and a batch-broadcast plane, into 16-byte and odd-width vectors."""
    g = torch.Generator(device="cpu").manual_seed(0)

    def rnd(*shape):
        return (torch.randn(shape, generator=g) * 100).to(device, dtype)

    n, h, w = 2, 9, 37
    for ks, cout in (((7, 7, 1, 9, 4), 32), ((3, 4), 7)):
        parts = [
            rnd(n, 7, h, w).contiguous(memory_format=torch.channels_last),
            rnd(n, 9, h, w),
            rnd(1, 1, 2 * h, 2 * w)[:, :, ::2, ::2],
            rnd(n, 13, h, w)[:, 4:],
            rnd(n, 4, h, w),
        ]
        parts = [p[:, :k] for p, k in zip(parts, ks, strict=False)]
        ref = rnd(n, cout, h, w).contiguous(memory_format=torch.channels_last)
        ref[:, sum(ks) :] = 0
        out = torch.full_like(ref, 7.0)
        o = 0
        for p in parts:
            ref[:, o : o + p.size(1)].copy_(p)
            o += p.size(1)
        _packInto(out, parts)
        if not torch.equal(out, ref):
            return False
    return True


# -----------------------------------------------------------------------------
# fused glue kernels (CUDA, opt-in: _FastIFNet.enableFusedEpilogue)
#
# Each replays the exact float arithmetic of the torch CUDA kernels it replaces
# (upsample_bilinear2d, add, addcmul, grid_sampler_2d bilinear/border/
# align_corners=True, sigmoid, lerp), rounding to the tensor dtype wherever
# torch stores an intermediate; _glueMatches checks them bit for bit on this
# device before they are used. What they save is the memory traffic of the
# full-resolution intermediates between those ops.
# -----------------------------------------------------------------------------

_GLUE_SOURCE = r"""
#if TAS_HALF
typedef unsigned short T;
__device__ __forceinline__ float LD(T h) {
  float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ T ST(float f) {
  T h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
typedef float T;
__device__ __forceinline__ float LD(T v) { return v; }
__device__ __forceinline__ T ST(float v) { return v; }
#endif
// the value torch stores for a T tensor computed in float
__device__ __forceinline__ float RT(float v) { return LD(ST(v)); }

// upsample_bilinear2d (align_corners=False, scale given): source row/col
__device__ __forceinline__ void srcIndex(float rscale, int dst, int inSize,
                                         int& i0, int& ip, float& l0, float& l1) {
  float r = __fmaf_rn(rscale, dst + 0.5f, -0.5f);
  r = r < 0.f ? 0.f : r;
  i0 = r;
  ip = (i0 < inSize - 1) ? 1 : 0;
  l1 = r - i0;
  l0 = 1.f - l1;
}

// upsample_bilinear2d_out_frame's
//   h0 * (w0 * a + w1 * b) + h1 * (w0 * c + w1 * d)
// with the contractions libtorch's build compiled it to (fp32-verified): the
// operations are spelled out so no compiler choice can differ
__device__ __forceinline__ float bilerp(float hl0, float hl1, float wl0, float wl1,
                                        float a, float b, float c, float d) {
  float i0 = __fmaf_rn(wl0, a, __fmul_rn(wl1, b));
  float i1 = __fmaf_rn(wl0, c, __fmul_rn(wl1, d));
  return __fmaf_rn(hl0, i0, __fmul_rn(hl1, i1));
}

// grid_sampler_2d bilinear taps, padding border, align_corners=True
struct Taps { int x0, y0; float nw, ne, sw, se; };
__device__ __forceinline__ float sourceCoord(float c, int size) {
  float v = ((c + 1.f) / 2) * (size - 1);
  v = fminf((float)(size - 1), fmaxf(v, 0.f));
  if (v > 2147483646.f || v < -2147483648.f || !isfinite(v)) v = -100.f;
  return v;
}
__device__ __forceinline__ Taps tapsAt(float gx, float gy, int W, int H) {
  float ix = sourceCoord(gx, W), iy = sourceCoord(gy, H);
  Taps t;
  t.x0 = (int)floorf(ix);
  t.y0 = (int)floorf(iy);
  int x1 = t.x0 + 1, y1 = t.y0 + 1;
  t.nw = (x1 - ix) * (y1 - iy);
  t.ne = (ix - t.x0) * (y1 - iy);
  t.sw = (x1 - ix) * (iy - t.y0);
  t.se = (ix - t.x0) * (iy - t.y0);
  return t;
}
__device__ __forceinline__ float sampleAt(const T* q, long long sh, long long sw,
                                          const Taps& t, int W, int H) {
  bool x0in = t.x0 >= 0 && t.x0 < W, x1in = t.x0 + 1 >= 0 && t.x0 + 1 < W;
  bool y0in = t.y0 >= 0 && t.y0 < H, y1in = t.y0 + 1 >= 0 && t.y0 + 1 < H;
  float acc = 0;
  if (y0in && x0in) acc = __fmaf_rn(LD(q[t.y0 * sh + t.x0 * sw]), t.nw, acc);
  if (y0in && x1in) acc = __fmaf_rn(LD(q[t.y0 * sh + (t.x0 + 1) * sw]), t.ne, acc);
  if (y1in && x0in) acc = __fmaf_rn(LD(q[(t.y0 + 1) * sh + t.x0 * sw]), t.sw, acc);
  if (y1in && x1in) acc = __fmaf_rn(LD(q[(t.y0 + 1) * sh + (t.x0 + 1) * sw]), t.se, acc);
  return RT(acc);
}

// flow = [prev +] (up_s(src[:, :4]) [* r]), all [N, 4, H, W] contiguous; src
// strided at block resolution (h1n x w1n), rscale = 1/s.
extern "C" __global__ void tasFlowUp(
    T* __restrict__ out, const T* __restrict__ prev, int hasPrev,
    const T* __restrict__ src, int sn, int sc, int sh, int sw, int h1n, int w1n,
    int H, int W, float rscale, float r, int hasR) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= W) return;
  int y = blockIdx.y;
  long long n = blockIdx.z;
  int h0, hp, w0, wp;
  float hl0, hl1, wl0, wl1;
  srcIndex(rscale, y, h1n, h0, hp, hl0, hl1);
  srcIndex(rscale, x, w1n, w0, wp, wl0, wl1);
  const T* s = src + n * sn;
  long long plane = (long long)H * W;
  long long o = n * 4 * plane + (long long)y * W + x;
  long long r0 = (long long)h0 * sh, r1 = (long long)(h0 + hp) * sh;
  long long c0 = (long long)w0 * sw, c1 = (long long)(w0 + wp) * sw;
  #pragma unroll
  for (int c = 0; c < 4; c++) {
    const T* p = s + (long long)c * sc;
    float val = bilerp(hl0, hl1, wl0, wl1, LD(p[r0 + c0]), LD(p[r0 + c1]),
                       LD(p[r1 + c0]), LD(p[r1 + c1]));
    float v = RT(val);
    if (hasR) v = RT(v * r);
    if (hasPrev) v = RT(LD(prev[o + c * plane]) + v);
    out[o + c * plane] = ST(v);
  }
}

// The last pass at full resolution, from its raw tail conv (channels_last,
// Ct channels at H/4 x W/4, no bias) to the blended frame:
//   fd|mask = depth_to_space_4(conv[:, :80] + bias[:80]); flow = prev + fd
//   out = lerp(warp(img1, flow[2:4]), warp(img0, flow[0:2]), sigmoid(mask))
extern "C" __global__ void tasFinish(
    T* __restrict__ out, const T* __restrict__ prev,
    const T* __restrict__ conv, const T* __restrict__ bias, int Ct,
    const T* __restrict__ bw, float tfx, float tfy,
    const T* __restrict__ img0, int a0c, int a0h, int a0w,
    const T* __restrict__ img1, int a1c, int a1h, int a1w, int H, int W) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= W) return;
  int y = blockIdx.y;
  long long plane = (long long)H * W, pix = (long long)y * W + x;
  const T* cp = conv + ((long long)(y >> 2) * (W >> 2) + (x >> 2)) * Ct;
  int sub = 4 * (y & 3) + (x & 3);
  float f[4];
  #pragma unroll
  for (int c = 0; c < 4; c++) {
    float fd = RT(LD(cp[c * 16 + sub]) + LD(bias[c * 16 + sub]));
    f[c] = RT(LD(prev[c * plane + pix]) + fd);
  }
  float m = RT(LD(cp[64 + sub]) + LD(bias[64 + sub]));
  float bx = LD(bw[pix]), by = LD(bw[plane + pix]);
  Taps t0 = tapsAt(RT(fmaf(f[0], tfx, bx)), RT(fmaf(f[1], tfy, by)), W, H);
  Taps t1 = tapsAt(RT(fmaf(f[2], tfx, bx)), RT(fmaf(f[3], tfy, by)), W, H);
  float g = RT(1.f / (1.f + expf(-m)));
  #pragma unroll
  for (int c = 0; c < 3; c++) {
    float a = sampleAt(img0 + (long long)c * a0c, a0h, a0w, t0, W, H);
    float b = sampleAt(img1 + (long long)c * a1c, a1h, a1w, t1, W, H);
    float v = fabsf(g) < 0.5f ? __fmaf_rn(g, a - b, b) : __fmaf_rn(-(a - b), 1.f - g, a);
    out[c * plane + pix] = ST(v);
  }
}
"""

# One warped block input (any block after the first, following a low-res
# tail), written straight into its channels_last buffer: per output pixel,
#   [warp(src0, flow[0:2]) | warp(src1, flow[2:4])]  (each WP_C channels; at
#   scale s > 1 the bilinear 1/s downsample of the four full-res warps it reads,
#   which is also what the dense and the sparse (_warpDs) paths compute),
#   timestep, upsample(mask|feat) (WP_MF channels), flow (at scale s:
#   downsample(flow, s) * (1/s)), zeros up to WP_COUT.
_WARP_PACK_SOURCE = r"""
extern "C" __global__ void tasWarpPack(
    T* __restrict__ out, int h, int w,
    const T* __restrict__ src0, const T* __restrict__ src1, int ph, int pw,
    const T* __restrict__ flow, const T* __restrict__ bw, float tfx, float tfy,
    const T* __restrict__ ts, int tsh, int tsw,
    const T* __restrict__ mf, int mfc, int mfh, int mfw, int mh, int mw, float mrs) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= w) return;
  int y = blockIdx.y;
  long long plane = (long long)ph * pw;
  float v[WP_COUT];
  // copied channels (timestep; the flow at scale 1) are stored as loaded, so
  // even NaN payloads pass through bit for bit as they do in torch's copy_
  T rawTs, rawF[4] = {0, 0, 0, 0};
#if WP_S == 1
  {
    long long pix = (long long)y * pw + x;
    #pragma unroll
    for (int c = 0; c < 4; c++) rawF[c] = flow[c * plane + pix];
    float f0 = LD(rawF[0]), f1 = LD(rawF[1]), f2 = LD(rawF[2]), f3 = LD(rawF[3]);
    float bx = LD(bw[pix]), by = LD(bw[plane + pix]);
    Taps t0 = tapsAt(RT(fmaf(f0, tfx, bx)), RT(fmaf(f1, tfy, by)), pw, ph);
    Taps t1 = tapsAt(RT(fmaf(f2, tfx, bx)), RT(fmaf(f3, tfy, by)), pw, ph);
    #pragma unroll
    for (int c = 0; c < WP_C; c++) {
      v[c] = sampleAt(src0 + c, (long long)pw * WP_C, WP_C, t0, pw, ph);
      v[WP_C + c] = sampleAt(src1 + c, (long long)pw * WP_C, WP_C, t1, pw, ph);
    }
  }
#else
  {
    int h0, hp, w0, wp;
    float hl0, hl1, wl0, wl1;
    srcIndex((float)WP_S, y, ph, h0, hp, hl0, hl1);
    srcIndex((float)WP_S, x, pw, w0, wp, wl0, wl1);
    long long pix[4] = {(long long)h0 * pw + w0, (long long)h0 * pw + w0 + wp,
                        (long long)(h0 + hp) * pw + w0,
                        (long long)(h0 + hp) * pw + w0 + wp};
    Taps t0[4], t1[4];
    float fl[4][4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      #pragma unroll
      for (int c = 0; c < 4; c++) fl[k][c] = LD(flow[c * plane + pix[k]]);
      float bx = LD(bw[pix[k]]), by = LD(bw[plane + pix[k]]);
      t0[k] = tapsAt(RT(fmaf(fl[k][0], tfx, bx)), RT(fmaf(fl[k][1], tfy, by)), pw, ph);
      t1[k] = tapsAt(RT(fmaf(fl[k][2], tfx, bx)), RT(fmaf(fl[k][3], tfy, by)), pw, ph);
    }
    #pragma unroll
    for (int c = 0; c < WP_C; c++) {
      float a[4], b[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        a[k] = sampleAt(src0 + c, (long long)pw * WP_C, WP_C, t0[k], pw, ph);
        b[k] = sampleAt(src1 + c, (long long)pw * WP_C, WP_C, t1[k], pw, ph);
      }
      v[c] = RT(bilerp(hl0, hl1, wl0, wl1, a[0], a[1], a[2], a[3]));
      v[WP_C + c] = RT(bilerp(hl0, hl1, wl0, wl1, b[0], b[1], b[2], b[3]));
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      float d = RT(bilerp(hl0, hl1, wl0, wl1, fl[0][c], fl[1][c], fl[2][c], fl[3][c]));
      v[2 * WP_C + 1 + WP_MF + c] = RT(d * (1.f / WP_S));
    }
  }
#endif
  rawTs = ts[(long long)y * tsh + (long long)x * tsw];
  {
    int h0, hp, w0, wp;
    float hl0, hl1, wl0, wl1;
    srcIndex(mrs, y, mh, h0, hp, hl0, hl1);
    srcIndex(mrs, x, mw, w0, wp, wl0, wl1);
    long long r0 = (long long)h0 * mfh, r1 = (long long)(h0 + hp) * mfh;
    long long c0 = (long long)w0 * mfw, c1 = (long long)(w0 + wp) * mfw;
    #pragma unroll
    for (int c = 0; c < WP_MF; c++) {
      const T* p = mf + (long long)c * mfc;
      v[2 * WP_C + 1 + c] = RT(bilerp(hl0, hl1, wl0, wl1, LD(p[r0 + c0]), LD(p[r0 + c1]),
                                      LD(p[r1 + c0]), LD(p[r1 + c1])));
    }
  }
  #pragma unroll
  for (int c = 2 * WP_C + 5 + WP_MF; c < WP_COUT; c++) v[c] = 0.f;
  T* d = out + ((long long)y * w + x) * WP_COUT;
#define FL0 (2 * WP_C + 1 + WP_MF)
#define OUTV(c) ((c) == 2 * WP_C ? rawTs \
    : (WP_S == 1 && (c) >= FL0 && (c) < FL0 + 4) ? rawF[((c) - FL0) & 3] : ST(v[(c)]))
#if WP_VEC
  #pragma unroll
  for (int q = 0; q < WP_COUT * (int)sizeof(T) / 16; q++) {
    unsigned u[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
#if TAS_HALF
      u[j] = (unsigned)OUTV(q * 8 + 2 * j) | ((unsigned)OUTV(q * 8 + 2 * j + 1) << 16);
#else
      u[j] = __float_as_uint(OUTV(q * 4 + j));
#endif
    }
    reinterpret_cast<uint4*>(d)[q] = make_uint4(u[0], u[1], u[2], u[3]);
  }
#else
  #pragma unroll
  for (int c = 0; c < WP_COUT; c++) d[c] = OUTV(c);
#endif
}
"""

_GLUE_BLOCK = 128


def _glueKernels(dtype, device):
    """{name: kernel} of _GLUE_SOURCE for fp16 or fp32."""
    return _cachedKernel(
        ("glue", dtype, str(device)), lambda: _buildGlueKernels(dtype, device)
    )


def _buildGlueKernels(dtype, device):
    if dtype not in (torch.float16, torch.float32):
        raise TypeError(f"no glue kernels for {dtype}")
    from src.model.nvrtcKernels import compileModule

    half = int(dtype == torch.float16)
    return compileModule(
        f"#define TAS_HALF {half}\n" + _GLUE_SOURCE, ["tasFlowUp", "tasFinish"], device
    )


def _warpPackKernel(dtype, device, C, MF, COUT, S):
    return _cachedKernel(
        ("warpPack", dtype, str(device), C, MF, COUT, S),
        lambda: _buildWarpPackKernel(dtype, device, C, MF, COUT, S),
    )


def _buildWarpPackKernel(dtype, device, C, MF, COUT, S):
    if dtype not in (torch.float16, torch.float32):
        raise TypeError(f"no glue kernels for {dtype}")
    from src.model.nvrtcKernels import compileModule

    half = int(dtype == torch.float16)
    vec = int(COUT * (2 if half else 4) % 16 == 0)
    head = (
        f"#define TAS_HALF {half}\n#define WP_C {C}\n#define WP_MF {MF}\n"
        f"#define WP_COUT {COUT}\n#define WP_S {S}\n#define WP_VEC {vec}\n"
    )
    source = head + _GLUE_SOURCE + _WARP_PACK_SOURCE
    return compileModule(source, ["tasWarpPack"], device)["tasWarpPack"]


def _warpPack(buf, s, src0, src1, flow, backWarp, tenFlow, ts, mf, r):
    """Fill ``buf`` (channels_last [1, COUT, h, w]) with a dense-warp block's
    input: == _fill of [warp(src0) | warp(src1)] (downsampled by 2 at s == 2),
    the timestep slice ``ts``, upsample(mf, r) and the flow (see tasWarpPack)."""
    _, cout, h, w = buf.shape
    C, MF = src0.size(1), mf.size(1)
    k = _warpPackKernel(buf.dtype, buf.device, C, MF, cout, s)
    ph, pw = flow.shape[-2:]
    args = [buf, h, w, src0, src1, ph, pw, flow, backWarp, *tenFlow]
    ts = ts.expand(1, 1, h, w)
    args += [ts, ts.stride(2), ts.stride(3)]
    args += [mf, *mf.stride()[1:], mf.size(2), mf.size(3), 1.0 / r]
    k(((w + _GLUE_BLOCK - 1) // _GLUE_BLOCK, h, 1), (_GLUE_BLOCK, 1, 1), args)
    return buf


def _flowUp(prev, src, s, r):
    """== [prev +] (upsample(src[:, :4], s) [* r]) as a new [N, 4, H, W] tensor."""
    n, _, h, w = src.shape
    H, W = h * s, w * s
    out = torch.empty((n, 4, H, W), dtype=src.dtype, device=src.device)
    k = _glueKernels(src.dtype, src.device)["tasFlowUp"]
    args = [out, prev if prev is not None else out, int(prev is not None)]
    args += [src, *src.stride(), h, w, H, W, 1.0 / s, float(r), int(r != 1)]
    k(((W + _GLUE_BLOCK - 1) // _GLUE_BLOCK, H, n), (_GLUE_BLOCK, 1, 1), args)
    return out


def _finish(prev, raw, bias, backWarp, tenFlow, img0, img1):
    """The last full-resolution pass from its raw tail conv to the output frame
    (see tasFinish); ``tenFlow`` as host floats."""
    _, _, H, W = prev.shape
    out = torch.empty((1, 3, H, W), dtype=prev.dtype, device=prev.device)
    k = _glueKernels(prev.dtype, prev.device)["tasFinish"]
    args = [out, prev, raw, bias, raw.size(1), backWarp, *tenFlow]
    args += [img0, *img0.stride()[1:], img1, *img1.stride()[1:], H, W]
    k(((W + _GLUE_BLOCK - 1) // _GLUE_BLOCK, H, 1), (_GLUE_BLOCK, 1, 1), args)
    return out


@torch.no_grad()
def _glueMatches(dtype, device) -> bool:
    """Whether tasFlowUp and tasFinish reproduce the torch ops bit for bit here
    (large flows included, so the border clamp and out-of-range taps run)."""
    g = torch.Generator(device="cpu").manual_seed(0)

    def rnd(shape, scale):
        return (torch.randn(shape, generator=g) * scale).to(device, dtype)

    def up(t, r):
        return F.interpolate(
            t, scale_factor=float(r), mode="bilinear", align_corners=False
        )

    H, W = 64, 96
    for s, r, scale in ((16, 1.0, 3.0), (2, 1.0, 300.0), (4, 4.0, 30.0)):
        tmp = rnd((2, 13, H // s, W // s), scale)
        prev = rnd((2, 4, H, W), scale)
        fd = up(tmp[:, :4], s)
        fd = fd if r == 1 else fd * r
        if not torch.equal(_flowUp(prev, tmp, s, r), prev + fd):
            return False
        if not torch.equal(_flowUp(None, tmp, s, r), fd):
            return False
    net = SimpleNamespace(_gridShape=None)
    _FastIFNet._ensureGrid(net, H, W, dtype, device)
    for scale in (3.0, 300.0):
        raw = rnd((1, 208, H // 4, W // 4), scale / 3).contiguous(
            memory_format=torch.channels_last
        )
        bias = rnd((208,), 3.0)
        prev = rnd((1, 4, H, W), scale)
        img0 = rnd((1, 3, H, W), 1.0).contiguous(memory_format=torch.channels_last)
        img1 = rnd((1, 3, H, W), 1.0).contiguous(memory_format=torch.channels_last)
        t = F.pixel_shuffle(raw[:, :80] + bias[:80].view(1, -1, 1, 1), 4)
        flow = prev + t[:, :4]
        wi0 = _FastIFNet._warp(net, img0, flow[:, :2])
        wi1 = _FastIFNet._warp(net, img1, flow[:, 2:4])
        ref = torch.lerp(wi1, wi0, torch.sigmoid(t[:, 4:5]))
        out = _finish(prev, raw, bias, net._backWarp, net._tenFlowHost, img0, img1)
        if not torch.equal(out, ref):
            return False
    return True


_WARP_PACK_OK: dict = {}


@torch.no_grad()
def _warpPackMatches(dtype, device, S, C, MF, cout, mfRatio=2) -> bool:
    """Whether the (S, C, MF, cout) tasWarpPack build reproduces the torch ops
    (warps, 1/S downsample, upsample(mask|feat, mfRatio), the flow part) bit for
    bit here. Cached per build; never call it inside a CUDA-graph capture."""
    key = (dtype, str(device), S, C, MF, cout, mfRatio)
    ok = _WARP_PACK_OK.get(key)
    if ok is not None:
        return ok
    g = torch.Generator(device="cpu").manual_seed(S * 1000 + C * 10 + MF)

    def rnd(shape, scale):
        return (torch.randn(shape, generator=g) * scale).to(device, dtype)

    def up(t, r):
        return F.interpolate(
            t, scale_factor=float(r), mode="bilinear", align_corners=False
        )

    H, W = 8 * max(S, 4) * mfRatio, 12 * max(S, 4) * mfRatio
    net = SimpleNamespace(_gridShape=None)
    _FastIFNet._ensureGrid(net, H, W, dtype, device)
    ok = True
    for flowScale in (30.0, 0.0, 3000.0):
        src0 = rnd((1, C, H, W), 1.0).contiguous(memory_format=torch.channels_last)
        src1 = rnd((1, C, H, W), 1.0).contiguous(memory_format=torch.channels_last)
        flow = rnd((1, 4, H, W), flowScale)
        ts = rnd((1, 1, H, W), 1.0)[:, :, ::S, ::S]
        mf = rnd((1, 4 + MF, H // (mfRatio * S), W // (mfRatio * S)), 3.0)[:, 4:]
        w0 = _FastIFNet._warp(net, src0, flow[:, :2])
        w1 = _FastIFNet._warp(net, src1, flow[:, 2:4])
        fl = flow
        if S > 1:
            w0, w1 = up(w0, 1.0 / S), up(w1, 1.0 / S)
            fl = up(flow, 1.0 / S) * (1.0 / S)
        h, w = H // S, W // S
        ref = torch.zeros((1, cout, h, w), dtype=dtype, device=device)
        ref = ref.contiguous(memory_format=torch.channels_last)
        o = 0
        for part in (w0, w1, ts, up(mf, mfRatio), fl):
            ref[:, o : o + part.size(1)].copy_(part)
            o += part.size(1)
        out = torch.full_like(ref, 7.0)
        args = (src0, src1, flow, net._backWarp, net._tenFlowHost, ts, mf, mfRatio)
        try:
            ok = ok and torch.equal(_warpPack(out, S, *args), ref)
        except Exception:
            ok = False
    _WARP_PACK_OK[key] = ok
    return ok


class _ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=False)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self._betaFolded = False

    def forward(self, x):
        if self._betaFolded:
            return self.relu(self.conv(x) + x)
        return self.relu(self.conv(x) * self.beta + x)

    def foldBeta(self):
        if self._betaFolded:
            return
        with torch.no_grad():
            bf = self.beta.view(-1)
            self.conv.weight.mul_(bf.view(-1, 1, 1, 1))
            self.conv.bias.mul_(bf)
        self._betaFolded = True


class _IFBlock(nn.Module):
    """IFBlock with deconv->Conv2d+depth-to-space rewrite. lastOutCh: 6 or 13."""

    def __init__(self, inPlanes, c=64, lastOutCh=13, convPad="zeros"):
        super().__init__()
        self.conv0 = nn.Sequential(
            _conv(inPlanes, c // 2, 3, 2, 1, paddingMode=convPad),
            _conv(c // 2, c, 3, 2, 1, paddingMode=convPad),
        )
        self.convblock = nn.Sequential(*[_ResConv(c) for _ in range(8)])
        # baseline: ConvTranspose2d(c, 4*lastOutCh, 4, 2, 1) + PixelShuffle(2) -> lastOutCh ch at 4x
        # fast: Conv2d(c, 16*lastOutCh, 3, 1, 1) + one depth-to-space(4) (see _d2sPerm)
        self.lastconv = nn.Conv2d(c, 4 * (4 * lastOutCh), 3, 1, 1)
        self.lastOutCh = lastOutCh
        self.inPlanes = inPlanes
        # input channels after zero-padding (see _FastIFNet._applyLowering)
        self.paddedIn = inPlanes
        # flow scale already folded into lastconv's flow rows at load
        self.flowScale = 1.0
        # set by _FastIFNet.enableFusedEpilogue
        self.fusedEpilogue = False

    def padInput(self, x):
        if x.size(1) < self.paddedIn:
            z = x.new_zeros(
                (x.size(0), self.paddedIn - x.size(1), x.size(2), x.size(3))
            )
            x = torch.cat((x, z), 1)
        return x

    def core(self, x, flowMaskOnly=False):
        """Block-resolution input (already padded) -> lastOutCh channels at block res.

        ``flowMaskOnly`` (the last pass, which reads flow and mask only): on the
        fused path the tail's bias add and depth-to-space then cover just those
        5 channels and the result has 5 channels. The tail conv itself still
        computes every row, so cuDNN runs the same kernel as before."""
        if self.fusedEpilogue:
            for unit in self.conv0:
                x = _convBiasLeaky(unit[0], x)
            for res in self.convblock:
                x = _convBiasLeaky(res.conv, x, residual=x)
            feat = x
        else:
            feat = self.convblock(self.conv0(x))
        if isinstance(self.lastconv, nn.ConvTranspose2d):
            return F.pixel_shuffle(self.lastconv(feat), 2)
        if flowMaskOnly and self.fusedEpilogue and self.lastOutCh > 5:
            # after _d2sPerm, rows c*16 .. c*16+15 make output channel c
            rows = 16 * 5
            conv = self.lastconv
            out = conv._conv_forward(feat, conv.weight, None)[:, :rows]
            return F.pixel_shuffle(out + conv.bias[:rows].view(1, -1, 1, 1), 4)
        return F.pixel_shuffle(self.lastconv(feat), 4)

    def coreRaw(self, x):
        """The fused-epilogue core up to the tail conv, without its bias: the
        raw [N, 16 * lastOutCh, h, w] channels_last output that _finish reads."""
        for unit in self.conv0:
            x = _convBiasLeaky(unit[0], x)
        for res in self.convblock:
            x = _convBiasLeaky(res.conv, x, residual=x)
        return self.lastconv._conv_forward(x, self.lastconv.weight, None)

    def forward(self, x, flow=None, scale=1):
        if scale != 1:
            x = F.interpolate(
                x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
            )
        if flow is not None:
            if scale != 1:
                flow = F.interpolate(
                    flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
                ) * (1.0 / scale)
            x = torch.cat((x, flow), 1)
        return self._tail(x, scale)

    def forwardPrescaled(self, x, scale=1):
        """x is already at block resolution with flow channels appended
        (downsample-then-cat == cat-then-downsample: bilinear is per-channel)."""
        return self._tail(x, scale)

    def _tail(self, x, scale):
        tmp = self.core(self.padInput(x))
        if scale != 1:
            tmp = F.interpolate(
                tmp, scale_factor=scale, mode="bilinear", align_corners=False
            )
        flow_out = tmp[:, :4]
        if scale != self.flowScale:
            flow_out = flow_out * (scale / self.flowScale)
        mask = tmp[:, 4:5]
        if self.lastOutCh >= 13:
            feat_out = tmp[:, 5:]  # 8 ch
            return flow_out, mask, feat_out
        return flow_out, mask


class _Head(nn.Module):
    """Head encoder. midC=16/32, outC=4/8. cnn3 is deconv replaced with Conv2d+PS."""

    def __init__(self, midC=16, outC=4):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, midC, 3, 2, 1)
        self.cnn1 = nn.Conv2d(midC, midC, 3, 1, 1)
        self.cnn2 = nn.Conv2d(midC, midC, 3, 1, 1)
        # baseline: ConvTranspose2d(midC, outC, 4, 2, 1). Repacked: Conv2d(midC, 4*outC, 3, 1, 1) + PS(2)
        self.cnn3 = nn.Conv2d(midC, 4 * outC, 3, 1, 1)
        self.relu = nn.LeakyReLU(0.2, True)
        self.fusedEpilogue = False  # set by _FastIFNet.enableFusedEpilogue

    def forward(self, x, feat=False):
        if self.fusedEpilogue and not feat:
            x = _convBiasLeaky(self.cnn0, x)
            x = _convBiasLeaky(self.cnn1, x)
            x = _convBiasLeaky(self.cnn2, x)
            x3 = self.cnn3(x)
            if not isinstance(self.cnn3, nn.ConvTranspose2d):
                x3 = F.pixel_shuffle(x3, 2)
            return x3
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        x3 = self.cnn3(x)
        if not isinstance(self.cnn3, nn.ConvTranspose2d):
            x3 = F.pixel_shuffle(x3, 2)
        if feat:
            return [x0, x1, x2, x3]
        return x3


class _HeadLite(nn.Module):
    """rife_elexor's encoder: Conv2d(3, 16, s2) -> ConvTranspose2d(16, outC, 4, 2, 1),
    no activation; the deconv is repacked into Conv2d + PixelShuffle(2) like
    _Head.cnn3. Checkpoint keys encode.0.* / encode.1.* map to cnn0 / cnn3."""

    def __init__(self, midC=16, outC=4):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, midC, 3, 2, 1)
        self.cnn3 = nn.Conv2d(midC, 4 * outC, 3, 1, 1)

    def forward(self, x):
        x = self.cnn3(self.cnn0(x))
        if not isinstance(self.cnn3, nn.ConvTranspose2d):
            x = F.pixel_shuffle(x, 2)
        return x


# -----------------------------------------------------------------------------
# generic fast IFNet, parameterized by config
# -----------------------------------------------------------------------------


class _FastIFNet(nn.Module):
    """Generic fast IFNet supporting all RIFE 4.x variants.

    Lowering profile (class attributes, applied at load time / in forward):
        alignIn:   zero-pad every block's input channels to this multiple (zero
                   weight rows), so cuDNN's NHWC fp16 kernels run without their
                   own per-call nhwcAddPadding pass. 1 = off.
        lowResTail: keep a block's mask/feature outputs at block resolution and
                   resample them straight to the next block's resolution instead
                   of upsampling to full res and downsampling again (bilinear,
                   align_corners=False, power-of-two integer factors: the two are
                   equal in exact arithmetic, see _forwardFast).
        sparseWarp: for a next block at scale >= 4, warp only the 2x2 taps its
                   bilinear downsample reads (bit-identical).
        deconvTail: keep the checkpoint's ConvTranspose2d tails (no repack).
        foldFlowScale: fold each block's flow "* scale" into lastconv's flow
                   rows (weight + bias) at load. Scales are powers of two, so this
                   is bit-exact; off under dynamicScale (scale changes per pair).
        sideMajor: block inputs laid out [img0|f0, img1|f1, ...] instead of the
                   checkpoint's [img0, img1, f0, f1, ...] (conv0 input channels
                   permuted at load), so each warped side lands in a block's input
                   with one copy instead of two.

    Config (passed to __init__):
        channels:     list of per-block c (len = numBlocks)
        inPlanesList: list of per-block inPlanes (post-flow concat for non-first)
        lastOutCh:    6 (older) or 13 (newer w/ feat); also sets usesFeat
        hasHead:      True except for rife4.6
        headMidC:     16 or 32
        headOutC:     4 or 8 (ignored if not hasHead)
        scaleBase:    [16,8,4,2,1] (5 blocks), [32,16,8,4,1] (4.25-lite)
                      or [8,4,2,1] (4 blocks)
        maskMode:     "replace" (most) or "add" (rife4.6 only)
        flipViews:    run the pair as four views (as-is, flipped left-right,
                      top-bottom, both) in the batch dimension and average their
                      flows and masks after every block (rife4.26-ultra). Callers
                      still pass one frame pair; the views are made inside.
        finalWarp:    "bilinear" (all others) or "catrom": the last warp of the
                      two frames uses Catmull-Rom on an fp32 grid (rife4.26-ultra)
    """

    alignIn = 8
    lowResTail = True
    sparseWarp = True
    deconvTail = False
    sideMajor = True
    foldFlowScale = True

    def __init__(
        self,
        *,
        channels,
        inPlanesList,
        lastOutCh,
        hasHead,
        headMidC,
        headOutC,
        scaleBase,
        maskMode,
        encoder="head",
        convPad="zeros",
        schedule=None,
        resetAfter=None,
        rescueAt=None,
        rescueMag=40,
        rescueCount=1036800,
        flipViews=False,
        finalWarp="bilinear",
        ensemble=False,
        dynamicScale=False,
        scale=1,
        interpolateFactor=2,
        staticStep=False,
    ):
        super().__init__()
        assert len(channels) == len(inPlanesList)
        if flipViews and ensemble:
            raise ValueError(
                "rife4.26-ultra already averages four flipped views; "
                "--ensemble is not supported with it"
            )
        self.numViews = 4 if flipViews else 1
        self._catrom = finalWarp == "catrom"
        if flipViews:
            dynamicScale = False  # the views are captured at one fixed scale
            # per-view sign of (x0, y0, x1, y1) after the view's flip: identity,
            # left-right (x negated), top-bottom (y negated), both
            signs = torch.tensor(
                [[1, 1, 1, 1], [-1, 1, -1, 1], [1, -1, 1, -1], [-1, -1, -1, -1]],
                dtype=torch.float32,
            ).view(4, 4, 1, 1)
            self.register_buffer("_viewSigns", signs, persistent=False)
        self._pixGrid = None
        # pass i runs blocks[schedule[i]] at scale_list[i]; every variant but
        # rife_elexor runs each block once, coarse to fine
        self.schedule = (
            list(schedule) if schedule is not None else list(range(len(channels)))
        )
        assert len(self.schedule) == len(scaleBase)
        # rife_elexor restarts the pyramid after pass resetAfter and, after pass
        # rescueAt, keeps the first pyramid's flow when more than rescueCount
        # pixels of it move by more than rescueMag px (side 0)
        self.resetAfter = resetAfter
        self.rescueAt = rescueAt
        self.rescueMag = rescueMag
        self.rescueCount = rescueCount
        if schedule is not None:
            dynamicScale = False  # no dynamic-scale path for scheduled variants
        self._hasHead = hasHead
        self._usesFeat = lastOutCh >= 13
        self._maskMode = maskMode
        self._headOutC = headOutC if hasHead else 0
        self._encoderType = encoder

        for i, (cin, c) in enumerate(zip(inPlanesList, channels, strict=False)):
            setattr(
                self,
                f"block{i}",
                _IFBlock(cin, c=c, lastOutCh=lastOutCh, convPad=convPad),
            )
        self.blocks = [getattr(self, f"block{i}") for i in range(len(channels))]

        if hasHead and encoder == "lite":
            self.encode = _HeadLite(midC=headMidC, outC=headOutC)
        elif hasHead:
            self.encode = _Head(midC=headMidC, outC=headOutC)
        else:
            self.encode = None

        # kept so forward() can rebuild scale_list when dynamicScale re-picks the
        # scale per frame; scale_list itself is overwritten in that case.
        self._scaleBase = tuple(scaleBase)
        self.scale_list = [s / scale for s in scaleBase]
        self.ensemble = ensemble
        self.dynamicScale = dynamicScale
        self.interpolateFactor = interpolateFactor
        self.staticStep = staticStep
        if self.staticStep:
            self.timesteps = None
        self.counter = 1

        self.f0 = None
        self.f1 = None

        self._backWarp = None
        self._tenFlow = None
        self._gridShape = None
        self._pendingDeconvWeights = {}
        self._repacked = False
        self._lowered = False
        # persistent channels_last block-input buffers, keyed by shape; their
        # zero pad channels are written once at allocation
        self._inBufs = {}
        # set by enableFusedEpilogue: _fill/prepare write each block input in
        # one kernel instead of one copy_ per part
        self.fusedPack = False
        # set by enableFusedEpilogue: flow upsample-accumulate and the last
        # pass's finish (flow, warps, blend) as single kernels
        self.fusedGlue = False
        self._latticeGrids = {}

    # ---- weight loading / repack -------------------------------------------

    def load_state_dict(self, stateDict, strict=True):
        remapped = {}
        for k, v in stateDict.items():
            nk = k
            if self._encoderType == "lite":
                if k.startswith("encode.0."):
                    nk = k.replace("encode.0.", "encode.cnn0.", 1)
                elif k.startswith("encode.1."):
                    nk = k.replace("encode.1.", "encode.cnn3.", 1)
                k = nk
            if k.endswith(".lastconv.0.weight") or k.endswith(".lastconv.0.bias"):
                nk = k.replace(".lastconv.0.", ".lastconvRaw.")
            remapped[nk] = v
        cleaned = {}
        for k, v in remapped.items():
            if (
                ".lastconvRaw." in k
                or k == "encode.cnn3.weight"
                or k == "encode.cnn3.bias"
            ):
                self._pendingDeconvWeights[k] = v
            else:
                cleaned[k] = v
        missing, unexpected = super().load_state_dict(cleaned, strict=False)
        self._repackDeconvs()
        self._applyLowering()
        return type("R", (), {"missing_keys": missing, "unexpected_keys": unexpected})()

    @torch.no_grad()
    def _applyLowering(self):
        """Load-time weight transforms of the lowering profile (once per load)."""
        if self._lowered:
            return
        for i, blk in enumerate(self.blocks):
            if not isinstance(blk.lastconv, nn.ConvTranspose2d):
                perm = torch.tensor(_d2sPerm(blk.lastOutCh), dtype=torch.long)
                blk.lastconv.weight.data = blk.lastconv.weight.data[perm].contiguous()
                blk.lastconv.bias.data = blk.lastconv.bias.data[perm].contiguous()
            conv = blk.conv0[0][0]
            e = self._headOutC
            if self.sideMajor and e:
                perm = (
                    [0, 1, 2]
                    + list(range(6, 6 + e))
                    + [3, 4, 5]
                    + list(range(6 + e, 6 + 2 * e))
                    + list(range(6 + 2 * e, conv.in_channels))
                )
                conv.weight.data = conv.weight.data[:, perm].contiguous()
            pad = (-conv.in_channels) % self.alignIn
            if pad:
                w = conv.weight.data
                conv.weight.data = torch.cat(
                    (w, w.new_zeros((w.size(0), pad, *w.shape[2:]))), 1
                ).contiguous()
                conv.in_channels += pad
            blk.paddedIn = conv.in_channels
            uses = [j for j, b in enumerate(self.schedule) if b == i]
            s = float(self.scale_list[uses[0]]) if len(uses) == 1 else 1.0
            if (
                self.foldFlowScale
                and not self.dynamicScale
                and not isinstance(blk.lastconv, nn.ConvTranspose2d)
                and s != 1
            ):
                # after _d2sPerm, output channel c*16 + k lands on channel c of
                # the shuffled tail: rows 0..63 are the 4 flow channels
                blk.lastconv.weight.data[:64] *= s
                blk.lastconv.bias.data[:64] *= s
                blk.flowScale = s
        self._lowered = True

    def _repackDeconvs(self):
        prefixes = set()
        for k in self._pendingDeconvWeights:
            if k.endswith(".weight"):
                prefixes.add(k[: -len(".weight")])
            elif k.endswith(".bias"):
                prefixes.add(k[: -len(".bias")])
        for pfx in prefixes:
            W = self._pendingDeconvWeights[pfx + ".weight"]
            b = self._pendingDeconvWeights.get(pfx + ".bias")
            if self.deconvTail:
                # keep the checkpoint's ConvTranspose2d(4, 2, 1) as-is
                deconv = nn.ConvTranspose2d(W.size(0), W.size(1), 4, 2, 1)
                with torch.no_grad():
                    deconv.weight.data.copy_(W)
                    deconv.bias.data.copy_(b)
                if pfx == "encode.cnn3":
                    self.encode.cnn3 = deconv
                else:
                    getattr(self, pfx.split(".")[0]).lastconv = deconv
                continue
            newK, newB = _repackDeconv(W, b)
            if pfx == "encode.cnn3":
                target = self.encode.cnn3
            elif pfx.endswith(".lastconvRaw"):
                blkName = pfx.split(".")[0]
                target = getattr(self, blkName).lastconv
            else:
                raise RuntimeError(f"unknown deconv prefix: {pfx}")
            with torch.no_grad():
                target.weight.data.copy_(newK.to(target.weight.dtype))
                if b is not None:
                    target.bias.data.copy_(newB.to(target.bias.dtype))
        self._pendingDeconvWeights = {}

    def repackWeights(self):
        if self._repacked:
            return
        for m in self.modules():
            if isinstance(m, _ResConv):
                m.foldBeta()
        self._repacked = True

    @torch.no_grad()
    def enableFusedEpilogue(self):
        """CUDA runtime path (RifeCuda): fused conv epilogues, and a last pass
        that finishes only the flow and mask channels it is read for.

        Also the one-pass block-input pack (``fusedPack``, see _packInto),
        which needs NVRTC but not jiterator and is enabled on its own probe.

        Call once the weights are loaded and repacked (ResConv beta folded).
        Bit-identical to the unfused ops; a probe checks the kernels on this
        device first. Returns whether the epilogue was enabled. Never enabled
        for export (_ExportIFNet), MPS or ROCm, which keep the plain ops."""
        p = next(self.parameters())
        if (
            not p.is_cuda
            or torch.version.hip is not None
            or p.dtype not in (torch.float16, torch.float32)
            or not self._repacked
        ):
            return False
        try:
            self.fusedPack = _packMatches(p.dtype, p.device)
        except Exception:  # no NVRTC, or a kernel that does not compile
            self.fusedPack = False
        try:
            self.fusedGlue = _glueMatches(p.dtype, p.device)
        except Exception:
            self.fusedGlue = False
        if not hasattr(torch.cuda, "jiterator"):
            return False
        try:
            if not _epiloguesMatch(p.dtype, p.device):
                return False
        except Exception:  # no NVRTC, or a kernel that does not compile
            return False
        for blk in self.blocks:
            blk.fusedEpilogue = True
        # Not the encoder under --ensemble: there it costs ~250 MiB more
        # reserved VRAM at 1080p for under 1% fps.
        if isinstance(self.encode, _Head) and not self.ensemble:
            self.encode.fusedEpilogue = True
        return True

    # ---- runtime helpers ---------------------------------------------------

    def _ensureGrid(self, ph, pw, dtype, device):
        key = (ph, pw, dtype, device)
        if self._gridShape == key:
            return
        hMul = 2.0 / (pw - 1)
        vMul = 2.0 / (ph - 1)
        self._tenFlow = torch.tensor([hMul, vMul], dtype=dtype, device=device).view(
            1, 2, 1, 1
        )

        # the same values as host floats, for kernel arguments (no device sync,
        # no tensor: export traces this method)
        # (double -> float -> dtype, the rounding torch.tensor applies)
        def rounded(v):
            v = struct.unpack("f", struct.pack("f", v))[0]
            if dtype == torch.float16:
                v = struct.unpack("e", struct.pack("e", v))[0]
            return v

        self._tenFlowHost = (rounded(hMul), rounded(vMul))
        bx32 = (
            torch.linspace(-1.0, 1.0, pw, device=device, dtype=torch.float32)
            .view(1, 1, 1, -1)
            .expand(-1, -1, ph, -1)
        )
        by32 = (
            torch.linspace(-1.0, 1.0, ph, device=device, dtype=torch.float32)
            .view(1, 1, -1, 1)
            .expand(-1, -1, -1, pw)
        )
        self._backWarp = torch.cat([bx32, by32], dim=1).to(dtype=dtype)
        self._gridShape = key

    def _warp(self, inp, flow2):
        # addcmul fuses backWarp + flow*tenFlow into one elementwise pass
        grid = torch.addcmul(self._backWarp, flow2, self._tenFlow).permute(0, 2, 3, 1)
        return F.grid_sample(
            inp, grid, mode="bilinear", padding_mode="border", align_corners=True
        )

    # ---- flip views (flipViews) ---------------------------------------------

    @staticmethod
    def _flip(x, dims):
        """torch.flip, exported as a reversed-index Gather: the negative-step
        Slice torch.flip exports to breaks OpenVINO's shape inference on the
        dynamic height/width axes. Same values either way."""
        if not torch.onnx.is_in_onnx_export():
            return torch.flip(x, dims)
        for d in dims:
            n = x.shape[d]
            x = torch.index_select(x, d, torch.arange(n - 1, -1, -1, device=x.device))
        return x

    def _views(self, x):
        """[1,C,H,W] frame -> its views in the batch: as-is, flipped
        left-right, top-bottom, both. Identity when flipViews is off."""
        if self.numViews == 1:
            return x
        f = self._flip
        return torch.cat((x, f(x, (3,)), f(x, (2,)), f(x, (2, 3))))

    def _flipEach(self, x):
        """Apply each view's own flip to its batch row (an involution: it maps
        a view into the identity frame and back)."""
        f = self._flip
        return torch.cat((x[0:1], f(x[1:2], (3,)), f(x[2:3], (2,)), f(x[3:4], (2, 3))))

    def _consensus(self, flow, mask, maskHasFeat):
        """Average the views' flows and blend masks in the identity frame and
        hand every view the average, mapped back into its own frame.

        A flipped view's flow is flipped back and its mirrored components
        negated (_viewSigns). Only mask channel 0 is averaged: when the low-res
        tail keeps mask|feat together, each view keeps its own feature. No-op
        unless flipViews."""
        if self.numViews == 1:
            return flow, mask
        signs = self._viewSigns.to(flow.dtype)
        avg = (self._flipEach(flow) * signs).mean(0, keepdim=True)
        flow = self._flipEach(avg.expand_as(flow)) * signs
        m = mask[:, :1] if maskHasFeat else mask
        mAvg = self._flipEach(m).mean(0, keepdim=True)
        m = self._flipEach(mAvg.expand_as(m))
        mask = torch.cat((m, mask[:, 1:]), 1) if maskHasFeat else m
        return flow, mask

    def _bilinear(self, inp, grid):
        """Bilinear border sample for the Catmull-Rom taps (the export profile
        routes it through its own sampler, decomposed for OpenVINO)."""
        return F.grid_sample(
            inp, grid, mode="bilinear", padding_mode="border", align_corners=True
        )

    def _ensurePixGrid(self, ph, pw, device):
        """fp32 pixel coordinates (align_corners=True convention) for catrom."""
        key = (ph, pw, device)
        if self._pixGrid is None or self._pixGrid[0] != key:
            xs = torch.arange(pw, device=device, dtype=torch.float32).view(1, 1, 1, pw)
            ys = torch.arange(ph, device=device, dtype=torch.float32).view(1, 1, ph, 1)
            self._pixGrid = (key, xs.expand(1, 1, ph, pw), ys.expand(1, 1, ph, pw))
        return self._pixGrid[1], self._pixGrid[2]

    def _catromWarp(self, img, flow2):
        """Backward warp with Catmull-Rom (Keys a=-0.5), fp32, border clamp.

        Exactly separable Catmull-Rom built from 9 bilinear grid_samples: per
        axis the two inner taps (weights > 0) merge into one bilinear fetch at
        their weighted offset, the two outer taps are fetched at integer
        positions. Plain GridSample, so it exports to TensorRT/DirectML as is."""
        ph, pw = img.shape[-2], img.shape[-1]
        gx, gy = self._ensurePixGrid(ph, pw, img.device)
        sx = gx + flow2[:, 0:1].float()
        sy = gy + flow2[:, 1:2].float()

        def taps(s, n):
            i = torch.floor(s)
            t = s - i
            t2 = t * t
            t3 = t2 * t
            w0 = -0.5 * t3 + t2 - 0.5 * t
            w1 = 1.5 * t3 - 2.5 * t2 + 1
            w2 = -1.5 * t3 + 2 * t2 + 0.5 * t
            w3 = 0.5 * t3 - 0.5 * t2
            w12 = w1 + w2
            pos = (i - 1, i + w2 / w12, i + 2)
            return [p * (2.0 / (n - 1)) - 1.0 for p in pos], (w0, w12, w3)

        xp, xw = taps(sx, pw)
        yp, yw = taps(sy, ph)
        src = img.float()
        out = None
        for py, wy in zip(yp, yw, strict=True):
            # one row of three taps per grid_sample keeps the transient small
            grid = torch.cat([torch.stack((px[:, 0], py[:, 0]), -1) for px in xp])
            row = self._bilinear(src.expand(3, -1, -1, -1), grid)
            acc = row[0:1] * xw[0] + row[1:2] * xw[1] + row[2:3] * xw[2]
            out = acc * wy if out is None else out + acc * wy
        return out

    def _blend(self, img0, img1, flow, mask):
        """Final warp of both frames with the last flow, blended by the mask."""
        if not self._catrom:
            wi0 = self._warp(img0[:, :3], flow[:, :2])
            wi1 = self._warp(img1[:, :3], flow[:, 2:4])
            return torch.lerp(wi1, wi0, torch.sigmoid(mask))
        # Every view holds the same consensus; finish on the identity view.
        wi0 = self._catromWarp(img0[0:1, :3], flow[0:1, :2]).clamp(0, 1)
        wi1 = self._catromWarp(img1[0:1, :3], flow[0:1, 2:4]).clamp(0, 1)
        out = torch.lerp(wi1, wi0, torch.sigmoid(mask[0:1].float()))
        return out.to(img0.dtype)

    def encodeFeatures(self, frame):
        """Encoder features of one frame as the arch caches them (f0/f1): one
        per view. Drivers that re-seed f0 themselves call this, not encode()."""
        return self.encode(self._views(frame[:, :3]))

    def cache(self):
        if self._hasHead and self.f0 is not None and self.f1 is not None:
            self.f0.copy_(self.f1, non_blocking=True)

    def cacheReset(self, frame):
        if self._hasHead:
            self.f0 = self.encodeFeatures(frame)

    # ---- forward -----------------------------------------------------------

    def forward(self, img0, img1, timestep):
        self.prepare(img0, img1)
        return self.flow(img0, img1, timestep)

    def prepare(self, img0, img1):
        """Per-pair work: refresh the encoder features and stage the warp sources.

        Everything here depends only on the frame pair, so a caller emitting
        several frames per pair (--interpolate_factor > 2, motion blur, wide
        --smooth_dedup gaps) runs it once and then flow() once per timestep."""
        img0, img1 = self._views(img0), self._views(img1)
        self._refreshFeatures(img0, img1)
        if self._hasHead:
            src0, src1 = self._srcBufs(img0)
            if self.fusedPack and img0.dtype == self.f0.dtype == src0.dtype:
                try:
                    _packInto(src0, [img0[:, :3], self.f0])
                    _packInto(src1, [img1[:, :3], self.f1])
                    return
                except RuntimeError:  # a layout whose kernel did not compile
                    self.fusedPack = False
            src0[:, :3].copy_(img0[:, :3])
            src0[:, 3:].copy_(self.f0)
            src1[:, :3].copy_(img1[:, :3])
            src1[:, 3:].copy_(self.f1)

    def _srcBufs(self, ref):
        n, _, h, w = ref.shape
        key = ("src", n, h, w, ref.dtype, ref.device)
        bufs = self._inBufs.get(key)
        if bufs is None:
            with torch.inference_mode(False):
                bufs = tuple(
                    torch.zeros(
                        (n, 3 + self._headOutC, h, w),
                        dtype=ref.dtype,
                        device=ref.device,
                    ).contiguous(memory_format=torch.channels_last)
                    for _ in range(2)
                )
            self._inBufs[key] = bufs
        return bufs

    def flow(self, img0, img1, timestep):
        """Per-timestep work; prepare() must have run for this pair."""
        img0, img1 = self._views(img0), self._views(img1)
        ph, pw = img0.shape[-2], img0.shape[-1]
        self._ensureGrid(ph, pw, img0.dtype, img0.device)

        if self.dynamicScale:
            # Same contract as the reference arches: the per-pair scale replaces
            # the constructor's, so scale_list is rebuilt from scaleBase. Block
            # resolutions therefore change with the pick, so a caller that wants
            # CUDA graphs needs one capture per DYNAMIC_SCALES entry (RifeCuda
            # does) and must pad for the coarsest pick -- see
            # src/interpolate/_padding.py.
            s = pickScale(self, img0[:, :3], img1[:, :3])
            self.scale_list = [b / s for b in self._scaleBase]

        if not self.ensemble and all(_isPow2Int(s) for s in self.scale_list):
            return self._forwardFast(img0, img1, timestep)
        if self.resetAfter is not None or len(self.schedule) != len(self.blocks):
            raise NotImplementedError(
                "scheduled variants (rife_elexor) run only on the fast path; "
                "ensemble uses the reference arch"
            )
        return self._forwardGeneric(img0, img1, timestep)

    def _refreshFeatures(self, img0, img1):
        if self._hasHead:
            if self.interpolateFactor == 2 or self.counter == self.interpolateFactor:
                if self.interpolateFactor != 2:
                    self.counter = 1
                if self.f0 is None:
                    self.f0 = self.encode(img0[:, :3])
                self.f1 = self.encode(img1[:, :3])
            else:
                if self.f0 is None or self.f1 is None:
                    self.f0 = self.encode(img0[:, :3])
                    self.f1 = self.encode(img1[:, :3])
            if self.interpolateFactor != 2:
                self.counter += 1

    def _pair(self, i0, i1, f0=None, f1=None):
        """The two frames' image and feature parts in the blocks' channel order."""
        if f0 is None:
            return [i0, i1]
        return [i0, f0, i1, f1] if self.sideMajor else [i0, i1, f0, f1]

    def _sides(self, a, b):
        """Per-side [img|feat] tensors -> parts in the blocks' channel order."""
        if not self._hasHead or self.sideMajor:
            return [a, b] if self._hasHead else [a[:, :3], b[:, :3]]
        return [a[:, :3], b[:, :3], a[:, 3:], b[:, 3:]]

    # ---- fast path (non-ensemble, power-of-two integer block scales) ---------

    def _inBuf(self, i, c, h, w, ref):
        key = (i, ref.size(0), c, h, w, ref.dtype, ref.device)
        buf = self._inBufs.get(key)
        if buf is None:
            # A normal (non-inference) tensor so callers may mix inference_mode
            # and no_grad; zero pad channels stay zero (never written).
            with torch.inference_mode(False):
                buf = torch.zeros(
                    (ref.size(0), c, h, w), dtype=ref.dtype, device=ref.device
                ).contiguous(memory_format=torch.channels_last)
            self._inBufs[key] = buf
        return buf

    def _fill(self, i, blk, parts, h, w, ref):
        """Write parts side by side into block i's persistent channels_last input.

        One pass per part instead of cat (which goes NCHW whenever a part --
        grid_sample output, the timestep plane -- does) followed by cuDNN's
        NCHW->NHWC copy and its channel-padding copy."""
        buf = self._inBuf(i, blk.paddedIn, h, w, ref)
        if self.fusedPack and all(p.dtype == buf.dtype for p in parts):
            o = sum(p.size(1) for p in parts)
            assert o == blk.inPlanes, (o, blk.inPlanes)
            try:
                return _packInto(buf, parts)
            except RuntimeError:  # a layout whose kernel did not compile
                self.fusedPack = False
        o = 0
        for p in parts:
            k = p.size(1)
            buf[:, o : o + k].copy_(p)
            o += k
        assert o == blk.inPlanes, (o, blk.inPlanes)
        return buf

    def _lattice(self, t, s):
        """The 2x2 taps a bilinear 1/s downsample (align_corners=False, integer
        s >= 2) reads, as a 2x-block-res tensor: rows/cols s*j + s/2 - 1 + {0,1}."""
        n, c, h, w = t.shape
        o = s // 2 - 1
        t = t.unflatten(2, (h // s, s)).unflatten(4, (w // s, s))
        return t[:, :, :, o : o + 2, :, o : o + 2].reshape(n, c, 2 * h // s, 2 * w // s)

    def _warpDs(self, inp, flow2, s):
        """== downsample(warp(inp, flow2), 1/s), sampling only the taps it reads."""
        key = (s, self._gridShape)
        bw = self._latticeGrids.get(key)
        if bw is None:
            bw = self._lattice(self._backWarp, s).contiguous()
            self._latticeGrids[key] = bw
        grid = torch.addcmul(bw, self._lattice(flow2, s), self._tenFlow)
        w = F.grid_sample(
            inp,
            grid.permute(0, 2, 3, 1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return F.interpolate(w, scale_factor=0.5, mode="bilinear", align_corners=False)

    def _forwardFast(self, img0, img1, timestep):
        """Same maths as _forwardGeneric, restructured for memory traffic.

        Exact rewrites (bit-identical): timestep planes taken as strided slices
        (the buffer is a constant fill, so any sampling of it is that constant);
        block inputs written straight into persistent channels_last buffers;
        upsampling only the channels each consumer needs (bilinear is
        per-channel); sparseWarp.

        lowResTail is exact in real arithmetic but rounds once instead of twice:
        the next block (scale s' >= 2) reads downsample_{s'}(upsample_s(x)), and
        for bilinear/align_corners=False with s/s' an even power of two the two
        taps of every downsample sit on one linear segment of the upsample, so
        the composite equals upsample_{s/s'}(x) -- including at the clamped
        borders."""
        n, _, ph, pw = img0.shape
        ts = _clView(timestep)
        hasHead = self._hasHead
        if hasHead:
            src0, src1 = self._srcBufs(img0)  # staged by prepare()
        else:
            src0, src1 = img0[:, :3], img1[:, :3]
        addMask = self._maskMode == "add"
        lowRes = self.lowResTail and not addMask
        npass = len(self.schedule)
        scales = [int(s) for s in self.scale_list]

        def ds(t, s):
            return F.interpolate(
                t, scale_factor=1.0 / s, mode="bilinear", align_corners=False
            )

        def up(t, r):
            return F.interpolate(
                t, scale_factor=float(r), mode="bilinear", align_corners=False
            )

        flow = mask = feat = None  # flow full-res; mask|feat low-res when maskLow
        maskLow = False
        largeFlow = None
        w0 = w1 = None
        warpPending = False  # this pass's dense warps go straight into its input
        parts = None
        prevS = None
        for i, bi in enumerate(self.schedule):
            blk = self.blocks[bi]
            s = scales[i]
            h, w = ph // s, pw // s
            tsI = ts if s == 1 else ts[:, :, ::s, ::s]
            if warpPending:
                inp = _warpPack(
                    self._inBuf(i, blk.paddedIn, h, w, img0),
                    s,
                    src0,
                    src1,
                    flow,
                    self._backWarp,
                    self._tenFlowHost,
                    tsI,
                    mask,
                    prevS // s,
                )
                warpPending = False
            elif flow is None:  # first pass of a pyramid
                a, b = (src0, src1) if s == 1 else (ds(src0, s), ds(src1, s))
                parts = self._sides(a, b)
                parts.append(tsI)
            else:
                if s == 1:
                    a, b = w0, w1
                elif w0 is None:  # sparse
                    a = self._warpDs(src0, flow[:, :2], s)
                    b = self._warpDs(src1, flow[:, 2:4], s)
                else:
                    a, b = ds(w0, s), ds(w1, s)
                parts = self._sides(a, b)
                parts.append(tsI)
                if maskLow:
                    # mask and feat are adjacent in both the block output and
                    # the block input: one resample for both
                    parts.append(up(mask, prevS // s))
                else:
                    parts.append(mask if s == 1 else ds(mask, s))
                    if self._usesFeat:
                        parts.append(feat if s == 1 else ds(feat, s))
                parts.append(flow if s == 1 else ds(flow, s) * (1.0 / s))
            if parts is not None:
                inp = self._fill(i, blk, parts, h, w, img0)
                parts = None
            last = i == npass - 1
            if last and self._canFinish(blk, s, flow, img0, i):
                # flow, warps and blend straight from the tail conv: bit-identical
                # to the ops below, without their full-resolution intermediates
                # tasFinish indexes the tail as channels_last (a no-op here)
                raw = blk.coreRaw(inp).contiguous(memory_format=torch.channels_last)
                return _finish(
                    flow,
                    raw,
                    blk.lastconv.bias,
                    self._backWarp,
                    self._tenFlowHost,
                    img0,
                    img1,
                )
            # the last pass reads only flow and mask (fullC == 5 below)
            tmp = blk.core(inp, flowMaskOnly=last)

            # The tail is back at block resolution unless the block resolution
            # was not a multiple of 4 (rife_elexor's 1/32 pass at 1088 rows:
            # 34 -> 17 -> 9 -> 36); then it is resized straight to full res, as
            # the reference does, and the low-res tail cannot apply.
            exact = tmp.shape[-2] == h and tmp.shape[-1] == w
            lowThis = lowRes and exact and not last
            # flow (+ mask when it accumulates / is needed at full res) to full res
            fullC = 5 if (addMask or last or not lowThis) else 4
            if not lowThis and not last and self._usesFeat:
                fullC = tmp.size(1)
            r = s / blk.flowScale
            if (
                self.fusedGlue
                and exact
                and fullC == 4
                and s != 1
                and (flow is None or flow.is_contiguous())
            ):
                # upsample, scale and accumulate in one pass (bit-identical)
                flow, t = _flowUp(flow, tmp, s, r), None
            else:
                if not exact:
                    t = F.interpolate(
                        tmp[:, :fullC],
                        size=(ph, pw),
                        mode="bilinear",
                        align_corners=False,
                    )
                else:
                    t = tmp[:, :fullC] if s == 1 else up(tmp[:, :fullC], s)
                fd = t[:, :4] if r == 1 else t[:, :4] * r
                flow = fd if flow is None else flow + fd
            if addMask:
                m0 = t[:, 4:5]
                mask = m0 if mask is None else mask + m0
            elif lowThis:
                mask = tmp[:, 4:] if self._usesFeat else tmp[:, 4:5]  # mask|feat
            else:
                mask = t[:, 4:5]
                feat = t[:, 5:] if self._usesFeat and not last else None
            maskLow = lowThis
            prevS = s
            flow, mask = self._consensus(flow, mask, lowThis and self._usesFeat)
            if i == self.rescueAt and largeFlow is not None:
                mag = torch.sqrt(largeFlow[:, 0] ** 2 + largeFlow[:, 1] ** 2)
                flow = torch.where(
                    torch.sum(mag > self.rescueMag) > self.rescueCount,
                    largeFlow,
                    flow,
                )

            if last:
                break
            if i == self.resetAfter:  # restart the pyramid; no warps needed
                largeFlow, flow = flow, None
                continue
            nextS = scales[i + 1]
            if timestep.dtype == flow.dtype and self._canWarpPack(
                self.blocks[self.schedule[i + 1]], s, nextS, lowThis, flow, src0
            ):
                w0 = w1 = None
                warpPending = True
            elif self.sparseWarp and nextS >= 4:
                w0 = w1 = None
            else:
                w0 = self._warp(src0, flow[:, :2])
                w1 = self._warp(src1, flow[:, 2:4])

        return self._blend(img0, img1, flow, mask)

    def _canWarpPack(self, nextBlk, s, nextS, lowThis, flow, src0):
        """Whether the next pass (after this pass's low-res tail) can build its
        input with _warpPack: one view, side-major head features."""
        ph, pw = flow.shape[-2:]
        return (
            self.fusedGlue
            and self._hasHead
            and self.sideMajor
            and self.numViews == 1
            and lowThis
            and _isPow2Int(nextS)
            and s > nextS
            and s % nextS == 0
            and flow.size(0) == 1
            and flow.is_contiguous()
            and src0.is_contiguous(memory_format=torch.channels_last)
            and ph % nextS == 0
            and pw % nextS == 0
            and 2 * src0.size(1) + 1 + self._maskFeatC() + 4 == nextBlk.inPlanes
            and _warpPackMatches(
                flow.dtype,
                flow.device,
                nextS,
                src0.size(1),
                self._maskFeatC(),
                nextBlk.paddedIn,
                s // nextS,
            )
        )

    def _maskFeatC(self):
        """Channels of the low-res mask|feat tail a block hands the next one."""
        return self.blocks[0].lastOutCh - 4 if self._usesFeat else 1

    def _canFinish(self, blk, s, flow, img0, i):
        """Whether the last pass can run as _finish: the plain bilinear blend of
        one view at full resolution after a replaced (not added) mask."""
        return (
            self.fusedGlue
            and blk.fusedEpilogue
            and isinstance(blk.lastconv, nn.Conv2d)
            and blk.lastOutCh > 5
            and s == 1
            and blk.flowScale == 1
            and flow is not None
            and flow.is_contiguous()
            and self.numViews == 1
            and not self._catrom
            and self._maskMode != "add"
            and i != self.rescueAt
            and img0.size(0) == 1
            and img0.shape[-2] % 4 == 0
            and img0.shape[-1] % 4 == 0
        )

    # ---- generic path (ensemble, non-power-of-two dynamic scales) ------------

    def _forwardGeneric(self, img0, img1, timestep):
        if self.numViews > 1:
            raise NotImplementedError(
                "flip views run on the fast path only (no ensemble / dynamic scale)"
            )
        warped_img0 = img0
        warped_img1 = img1
        wf0 = self.f0
        wf1 = self.f1
        flow = None
        mask = None
        feat = None

        # img and feature warps share the same flow -> one grid_sample per side
        # on the channel-concat (grid_sample is channel-independent, exact).
        # img0/f0 are constant across blocks, so concat once per forward.
        if self._hasHead:
            imgf0 = torch.cat((img0[:, :3], self.f0), 1)
            imgf1 = torch.cat((img1[:, :3], self.f1), 1)

        lastIdx = len(self.blocks) - 1

        for i, blk in enumerate(self.blocks):
            scale = self.scale_list[i]
            # Downsample components individually and concat at block resolution:
            # bilinear is per-channel, so downsample(cat(...)) == cat(downsample
            # of each part) -- this skips writing+reading the full-res concat.
            lowResCat = (not self.ensemble) and scale != 1
            inv = 1.0 / scale

            def ds(t):
                # B023: `inv` is read immediately within this iteration, never deferred.
                return F.interpolate(
                    t,
                    scale_factor=inv,  # noqa: B023
                    mode="bilinear",
                    align_corners=False,
                )

            if flow is None:
                if lowResCat:
                    if self._hasHead:
                        a, b = ds(imgf0), ds(imgf1)
                        parts = self._sides(a, b) + [ds(timestep)]
                    else:
                        parts = [ds(img0[:, :3]), ds(img1[:, :3]), ds(timestep)]
                    out = blk.forwardPrescaled(torch.cat(parts, 1), scale)
                else:
                    inp_parts = self._pair(img0[:, :3], img1[:, :3], self.f0, self.f1)
                    inp_parts.append(timestep)
                    inp = torch.cat(inp_parts, 1)
                    out = blk(inp, flow=None, scale=scale)
                if self._usesFeat:
                    flow, mask, feat = out
                else:
                    flow, mask = out
                if self.ensemble:
                    rev_parts = self._pair(img1[:, :3], img0[:, :3], self.f1, self.f0)
                    rev_parts.append(1 - timestep)
                    inpR = torch.cat(rev_parts, 1)
                    outR = blk(inpR, flow=None, scale=scale)
                    if self._usesFeat:
                        fR, mR, featR = outR
                        feat = (feat + featR) / 2
                    else:
                        fR, mR = outR
                    flow = (flow + torch.cat((fR[:, 2:4], fR[:, :2]), 1)) / 2
                    mask = (mask + (-mR)) / 2
            else:
                if lowResCat:
                    if self._hasHead:
                        # w0/w1 are loop-carried from the prior block iteration (set below);
                        # iteration 0 takes the `flow is None` branch and never reaches here.
                        a, b = ds(w0), ds(w1)  # noqa: F821
                        parts = self._sides(a, b)
                    else:
                        parts = [ds(warped_img0[:, :3]), ds(warped_img1[:, :3])]
                    parts += [ds(timestep), ds(mask)]
                    if self._usesFeat:
                        parts.append(ds(feat))
                    parts.append(ds(flow) * inv)
                    out = blk.forwardPrescaled(torch.cat(parts, 1), scale)
                else:
                    inp_parts = self._pair(
                        warped_img0[:, :3], warped_img1[:, :3], wf0, wf1
                    )
                    inp_parts += [timestep, mask]
                    if self._usesFeat:
                        inp_parts.append(feat)
                    inp = torch.cat(inp_parts, 1)
                    out = blk(inp, flow=flow, scale=scale)
                if self._usesFeat:
                    fd, m0, feat = out
                else:
                    fd, m0 = out
                if self.ensemble:
                    rev_parts = self._pair(
                        warped_img1[:, :3], warped_img0[:, :3], wf1, wf0
                    )
                    rev_parts += [1 - timestep, -mask]
                    if self._usesFeat:
                        rev_parts.append(feat)
                    inpR = torch.cat(rev_parts, 1)
                    flowR = torch.cat((flow[:, 2:4], flow[:, :2]), 1)
                    outR = blk(inpR, flow=flowR, scale=scale)
                    if self._usesFeat:
                        fdR, mR, featR = outR
                        feat = (feat + featR) / 2
                    else:
                        fdR, mR = outR
                    fd = (fd + torch.cat((fdR[:, 2:4], fdR[:, :2]), 1)) / 2
                    m0 = (m0 + (-mR)) / 2

                flow = flow + fd
                if self._maskMode == "add":
                    mask = mask + m0
                else:
                    mask = m0

            flow_a = flow[:, :2]
            flow_b = flow[:, 2:4]
            # last block: wf0/wf1 are never read again -> warp only the images
            # (matches the baseline arch, which warps features at loop start)
            if self._hasHead and i < lastIdx:
                w0 = self._warp(imgf0, flow_a)
                w1 = self._warp(imgf1, flow_b)
                warped_img0, wf0 = w0[:, :3], w0[:, 3:]
                warped_img1, wf1 = w1[:, :3], w1[:, 3:]
            else:
                warped_img0 = self._warp(img0, flow_a)
                warped_img1 = self._warp(img1, flow_b)

        mask = torch.sigmoid(mask)
        # lerp(b, a, m) == a*m + b*(1-m): two elementwise passes instead of four
        return torch.lerp(warped_img1, warped_img0, mask)


# -----------------------------------------------------------------------------
# concrete variants
# -----------------------------------------------------------------------------


def _make(
    channels,
    inPlanesList,
    lastOutCh,
    hasHead,
    headMidC,
    headOutC,
    scaleBase,
    maskMode,
    **extra,
):
    """Factory that returns a class binding the config to __init__ defaults."""
    cfg = dict(
        channels=channels,
        inPlanesList=inPlanesList,
        lastOutCh=lastOutCh,
        hasHead=hasHead,
        headMidC=headMidC,
        headOutC=headOutC,
        scaleBase=scaleBase,
        maskMode=maskMode,
        **extra,
    )

    class _Concrete(_FastIFNet):
        def __init__(
            self,
            ensemble=False,
            dynamicScale=False,
            scale=1,
            interpolateFactor=2,
            staticStep=False,
        ):
            super().__init__(
                **cfg,
                ensemble=ensemble,
                dynamicScale=dynamicScale,
                scale=scale,
                interpolateFactor=interpolateFactor,
                staticStep=staticStep,
            )

    _Concrete.cfg = cfg
    return _Concrete


# rife4.6: 4 blocks, no Head, lastOutCh=6, additive mask
IFNet46 = _make(
    channels=[192, 128, 96, 64],
    inPlanesList=[7, 8 + 4, 8 + 4, 8 + 4],
    lastOutCh=6,
    hasHead=False,
    headMidC=0,
    headOutC=0,
    scaleBase=[8, 4, 2, 1],
    maskMode="add",
)

# rife4.15-lite: 4 blocks, Head(16,4), lastOutCh=6, no feat, replace mask
IFNet415Lite = _make(
    channels=[128, 96, 64, 48],
    inPlanesList=[7 + 8, 8 + 4 + 8, 8 + 4 + 8, 8 + 4 + 8],
    lastOutCh=6,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.16-lite: same as 4.15-lite
IFNet416Lite = _make(
    channels=[128, 96, 64, 48],
    inPlanesList=[7 + 8, 8 + 4 + 8, 8 + 4 + 8, 8 + 4 + 8],
    lastOutCh=6,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.17: 4 blocks, Head(32,8), lastOutCh=6, no feat
IFNet417 = _make(
    channels=[192, 128, 96, 64],
    inPlanesList=[7 + 16, 8 + 4 + 16, 8 + 4 + 16, 8 + 4 + 16],
    lastOutCh=6,
    hasHead=True,
    headMidC=32,
    headOutC=8,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.18: same as 4.17
IFNet418 = _make(
    channels=[192, 128, 96, 64],
    inPlanesList=[7 + 16, 8 + 4 + 16, 8 + 4 + 16, 8 + 4 + 16],
    lastOutCh=6,
    hasHead=True,
    headMidC=32,
    headOutC=8,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.20: 4 blocks, Head(32,8), block0 c=384, lastOutCh=6, no feat
IFNet420 = _make(
    channels=[384, 192, 96, 48],
    inPlanesList=[7 + 16, 8 + 4 + 16, 8 + 4 + 16, 8 + 4 + 16],
    lastOutCh=6,
    hasHead=True,
    headMidC=32,
    headOutC=8,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.21: 4 blocks, Head(32,8), c=[256,192,96,48], lastOutCh=13, feat used
IFNet421 = _make(
    channels=[256, 192, 96, 48],
    inPlanesList=[7 + 16, 8 + 4 + 16 + 8, 8 + 4 + 16 + 8, 8 + 4 + 16 + 8],
    lastOutCh=13,
    hasHead=True,
    headMidC=32,
    headOutC=8,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.22: same channel/in as 4.21
IFNet422 = _make(
    channels=[256, 192, 96, 48],
    inPlanesList=[7 + 16, 8 + 4 + 16 + 8, 8 + 4 + 16 + 8, 8 + 4 + 16 + 8],
    lastOutCh=13,
    hasHead=True,
    headMidC=32,
    headOutC=8,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.22-lite: 4 blocks, Head(16,4), c=[192,128,64,32], lastOutCh=13, feat used
IFNet422Lite = _make(
    channels=[192, 128, 64, 32],
    inPlanesList=[7 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8],
    lastOutCh=13,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[8, 4, 2, 1],
    maskMode="replace",
)

# rife4.25: 5 blocks, Head(16,4), c=[192,128,96,64,32], lastOutCh=13
IFNet425 = _make(
    channels=[192, 128, 96, 64, 32],
    inPlanesList=[7 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8],
    lastOutCh=13,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[16, 8, 4, 2, 1],
    maskMode="replace",
)

# rife4.25-lite: 5 blocks, smaller last channel, and steps of its own: one level
# coarser than 4.25 with no 1/2 pass
IFNet425Lite = _make(
    channels=[192, 128, 96, 64, 24],
    inPlanesList=[7 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8],
    lastOutCh=13,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[32, 16, 8, 4, 1],
    maskMode="replace",
)

# rife4.25-heavy: 5 blocks, channels x2
IFNet425Heavy = _make(
    channels=[384, 256, 192, 128, 64],
    inPlanesList=[7 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8, 8 + 4 + 8 + 8],
    lastOutCh=13,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[16, 8, 4, 2, 1],
    maskMode="replace",
)

# rife4.26: same architecture as rife4.25, new weights
IFNet426 = IFNet425

# rife4.26-heavy: rife4.25 block widths, but a 16-channel Head (4.25-heavy
# widened the blocks instead), so every block takes 2*12 more feature channels
IFNet426Heavy = _make(
    channels=[192, 128, 96, 64, 32],
    inPlanesList=[
        7 + 32,
        8 + 4 + 32 + 8,
        8 + 4 + 32 + 8,
        8 + 4 + 32 + 8,
        8 + 4 + 32 + 8,
    ],
    lastOutCh=13,
    hasHead=True,
    headMidC=16,
    headOutC=16,
    scaleBase=[16, 8, 4, 2, 1],
    maskMode="replace",
)

# rife4.26-ultra: rife4.26-heavy's network and weights, run as four flipped views
# whose flows/masks are averaged after every block, finished with a Catmull-Rom
# warp (~3-4x heavy's cost)
IFNet426Ultra = _make(**{**IFNet426Heavy.cfg, "flipViews": True, "finalWarp": "catrom"})


# rife_elexor: 4.7-style blocks and 4-ch features, 6 passes over 4 blocks
# ([b0, b1] at 32/16, then the pyramid restarts: [b0, b1, b2, b3] at 8..1) with a
# large-motion rescue after the restart; replicate-padded conv0; two-layer encoder
IFNetElexor = _make(
    channels=[192, 128, 96, 64],
    inPlanesList=[7 + 8, 8 + 4 + 8, 8 + 4 + 8, 8 + 4 + 8],
    lastOutCh=6,
    hasHead=True,
    headMidC=16,
    headOutC=4,
    scaleBase=[32, 16, 8, 4, 2, 1],
    maskMode="replace",
    encoder="lite",
    convPad="replicate",
    schedule=[0, 1, 0, 1, 2, 3],
    resetAfter=1,
    rescueAt=2,
)


# -----------------------------------------------------------------------------
# export profile (TensorRT / DirectML / OpenVINO ONNX)
#
# Same variant table, same blocks, same load-time transforms and the same
# rewrites as the CUDA path (single DepthToSpace tail, side-major block inputs,
# timestep slices, low-res mask/feature tail, sparse warps, flow scale folded
# into the tail weights); only the lowering
# that is specific to an executor differs:
#   - both frames are warped by ONE grid_sample on a batch-2 stack, and that stack
#     folded into channels IS the side-major block input;
#   - alignIn stays 1: the zero channels exist to skip cuDNN's own NHWC padding
#     pass, and TensorRT measured slower with padded block inputs;
#   - warpPad zero-pads the warp input to a multiple of warpPad channels.
#     TensorRT 10.16 miscompiled a 7-channel GridSample -> Resize in one older
#     graph shape (34 dB vs eager); the current graph is valid unpadded on 10.16
#     and 11.3, and the padding costs ~13.5% on 11.3 (see _shared._tensorrtProfile).
# -----------------------------------------------------------------------------


class _ExportIFNet(_FastIFNet):
    alignIn = 1
    lowResTail = True
    sparseWarp = True
    deconvTail = False
    warpPad = 1
    # True: forward(img0, img1, timestep, f0) -> (output, f1), encoder run on
    # img1 only (TensorRT keeps f0 outside the engine). False: forward(img0,
    # img1, timestep) -> output, both frames encoded inside (DirectML/OpenVINO).
    featureIO = True

    def __init__(
        self,
        cfg,
        scale=1.0,
        ensemble=False,
        dtype=torch.float32,
        device="cuda",
        width=1920,
        height=1080,
        decomposedWarp=False,
    ):
        super().__init__(
            **cfg,
            ensemble=ensemble,
            dynamicScale=False,
            scale=scale,
            interpolateFactor=2,
        )
        self.width = width
        self.height = height
        self.dtype = dtype
        self.device = device
        self.encodeChannels = cfg["headOutC"] if cfg["hasHead"] else 0
        if decomposedWarp:
            from .grid_sample_directml import grid_sample_directml

            self._gsFn = grid_sample_directml
        else:
            self._gsFn = None

    def _gs(self, inp, grid):
        if self._gsFn is not None:
            return self._gsFn(inp, grid, padding_mode="border", align_corners=True)
        return F.grid_sample(
            inp, grid, mode="bilinear", padding_mode="border", align_corners=True
        )

    def _bilinear(self, inp, grid):
        # the decomposed sampler flattens its input, so it needs real storage
        return self._gs(inp.contiguous() if self._gsFn is not None else inp, grid)

    def _grid2(self, flow, ph, pw):
        n = 2 * self.numViews
        return (self._backWarp + flow.reshape(n, 2, ph, pw) * self._tenFlow).permute(
            0, 2, 3, 1
        )

    def _latticeGrid2(self, flow, s):
        key = (s, self._gridShape)
        bw = self._latticeGrids.get(key)
        if bw is None:
            bw = self._lattice(self._backWarp, s).contiguous()
            self._latticeGrids[key] = bw
        f = self._lattice(flow, s)
        h2, w2 = f.shape[-2], f.shape[-1]
        n = 2 * self.numViews
        return (bw + f.reshape(n, 2, h2, w2) * self._tenFlow).permute(0, 2, 3, 1)

    def _src2(self, img0, img1, f0, f1):
        """Batch-2 warp source [img|feat] for both frames, channel-padded.

        With flip views it is one row per (view, frame), view-major, so the
        blocks' side-major input is still the batch folded into channels."""
        if self.numViews > 1:
            v0, v1 = self._views(img0[:, :3]), self._views(img1[:, :3])
            if self._hasHead:
                v0, v1 = torch.cat((v0, f0), 1), torch.cat((v1, f1), 1)
            c = v0.size(1)
            src2 = torch.stack((v0, v1), 1).reshape(
                2 * self.numViews, c, *v0.shape[-2:]
            )
            imgs2 = src2[:, :3]
            padC = (-src2.size(1)) % self.warpPad
            if padC:
                src2 = torch.cat((src2, imgs2[:, :1].expand(-1, padC, -1, -1) * 0), 1)
            return src2
        imgs2 = torch.cat((img0[:, :3], img1[:, :3]), 0)
        src2 = torch.cat((imgs2, torch.cat((f0, f1), 0)), 1) if self._hasHead else imgs2
        padC = (-src2.size(1)) % self.warpPad
        if padC:
            src2 = torch.cat((src2, imgs2[:, :1].expand(-1, padC, -1, -1) * 0), 1)
        return src2

    def forward(self, img0, img1, timestep, f0=None):
        """Single-graph form: pairForward + stepForward."""
        if self._hasHead:
            src2, f1 = self.pairForward(img0, img1, f0)
        else:
            src2, f1 = self.pairForward(img0, img1), None
        out = self.stepForward(src2, timestep)
        if self.featureIO and self._hasHead:
            return out, f1
        return out

    def pairForward(self, img0, img1, f0=None):
        """Per-pair graph: encode img1 and build the batch-2 warp source.

        -> (src2, f1) for head-bearing variants, src2 alone for headless ones."""
        if not self._hasHead:
            return self._src2(img0, img1, None, None)
        f1 = self.encodeFeatures(img1)
        if f0 is None:
            f0 = self.encodeFeatures(img0)
        return self._src2(img0, img1, f0, f1), f1

    def stepForward(self, src2, timestep):
        """Per-timestep graph: flow blocks + warps + blend, output cropped."""
        ph, pw = src2.shape[-2], src2.shape[-1]
        self._ensureGrid(ph, pw, src2.dtype, src2.device)
        if self.ensemble:
            out = self._forwardEnsemble(src2, timestep, ph, pw)
        else:
            out = self._forwardExport(src2, timestep, ph, pw)
        return out[:, :, : self.height, : self.width]

    def _forwardExport(self, src2, timestep, ph, pw):
        hasHead = self._hasHead
        e = self.encodeChannels
        C = 3 + e
        imgs2 = src2[:, :3]
        V = self.numViews
        addMask = self._maskMode == "add"
        lowRes = self.lowResTail and not addMask
        npass = len(self.schedule)
        scales = [int(s) for s in self.scale_list]

        def ds(t, s):
            return F.interpolate(
                t, scale_factor=1.0 / s, mode="bilinear", align_corners=False
            )

        def up(t, r):
            return F.interpolate(
                t, scale_factor=float(r), mode="bilinear", align_corners=False
            )

        def split2(t):
            """[2,C(+pad),h,w] warp/source stack -> the blocks' image+feature parts.

            Side-major is just the batch folded into channels ([img0|f0, img1|f1])."""
            h, w = t.shape[-2], t.shape[-1]
            if self.sideMajor or not hasHead:
                return [t[:, :C].reshape(V, 2 * C, h, w)]
            return [
                t[:, :3].reshape(V, 6, h, w),
                t[:, 3:C].reshape(V, 2 * e, h, w),
            ]

        flow = mask = feat = None
        maskLow = False
        largeFlow = None
        warps = None
        prevS = None
        for i, bi in enumerate(self.schedule):
            blk = self.blocks[bi]
            s = scales[i]
            h, w = ph // s, pw // s
            tsI = timestep if s == 1 else timestep[:, :, ::s, ::s]
            if V > 1:
                tsI = tsI.expand(V, -1, -1, -1)
            if flow is None:  # first pass of a pyramid
                parts = split2(src2[:, :C] if s == 1 else ds(src2[:, :C], s))
                parts.append(tsI)
            else:
                if warps is None:  # sparse: warp only the taps the downsample reads
                    wl = self._gs(src2, self._latticeGrid2(flow, s))
                    parts = split2(ds(wl[:, :C], 2))
                else:
                    parts = split2(warps[:, :C] if s == 1 else ds(warps[:, :C], s))
                parts.append(tsI)
                if maskLow:
                    # mask|feat are adjacent in block output and input alike
                    parts.append(up(mask, prevS // s))
                else:
                    parts.append(mask if s == 1 else ds(mask, s))
                    if self._usesFeat:
                        parts.append(feat if s == 1 else ds(feat, s))
                parts.append(flow if s == 1 else ds(flow * (1.0 / s), s))
            tmp = blk.core(blk.padInput(torch.cat(parts, 1)))

            last = i == npass - 1
            exact = tmp.shape[-2] == h and tmp.shape[-1] == w  # see _forwardFast
            lowThis = lowRes and exact and not last
            fullC = 5 if (addMask or last or not lowThis) else 4
            if not lowThis and not last and self._usesFeat:
                fullC = tmp.size(1)
            if not exact:
                t = F.interpolate(
                    tmp[:, :fullC], size=(ph, pw), mode="bilinear", align_corners=False
                )
            else:
                t = tmp[:, :fullC] if s == 1 else up(tmp[:, :fullC], s)
            r = s / blk.flowScale
            fd = t[:, :4] if r == 1 else t[:, :4] * r
            flow = fd if flow is None else flow + fd
            if addMask:
                m0 = t[:, 4:5]
                mask = m0 if mask is None else mask + m0
            elif lowThis:
                mask = tmp[:, 4:] if self._usesFeat else tmp[:, 4:5]  # mask|feat
            else:
                mask = t[:, 4:5]
                feat = t[:, 5:] if self._usesFeat and not last else None
            maskLow = lowThis
            prevS = s
            flow, mask = self._consensus(flow, mask, lowThis and self._usesFeat)
            if i == self.rescueAt and largeFlow is not None:
                mag = torch.sqrt(largeFlow[:, 0] ** 2 + largeFlow[:, 1] ** 2)
                flow = torch.where(
                    torch.sum(mag > self.rescueMag) > self.rescueCount,
                    largeFlow,
                    flow,
                )
            if last:
                break
            if i == self.resetAfter:  # restart the pyramid; no warps needed
                largeFlow, flow = flow, None
                continue
            if self.sparseWarp and scales[i + 1] >= 4:
                warps = None
            else:
                warps = self._gs(src2, self._grid2(flow, ph, pw))

        if self._catrom:
            # identity view: rows 0 and 1 of the (view, frame) stack
            return self._blend(imgs2[0:1], imgs2[1:2], flow, mask)
        wi = self._gs(imgs2, self._grid2(flow, ph, pw))
        mask = torch.sigmoid(mask)
        return wi[0:1] * mask + wi[1:2] * (1 - mask)

    def _block(self, blk, x, s):
        """Full-resolution block input -> (flow, mask, feat) at full res."""
        if s != 1:
            x = F.interpolate(
                x, scale_factor=1.0 / s, mode="bilinear", align_corners=False
            )
        tmp = blk.core(blk.padInput(x))
        if s != 1:
            tmp = F.interpolate(
                tmp, scale_factor=s, mode="bilinear", align_corners=False
            )
        r = s / blk.flowScale
        flow = tmp[:, :4] * r if r != 1 else tmp[:, :4]
        feat = tmp[:, 5:] if self._usesFeat else None
        return flow, tmp[:, 4:5], feat

    def _forwardEnsemble(self, src2, timestep, ph, pw):
        """Forward + reversed pass, averaged (reference maths)."""
        if self.resetAfter is not None or len(self.schedule) != len(self.blocks):
            raise NotImplementedError(
                "scheduled variants (rife_elexor) export without ensemble only"
            )
        hasHead = self._hasHead
        e = self.encodeChannels
        C = 3 + e
        imgs2 = src2[:, :3]
        img0, img1 = src2[0:1, :3], src2[1:2, :3]
        f0, f1 = (src2[0:1, 3:C], src2[1:2, 3:C]) if hasHead else (None, None)
        addMask = self._maskMode == "add"

        def swap(t, k):  # swap the two k-channel halves
            return torch.cat((t[:, k : 2 * k], t[:, :k]), 1)

        flow = mask = feat = None
        warps = None
        for i, blk in enumerate(self.blocks):
            s = self.scale_list[i]
            if i == 0:
                fwd = self._pair(img0[:, :3], img1[:, :3], f0, f1) + [timestep]
                rev = self._pair(img1[:, :3], img0[:, :3], f1, f0) + [1 - timestep]
            else:
                h, w = warps.shape[-2], warps.shape[-1]
                if self.sideMajor or not hasHead:
                    side = warps[:, :C].reshape(1, 2 * C, h, w)
                    fwd = [side]
                    rev = [swap(side, C)]
                else:
                    wimg = warps[:, :3].reshape(1, 6, h, w)
                    wf = warps[:, 3:C].reshape(1, 2 * e, h, w)
                    fwd = [wimg, wf]
                    rev = [swap(wimg, 3), swap(wf, e)]
                fwd += [timestep, mask]
                rev += [1 - timestep, -mask]
                if self._usesFeat:
                    fwd.append(feat)
                    rev.append(feat)
                fwd.append(flow * (1.0 / s) if s != 1 else flow)
                rflow = swap(flow, 2)
                rev.append(rflow * (1.0 / s) if s != 1 else rflow)
            # The reversed pass reads the forward pass's fresh feature output
            # (reference arches and the CUDA path do the same), so the two
            # passes run one after the other rather than as one batch of 2.
            flF, mF, ftF = self._block(blk, torch.cat(fwd, 1), s)
            if self._usesFeat and i > 0:
                rev[-2] = ftF
            flR, mR, ftR = self._block(blk, torch.cat(rev, 1), s)
            fd = (flF + swap(flR, 2)) / 2
            m0 = (mF - mR) / 2
            if self._usesFeat:
                feat = (ftF + ftR) / 2
            flow = fd if flow is None else flow + fd
            mask = mask + m0 if (addMask and mask is not None) else m0
            if i < len(self.blocks) - 1:
                warps = self._gs(src2, self._grid2(flow, ph, pw))
        wi = self._gs(imgs2, self._grid2(flow, ph, pw))
        mask = torch.sigmoid(mask)
        return wi[0:1] * mask + wi[1:2] * (1 - mask)


def exportArch(fastCls, featureIO=True, name=None, **profile):
    """Export-profile class for one variant: IFNet(scale, ensemble, dtype, device,
    width, height[, decomposedWarp]) with the variant's config bound."""
    cfg = fastCls.cfg

    def __init__(self, *args, **kwargs):
        _ExportIFNet.__init__(self, cfg, *args, **kwargs)

    attrs = {"featureIO": featureIO, "__init__": __init__, **profile}
    return type(name or f"Export{fastCls.__name__}", (_ExportIFNet,), attrs)
