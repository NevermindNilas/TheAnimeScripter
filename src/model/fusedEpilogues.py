"""Fused conv epilogues for the PyTorch CUDA upscale/restore paths.

cuDNN runs a biased conv as the conv plus a separate in-place bias add, and the
archs below follow it with activations and small elementwise chains, each one
a full pass over a channels_last activation through torch's non-vectorized
broadcast kernel. On SRVGGNetCompact (bias + PReLU per layer) and SPAN (three
convs, two SiLUs and the attention tail per block) those passes are 40-50% of
the frame. Here the conv runs with ``bias=None`` (the same ``cudnn_convolution``
call torch makes) and one runtime-compiled kernel (``src/model/nvrtcKernels``)
does the rest in one vectorized pass, rounding to the activation dtype after
every op exactly where torch's kernels store their results: bit-identical.

``fuseEpilogues`` only swaps modules after a probe has checked every kernel
against the torch ops on this device (exhaustively over all fp16 values for the
transcendental ones). On anything else (no NVRTC, ROCm, MPS, CPU, another dtype,
a probe mismatch) the model is left untouched. Each fused module checks its
input per call and runs the original module when the layout does not fit.

The vendored archs in ``src/spandrel`` are not edited.
"""

from __future__ import annotations

import logging
import threading

import torch
from torch import nn

from src.model.nvrtcKernels import HALF_HELPERS, compileModule, gridFor

_BLOCK = 256
_MAX_ELEMENTS = 2**31 - 2**26

# Per dtype: element type, element size, load (to float) and store (from
# float, rounding once like a torch kernel), and the vector type per width
# (elements per load; the widest that divides the channel count is used).
_TYPES = {
    torch.float16: (
        "unsigned short",
        2,
        "h2f",
        "f2h",
        {8: "uint4", 4: "uint2", 2: "unsigned int", 1: "unsigned short"},
    ),
    torch.float32: ("float", 4, "", "", {4: "float4", 2: "float2", 1: "float"}),
}

# {W}/{VEC}: the width and its vector type. Every kernel is a grid-stride loop
# over channels_last vectors; c0 is the vector's first channel.
_KERNEL_TEMPLATES = r"""
// s = conv + bias (torch's add_: float add, rounded); PReLU like torch's
// prelu kernel: s > 0 ? s : weight * s (multiply rounded).
extern "C" __global__ void biasPrelu_w{W}(const {VEC}* y,
    const ELEM* __restrict__ b, const ELEM* __restrict__ w, {VEC}* out,
    int nvec, int cvec) {
  LOOP {
    int c0 = (i % cvec) * {W};
    {VEC} v = y[i];
    ELEM* e = reinterpret_cast<ELEM*>(&v);
    #pragma unroll
    for (int k = 0; k < {W}; k++) {
      float s = RND(LD(e[k]) + LD(b[c0 + k]));
      e[k] = s > 0.f ? ST(s) : ST(LD(w[c0 + k]) * s);
    }
    out[i] = v;
  }
}

// leaky_relu: s > 0 ? s : s * slope (slope as float, like torch's opmath).
extern "C" __global__ void biasLeaky_w{W}(const {VEC}* y,
    const ELEM* __restrict__ b, {VEC}* out, int nvec, int cvec, float slope) {
  LOOP {
    int c0 = (i % cvec) * {W};
    {VEC} v = y[i];
    ELEM* e = reinterpret_cast<ELEM*>(&v);
    #pragma unroll
    for (int k = 0; k < {W}; k++) {
      float s = RND(LD(e[k]) + LD(b[c0 + k]));
      e[k] = s > 0.f ? ST(s) : ST(s * slope);
    }
    out[i] = v;
  }
}

// SiLU like torch's: x / (1 + exp(-x)) in float.
extern "C" __global__ void biasSilu_w{W}(const {VEC}* y,
    const ELEM* __restrict__ b, {VEC}* out, int nvec, int cvec) {
  LOOP {
    int c0 = (i % cvec) * {W};
    {VEC} v = y[i];
    ELEM* e = reinterpret_cast<ELEM*>(&v);
    #pragma unroll
    for (int k = 0; k < {W}; k++) {
      float s = RND(LD(e[k]) + LD(b[c0 + k]));
      e[k] = ST(s / (1.0f + expf(-s)));
    }
    out[i] = v;
  }
}

// SPAB tail: o3 = conv + bias; att = sigmoid(o3) - 0.5; out = (o3 + x) * att,
// each op rounded where torch stores it (sigmoid: 1 / (1 + exp(-x))).
extern "C" __global__ void spanTail_w{W}(const {VEC}* y,
    const ELEM* __restrict__ b, const {VEC}* __restrict__ x, {VEC}* out,
    int nvec, int cvec) {
  LOOP {
    int c0 = (i % cvec) * {W};
    {VEC} v = y[i];
    {VEC} xv = x[i];
    ELEM* e = reinterpret_cast<ELEM*>(&v);
    const ELEM* ex = reinterpret_cast<const ELEM*>(&xv);
    #pragma unroll
    for (int k = 0; k < {W}; k++) {
      float o3 = RND(LD(e[k]) + LD(b[c0 + k]));
      float att = RND(RND(1.0f / (1.0f + expf(-o3))) - 0.5f);
      e[k] = ST(RND(o3 + LD(ex[k])) * att);
    }
    out[i] = v;
  }
}
"""

_OPS = ("biasPrelu", "biasLeaky", "biasSilu", "spanTail")

# SRVGGNetCompact's tail: out = pixel_shuffle(conv + bias, r) + nearest(x, r),
# rounded where torch rounds (the bias add_, then the in-place residual add).
# One thread per (low-res pixel, output channel); y is channels_last
# [N, C*r*r, H, W]; x and out are addressed through their strides.
_TAIL_KERNEL = r"""
extern "C" __global__ void shuffleAddTail(const ELEM* __restrict__ y,
    const ELEM* __restrict__ b, const ELEM* __restrict__ x,
    int xsN, int xsC, int xsH, int xsW, ELEM* __restrict__ out,
    int osN, int osC, int osH, int osW, int N, int C, int H, int W, int r) {
  int n = N * H * W * C;
  int rr = r * r;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c = i % C;
    int p = i / C;  // (batch, row, column) of the low-res pixel
    int w = p % W;
    int h = (p / W) % H;
    int s = p / (W * H);
    float xv = LD(x[s * xsN + c * xsC + h * xsH + w * xsW]);
    const ELEM* yp = y + p * (C * rr) + c * rr;
    for (int k = 0; k < rr; k++) {
      float v = RND(LD(yp[k]) + LD(b[c * rr + k]));
      out[s * osN + c * osC + (h * r + k / r) * osH + (w * r + k % r) * osW] = ST(v + xv);
    }
  }
}
"""


def _source(dtype) -> str:
    elem, _, load, store, vectors = _TYPES[dtype]
    rnd = f"{load}({store}(v))" if load else "(v)"
    head = f"""
#define ELEM {elem}
#define LD(v) {load}(v)
#define ST(v) {store}(v)
#define RND(v) {rnd}
#define LOOP for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; \\
                  i += gridDim.x * blockDim.x)
"""
    body = "".join(
        _KERNEL_TEMPLATES.replace("{W}", str(width)).replace("{VEC}", vec)
        for width, vec in vectors.items()
    )
    return HALF_HELPERS + head + body + _TAIL_KERNEL


def _names(dtype):
    return (
        *(f"{op}_w{w}" for op in _OPS for w in _TYPES[dtype][4]),
        "shuffleAddTail",
    )


class _Kernels:
    """The compiled kernels for one dtype and device, with typed launchers."""

    def __init__(self, dtype, device: int):
        self.dtype = dtype
        self.device = device
        self.elemSize = _TYPES[dtype][1]
        self.widths = tuple(_TYPES[dtype][4])  # widest first
        self.k = compileModule(_source(dtype), _names(dtype), device)

    def __deepcopy__(self, memo):
        # Compiled once per process and stateless: a copied model shares them.
        return self

    def widthFor(self, channels: int) -> int:
        return next(w for w in self.widths if channels % w == 0)

    def fits(self, t: torch.Tensor) -> bool:
        """Whether ``t`` can go through the channels_last kernels."""
        return (
            t.is_cuda
            and t.dtype == self.dtype
            and t.dim() == 4
            and t.device.index == self.device
            and t.is_contiguous(memory_format=torch.channels_last)
            and t.data_ptr() % (self.widthFor(t.shape[1]) * self.elemSize) == 0
            # Element counts and the grid-stride index are C ints.
            and t.numel() < _MAX_ELEMENTS
        )

    def _launch(self, op, y, tensors, scalars=()):
        width = self.widthFor(y.shape[1])
        nvec = y.numel() // width
        self.k[f"{op}_w{width}"](
            gridFor(nvec, self.device, _BLOCK),
            _BLOCK,
            [*tensors, nvec, y.shape[1] // width, *scalars],
        )

    def biasPrelu(self, y, b, w, out):
        self._launch("biasPrelu", y, (y, b, w, out))
        return out

    def biasLeaky(self, y, b, slope, out):
        self._launch("biasLeaky", y, (y, b, out), (float(slope),))
        return out

    def biasSilu(self, y, b, out):
        self._launch("biasSilu", y, (y, b, out))
        return out

    def spanTail(self, y, b, x, out):
        self._launch("spanTail", y, (y, b, x, out))
        return out

    def shuffleAddTail(self, y, b, x, r, out):
        """``pixel_shuffle(y + b, r) + nearest(x, r)`` into ``out`` (``y``
        channels_last, ``x``/``out`` any strides)."""
        batch, channels, height, width = x.shape
        items = batch * height * width * channels
        self.k["shuffleAddTail"](
            gridFor(items, self.device, _BLOCK),
            _BLOCK,
            [y, b, x, *x.stride(), out, *out.stride()]
            + [batch, channels, height, width, r],
        )
        return out


_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()


def _sameBits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality, any NaN matching any NaN. Compared on the host: the
    device compare ops would load kernel images no model uses (~60 MB RSS)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.cpu().contiguous(), b.cpu().contiguous()
    intType = torch.int16 if a.dtype == torch.float16 else torch.int32
    same = a.view(intType) == b.view(intType)
    return bool((same | (torch.isnan(a) & torch.isnan(b))).all())


# The ops a fused kernel replaces. Each op is probed only when a model needs it,
# against the torch ops that model itself runs, so the probe loads no kernel
# images the unfused model would not have loaded.


def _reference(op: str, s, w, x):
    functional = torch.nn.functional
    if op == "prelu":
        return functional.prelu(s, w)
    if op.startswith("leaky:"):
        return functional.leaky_relu(s, float(op[6:]))
    if op == "silu":
        return functional.silu(s)
    if op == "spanTail":
        return (s + x) * (torch.sigmoid(s) - 0.5)
    raise ValueError(op)


def _fused(op: str, k, y, b, w, x, out):
    if op == "prelu":
        return k.biasPrelu(y, b, w, out)
    if op.startswith("leaky:"):
        return k.biasLeaky(y, b, float(op[6:]), out)
    if op == "silu":
        return k.biasSilu(y, b, out)
    if op == "spanTail":
        return k.spanTail(y, b, x, out)
    raise ValueError(op)


def _probeValues(dtype, g):
    """fp16: every one of the 65536 values; fp32: those widened plus random
    ones. Both with signed zeros, overflow, inf and NaN."""
    halves = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    grid = halves.view(torch.float16).float()
    if dtype == torch.float32:
        grid = torch.cat(
            [
                grid,
                torch.randn(1 << 20, generator=g) * 30,
                torch.randn(1 << 18, generator=g) * 1e4,
            ]
        )
    specials = torch.tensor(
        [0.0, -0.0, 1e-8, -1e-8, 6.0e4, -6.0e4, 1e30, -1e30]
        + [float("inf"), float("-inf"), float("nan")]
    )
    return torch.cat([grid, specials, torch.randn(4096, generator=g) * 300])


def _probeTail(k, r, g, device, dtype) -> bool:
    """The Compact tail at scale ``r``: every probe value through the shuffle,
    both input and output layouts."""
    values = _probeValues(dtype, g)
    rr = r * r
    rows = values.numel() // (3 * rr) // 8 * 8
    # A batch of 2 (the batched upscale path runs the same model on N frames).
    rows -= rows % 16
    y = values[: rows * 3 * rr].view(2, -1, 8, 3 * rr).permute(0, 3, 1, 2)
    y = y.to(device, dtype)
    if not k.fits(y):
        return False
    b = (torch.randn(3 * rr, generator=g) * 3).to(device, dtype)
    x = (torch.randn((2, 3, *y.shape[2:]), generator=g) * 50).to(device, dtype)
    for xLayout in (torch.channels_last, torch.contiguous_format):
        xs = x.contiguous(memory_format=xLayout)
        ref = torch.nn.functional.pixel_shuffle(y.clone().add_(b.view(1, -1, 1, 1)), r)
        ref += torch.nn.functional.interpolate(xs, scale_factor=r, mode="nearest")
        for outLayout in (torch.channels_last, torch.contiguous_format):
            out = torch.empty(ref.shape, device=device, dtype=dtype)
            out = out.contiguous(memory_format=outLayout)
            if not _sameBits(k.shuffleAddTail(y, b, xs, r, out), ref):
                return False
    return True


@torch.no_grad()
def _probe(k, op: str) -> bool:
    """``op``'s kernel against the torch ops it replaces, on this device: every
    probe value as the conv output (zero and random biases, every vector
    width), out of place and in place."""
    dtype, device = k.dtype, torch.device("cuda", k.device)
    g = torch.Generator(device="cpu").manual_seed(0)
    if op.startswith("tail:"):
        return _probeTail(k, int(op[5:]), g, device, dtype)
    values = _probeValues(dtype, g)
    # One channel count per vector width (16 -> widest, ..., 3 -> 1).
    for c in (16, 12, 6, 3):
        padded = torch.cat([values, values.new_zeros((-values.numel()) % (c * 8))])
        y = padded.view(1, -1, 8, c).permute(0, 3, 1, 2).to(device, dtype)
        if not y.is_contiguous(memory_format=torch.channels_last) or not k.fits(y):
            return False
        w = (torch.randn(c, generator=g) * 0.5).to(device, dtype)
        w[0] = -0.0
        x = (torch.randn(y.shape, generator=g) * 50).to(device, dtype)
        x = x.contiguous(memory_format=torch.channels_last)
        x.permute(0, 2, 3, 1).view(-1)[:8] = torch.tensor(
            [0.0, -0.0, 6.0e4, -6.0e4] * 2, dtype=dtype
        )
        for bias in (torch.zeros(c), torch.randn(c, generator=g) * 3):
            b = bias.to(device, dtype)
            ref = _reference(op, y.clone().add_(b.view(1, -1, 1, 1)), w, x)
            if not _sameBits(_fused(op, k, y, b, w, x, torch.empty_like(y)), ref):
                return False
            inPlace = y.clone()  # out aliases the conv output, as the modules run it
            if not _sameBits(_fused(op, k, inPlace, b, w, x, inPlace), ref):
                return False
    return True


class _Verified:
    """Per (dtype, device): compiled kernels plus which ops passed their probe."""

    def __init__(self, kernels):
        self.kernels = kernels
        self.ops: dict = {}

    def supports(self, ops) -> bool:
        for op in ops:
            if op not in self.ops:
                try:
                    with torch.cuda.device(self.kernels.device):
                        self.ops[op] = _probe(self.kernels, op)
                except Exception as e:
                    logging.info(f"Fused epilogues: {op} probe failed: {e}")
                    self.ops[op] = False
                if not self.ops[op]:
                    logging.warning(
                        f"Fused epilogues: {op} does not match torch here, left unfused"
                    )
        return all(self.ops[op] for op in ops)


def kernelsFor(dtype, device, ops=()) -> _Kernels | None:
    """Kernels for ``dtype`` on ``device`` whose ``ops`` passed their probe, or
    None where they cannot run."""
    if (
        dtype not in _TYPES
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        return None
    index = device.index if isinstance(device, torch.device) else device
    if index is None:
        index = torch.cuda.current_device()
    key = (dtype, index)
    with _KERNELS_LOCK:
        if key not in _KERNELS:
            verified = None
            try:
                verified = _Verified(_Kernels(dtype, index))
            except Exception as e:
                logging.info(f"Fused epilogues unavailable: {e}")
            _KERNELS[key] = verified
        verified = _KERNELS[key]
        if verified is None or not verified.supports(ops):
            return None
        return verified.kernels


# ---------------------------------------------------------------------------
# module swaps
# ---------------------------------------------------------------------------


def _convNoBias(conv: nn.Conv2d, x):
    return conv._conv_forward(x, conv.weight, None)


class _FusedConvAct(nn.Module):
    """``act(conv(x))`` for a biased Conv2d followed by PReLU or LeakyReLU."""

    def __init__(self, conv: nn.Conv2d, act: nn.Module, kernels: _Kernels):
        super().__init__()
        self.conv = conv
        self.act = act
        self.kernels = kernels

    def forward(self, x):
        k = self.kernels
        y = _convNoBias(self.conv, x)
        if not k.fits(y):
            # What the conv module does after the same cuDNN call.
            return self.act(y.add_(self.conv.bias.view(1, -1, 1, 1)))
        if isinstance(self.act, nn.PReLU):
            # nn.PReLU returns a new tensor; this writes the conv's own output,
            # which nothing else holds.
            return k.biasPrelu(y, self.conv.bias, self.act.weight, y)
        return k.biasLeaky(y, self.conv.bias, self.act.negative_slope, y)


def _actOp(act, channels: int) -> str | None:
    """The probe op for an activation after a conv, or None if not fusable."""
    if isinstance(act, nn.PReLU):
        return "prelu" if act.weight.numel() == channels else None
    if isinstance(act, nn.LeakyReLU):
        return f"leaky:{float(act.negative_slope)!r}"
    return None


def _plainConv(conv) -> bool:
    return type(conv) is nn.Conv2d and conv.bias is not None and conv.groups == 1


def _fusePairs(seq, dtype, device) -> int:
    """Each (Conv2d, PReLU/LeakyReLU) pair in ``seq`` (run in order by its
    owner) becomes (fused, Identity)."""
    pairs = []
    for i in range(len(seq) - 1):
        conv, act = seq[i], seq[i + 1]
        if _plainConv(conv):
            op = _actOp(act, conv.out_channels)
            if op is not None:
                pairs.append((i, op))
    kernels = kernelsFor(dtype, device, {op for _, op in pairs}) if pairs else None
    if kernels is None:
        return 0
    for i, _ in pairs:
        seq[i] = _FusedConvAct(seq[i], seq[i + 1], kernels)
        seq[i + 1] = nn.Identity()
    return len(pairs)


def _compactForward(self, x):
    """SRVGGNetCompact.forward with the tail (last conv's bias, PixelShuffle,
    the nearest-upsampled input, the residual add) as one kernel."""
    kernels = self._tasKernels
    if not kernels.fits(x) or x.shape[1] != self.num_out_ch:
        return type(self).__mro__[1].forward(self, x)
    r = int(self.upscale)
    body = self.body
    last = body[-1]
    out = x
    for i in range(len(body) - 1):
        out = body[i](out)
    y = _convNoBias(last, out)
    if not kernels.fits(y):
        # Upstream's tail after the same cuDNN call.
        out = self.upsampler(y.add_(last.bias.view(1, -1, 1, 1)))
        out += torch.nn.functional.interpolate(
            x, scale_factor=self.upscale, mode="nearest"
        )
        return out
    out = torch.empty(
        (x.shape[0], x.shape[1], x.shape[2] * r, x.shape[3] * r),
        device=x.device,
        dtype=x.dtype,
    ).contiguous(memory_format=self._tasTailFormat)
    return kernels.shuffleAddTail(y, last.bias, x, r, out)


def _shuffleFormat(channels, r, device, dtype):
    """The memory format F.pixel_shuffle gives a channels_last input."""
    probe = torch.zeros((1, channels * r * r, 3, 5), device=device, dtype=dtype)
    out = torch.nn.functional.pixel_shuffle(
        probe.contiguous(memory_format=torch.channels_last), r
    )
    if out.is_contiguous():
        return torch.contiguous_format
    if out.is_contiguous(memory_format=torch.channels_last):
        return torch.channels_last
    return None


def _fuseCompact(model, dtype, device) -> int:
    fused = _fusePairs(model.body, dtype, device)
    last = model.body[-1]
    scale = float(model.upscale)
    r = int(scale) if scale == int(scale) else 0
    if not (
        fused
        and r in (1, 2, 3, 4)
        and _plainConv(last)
        # The residual adds the input itself, channel for channel.
        and model.num_in_ch == model.num_out_ch
        and last.out_channels == model.num_out_ch * r * r
        and type(model.upsampler) is nn.PixelShuffle
        and model.upsampler.upscale_factor == r
    ):
        return fused
    outFormat = _shuffleFormat(model.num_out_ch, r, device, dtype)
    kernels = kernelsFor(dtype, device, (f"tail:{r}",))
    if outFormat is None or kernels is None:
        return fused
    model._tasTailFormat = outFormat
    _overrideForward(model, _compactForward, kernels)
    return fused + 1


def _conv3xc(c, x):
    """``Conv3XC.forward`` without the bias add; same lazy reparameterization."""
    if c.weight_concat is None:
        c.update_params()
    return _convNoBias(c.eval_conv, x)


class _FusedSPAB(nn.Module):
    """SPAB with its epilogues fused. Returns ``(out, out1, None)``: SPAN's
    forward discards the third value (``sim_att``)."""

    def __init__(self, block, kernels: _Kernels):
        super().__init__()
        self.block = block
        self.kernels = kernels

    def forward(self, x):
        k = self.kernels
        b = self.block
        if not k.fits(x):
            return b(x)
        y1 = _conv3xc(b.c1_r, x)
        y2 = y3 = None
        if k.fits(y1):
            k.biasSilu(y1, b.c1_r.eval_conv.bias, y1)
            y2 = _conv3xc(b.c2_r, y1)
        if y2 is not None and k.fits(y2):
            k.biasSilu(y2, b.c2_r.eval_conv.bias, y2)
            y3 = _conv3xc(b.c3_r, y2)
        if y3 is None or not k.fits(y3) or y3.shape != x.shape:
            return b(x)  # recomputes from x; only reachable on an odd layout
        # In place: y3 is dead after this, and each element reads only its own.
        return k.spanTail(y3, b.c3_r.eval_conv.bias, x, y3), y1, None


def _isSpab(m) -> bool:
    return (
        type(m).__name__ == "SPAB"
        and all(
            type(getattr(getattr(m, n, None), "eval_conv", None)) is nn.Conv2d
            and getattr(m, n).eval_conv.bias is not None
            and not getattr(m, n).has_relu
            and getattr(m, n).stride == 1
            for n in ("c1_r", "c2_r", "c3_r")
        )
        # out1 is returned SiLU'd only because act1 runs in place.
        and isinstance(getattr(m, "act1", None), nn.SiLU)
        and m.act1.inplace
    )


def _fuseSpan(model, dtype, device) -> int:
    blocks = [(n, c) for n, c in model.named_children() if _isSpab(c)]
    kernels = kernelsFor(dtype, device, ("silu", "spanTail")) if blocks else None
    if kernels is None:
        return 0
    for name, child in blocks:
        setattr(model, name, _FusedSPAB(child, kernels))
    return len(blocks)


def _convLeaky(k, conv, x, slope=0.1):
    """``F.leaky_relu(conv(x), slope, inplace=True)``, epilogue fused."""
    y = _convNoBias(conv, x)
    if k.fits(y):
        return k.biasLeaky(y, conv.bias, slope, y)
    return torch.nn.functional.leaky_relu(
        y.add_(conv.bias.view(1, -1, 1, 1)), slope, inplace=True
    )


def _deconvLeaky(k, deconv, x, slope=0.1):
    """``F.leaky_relu(deconv(x), slope, inplace=True)`` for a ConvTranspose2d,
    epilogue fused; the transposed conv is ``ConvTranspose2d.forward``'s own
    call with ``bias=None``."""
    outputPadding = deconv._output_padding(
        x, None, deconv.stride, deconv.padding, deconv.kernel_size, 2, deconv.dilation
    )
    y = torch.nn.functional.conv_transpose2d(
        x,
        deconv.weight,
        None,
        deconv.stride,
        deconv.padding,
        outputPadding,
        deconv.groups,
        deconv.dilation,
    )
    if k.fits(y):
        return k.biasLeaky(y, deconv.bias, slope, y)
    return torch.nn.functional.leaky_relu(
        y.add_(deconv.bias.view(1, -1, 1, 1)), slope, inplace=True
    )


# Upstream's UNet1/UNet2 forward (spandrel RealCUGAN upcunet_v3.py), line for
# line, with each conv + leaky_relu pair through _convLeaky/_deconvLeaky. The
# negative F.pad crops stay copies: as views they keep the uncropped tensors
# alive and the CUDA-graph pool grows ~60 MB at 720p for ~3% speed.


def _crop(x, n):
    return torch.nn.functional.pad(x, (-n, -n, -n, -n))


def _unet1Forward(self, x):
    k = self._tasKernels
    x1 = self.conv1(x)
    x2 = _convLeaky(k, self.conv1_down, x1)
    x1 = _crop(x1, 4)
    x2 = self.conv2(x2)
    x2 = _deconvLeaky(k, self.conv2_up, x2)
    x3 = _convLeaky(k, self.conv3, x1 + x2)
    return self.conv_bottom(x3)


def _unet2Forward(self, x, alpha: float = 1):
    k = self._tasKernels
    x1 = self.conv1(x)
    x2 = _convLeaky(k, self.conv1_down, x1)
    x1 = _crop(x1, 16)
    x2 = self.conv2(x2)
    x3 = _convLeaky(k, self.conv2_down, x2)
    x2 = _crop(x2, 4)
    x3 = self.conv3(x3)
    x3 = _deconvLeaky(k, self.conv3_up, x3)
    x4 = self.conv4(x2 + x3)
    x4 *= alpha
    x4 = _deconvLeaky(k, self.conv4_up, x4)
    x5 = _convLeaky(k, self.conv5, x1 + x4)
    return self.conv_bottom(x5)


_SUBCLASSES: dict = {}


def _overrideForward(module, forward, kernels) -> None:
    """Give ``module`` ``forward`` through a same-named subclass of its class.

    A closure stored on the instance would reference the module from its own
    __dict__ (a cycle that keeps the weights until the cyclic GC runs) and
    would still point at the original after a deepcopy."""
    base = type(module)
    cls = _SUBCLASSES.get((base, forward))
    if cls is None:
        cls = type(
            base.__name__,
            (base,),
            {
                "forward": forward,
                "__module__": __name__,
                "__qualname__": base.__qualname__,
            },
        )
        _SUBCLASSES[(base, forward)] = cls
    module._tasKernels = kernels
    module.__class__ = cls


def _isDeconv(m) -> bool:
    return (
        type(m) is nn.ConvTranspose2d
        and m.bias is not None
        and m.groups == 1
        and m.padding_mode == "zeros"
    )


def _unetFits(m, convs, deconvs) -> bool:
    return all(_plainConv(getattr(m, n, None)) for n in convs) and all(
        _isDeconv(getattr(m, n, None)) for n in deconvs
    )


def _fuseCugan(model, dtype, device) -> int:
    fused = 0
    for module in model.modules():
        if type(module).__name__ == "UNetConv" and isinstance(
            getattr(module, "conv", None), nn.Sequential
        ):
            fused += _fusePairs(module.conv, dtype, device)
    k = kernelsFor(dtype, device, ("leaky:0.1",))
    if k is None:
        return fused
    unet1, unet2 = getattr(model, "unet1", None), getattr(model, "unet2", None)
    if type(unet1).__name__ == "UNet1" and _unetFits(
        unet1, ("conv1_down", "conv3"), ("conv2_up",)
    ):
        _overrideForward(unet1, _unet1Forward, k)
        fused += 3
    if type(unet2).__name__ == "UNet2" and _unetFits(
        unet2, ("conv1_down", "conv2_down", "conv5"), ("conv3_up", "conv4_up")
    ):
        _overrideForward(unet2, _unet2Forward, k)
        fused += 5
    return fused


def fuseEpilogues(model: nn.Module) -> int:
    """Swap the fusable parts of ``model`` (a CUDA fp16/fp32 module in eval
    mode) for fused ones. Returns how many sites were fused (0: untouched)."""
    try:
        param = next(model.parameters())
    except StopIteration:
        return 0
    if not param.is_cuda or not torch.backends.cudnn.enabled:
        # The fused paths assume cuDNN's conv-then-bias-add_ split.
        return 0
    name = type(model).__name__
    if name == "SRVGGNetCompact":
        fuse = _fuseCompact
    elif name == "SPAN":
        fuse = _fuseSpan
    elif name == "UpCunet2x_fast":
        fuse = _fuseCugan
    else:
        return 0
    count = fuse(model, param.dtype, param.device)
    if count:
        logging.info(f"Fused epilogues: {count} sites in {name} ({param.dtype})")
    return count
