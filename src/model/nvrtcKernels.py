"""Toolkit-free runtime-compiled CUDA kernels (NVRTC + the driver API via ctypes).

``torch.cuda._compile_kernel`` needs a CUDA toolkit (``CUDA_HOME`` for its
include paths) and setuptools, which user machines and the portable build do
not have. This compiles with the NVRTC library torch already ships and loads
the cubin with the driver, so it only needs what any CUDA torch run has.
Kernels include no headers: fp16 <-> fp32 goes through inline PTX ``cvt``.

``compileModule`` raises RuntimeError when NVRTC or the driver cannot be
found or the source does not compile; callers keep their plain torch ops.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import sys
import threading

import torch

# fp16 <-> fp32 conversions without cuda_fp16.h. cvt.rn.f16.f32 is what
# __float2half (and so c10::Half(float)) compiles to.
HALF_HELPERS = r"""
__device__ __forceinline__ float h2f(unsigned short h) {
  float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ unsigned short f2h(float f) {
  unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
"""

_lock = threading.Lock()
_libs: tuple | None = None
_libsFailed = False
_modules: dict = {}


def _firstLoadable(names):
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _nvrtcCandidates():
    major = str(torch.version.cuda or "").split(".")[0]
    torchLib = os.path.join(os.path.dirname(torch.__file__), "lib")
    sitePackages = os.path.dirname(os.path.dirname(torch.__file__))
    if sys.platform == "win32":
        names = [f"nvrtc64_{major}0_0.dll"]
        patterns = [
            os.path.join(torchLib, "nvrtc64_*.dll"),
            os.path.join(sitePackages, "nvidia", "**", "nvrtc64_*.dll"),
        ]
    else:
        names = [f"libnvrtc.so.{major}", "libnvrtc.so"]
        patterns = [
            os.path.join(torchLib, "libnvrtc*.so*"),
            os.path.join(sitePackages, "nvidia", "**", "libnvrtc.so*"),
        ]
    for pattern in patterns:
        names += [
            p
            for p in sorted(glob.glob(pattern, recursive=True))
            if "builtins" not in os.path.basename(p)
        ]
    return names


def _getLibs():
    global _libs, _libsFailed
    if _libs is None and not _libsFailed:
        nvrtc = _firstLoadable(_nvrtcCandidates())
        driver = _firstLoadable(
            ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1"]
        )
        if nvrtc is None or driver is None:
            _libsFailed = True
        else:
            _libs = (nvrtc, driver)
    return _libs


def _compileCubin(nvrtc, source: str, arch: str) -> bytes:
    prog = ctypes.c_void_p()
    if nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), source.encode(), b"tas_kernels.cu", 0, None, None
    ):
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        options = [f"--gpu-architecture={arch}".encode()]
        optionArray = (ctypes.c_char_p * len(options))(*options)
        if nvrtc.nvrtcCompileProgram(prog, len(options), optionArray):
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        size = ctypes.c_size_t()
        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)):
            raise RuntimeError("nvrtcGetCUBINSize failed")
        cubin = ctypes.create_string_buffer(size.value)
        if nvrtc.nvrtcGetCUBIN(prog, cubin):
            raise RuntimeError("nvrtcGetCUBIN failed")
        return cubin.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


class Kernel:
    """One ``extern "C"`` kernel; launched on torch's current stream.

    Arguments: tensors (passed as device pointers), ints (C ``int``) and
    floats (C ``float``)."""

    def __init__(self, driver, function, device: int):
        self._driver = driver
        self._function = function
        self.device = device

    def __call__(self, grid, block, args) -> None:
        """``grid``/``block``: an int (1-D) or an (x, y, z) tuple."""
        gx, gy, gz = (grid, 1, 1) if isinstance(grid, int) else tuple(grid)
        bx, by, bz = (block, 1, 1) if isinstance(block, int) else tuple(block)
        keep = []
        pointers = (ctypes.c_void_p * len(args))()
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                value = ctypes.c_void_p(arg.data_ptr())
            elif isinstance(arg, float):
                value = ctypes.c_float(arg)
            else:
                value = ctypes.c_int(arg)
            keep.append(value)
            pointers[i] = ctypes.cast(ctypes.byref(value), ctypes.c_void_p)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        result = self._driver.cuLaunchKernel(
            self._function,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            0,
            ctypes.c_void_p(stream),
            pointers,
            None,
        )
        if result:
            raise RuntimeError(f"cuLaunchKernel failed with CUDA error {result}")


def _cacheDir() -> str:
    from src.model.registry import weightsDir

    return os.path.join(weightsDir, ".nvrtc-cache")


def _nvrtcVersion(nvrtc) -> str:
    major, minor = ctypes.c_int(), ctypes.c_int()
    if nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)):
        return "unknown"
    return f"{major.value}.{minor.value}"


def _cubinFor(nvrtc, source: str, arch: str, refresh: bool = False) -> bytes:
    """``source``'s cubin for ``arch``, from the disk cache when it has it.

    Keyed on the source, the arch and the NVRTC version; a cache that cannot
    be read or written is skipped."""
    digest = hashlib.sha256(
        f"{_nvrtcVersion(nvrtc)}|{arch}|{source}".encode()
    ).hexdigest()[:32]
    path = os.path.join(_cacheDir(), f"{digest}.cubin")
    if not refresh:
        try:
            with open(path, "rb") as f:
                cubin = f.read()
            if cubin:
                return cubin
        except OSError:
            pass
    cubin = _compileCubin(nvrtc, source, arch)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(cubin)
        os.replace(tmp, path)
    except OSError:
        pass
    return cubin


def compileModule(source: str, names, device=None) -> dict:
    """Compile ``source`` for ``device`` (default: the current one) and return
    ``{name: Kernel}``. Raises RuntimeError on any failure (no NVRTC or driver,
    ROCm, a compile error, a missing kernel).

    Cached per (source, names, device) for the life of the process, failures
    included, and the cubin on disk (``weights/.nvrtc-cache``)."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("NVRTC kernels need NVIDIA CUDA")
    index = torch.cuda.current_device() if device is None else device
    if isinstance(index, torch.device):
        index = index.index if index.index is not None else torch.cuda.current_device()
    key = (source, tuple(names), index)
    with _lock:
        cached = _modules.get(key)
        if cached is None:
            try:
                libs = _getLibs()
                if libs is None:
                    raise RuntimeError("NVRTC or the CUDA driver library not found")
                nvrtc, driver = libs
                props = torch.cuda.get_device_properties(index)
                arch = f"sm_{props.major}{props.minor}"
                with torch.cuda.device(index):
                    torch.cuda.current_stream()  # makes the primary context current
                    module = ctypes.c_void_p()
                    result = driver.cuModuleLoadData(
                        ctypes.byref(module), _cubinFor(nvrtc, source, arch)
                    )
                    if result:
                        # A damaged cached cubin: compile afresh once.
                        result = driver.cuModuleLoadData(
                            ctypes.byref(module),
                            _cubinFor(nvrtc, source, arch, refresh=True),
                        )
                    if result:
                        raise RuntimeError(f"cuModuleLoadData failed ({result})")
                kernels = {}
                for name in names:
                    function = ctypes.c_void_p()
                    if driver.cuModuleGetFunction(
                        ctypes.byref(function), module, name.encode()
                    ):
                        raise RuntimeError(f"no kernel named {name}")
                    kernels[name] = Kernel(driver, function, index)
                cached = kernels
            except Exception as e:
                cached = RuntimeError(f"NVRTC kernels unavailable: {e}")
            _modules[key] = cached
    if isinstance(cached, Exception):
        raise cached
    return cached


_SM_COUNT: dict = {}


def gridFor(items: int, device: int, block: int = 256) -> int:
    """Grid size for a grid-stride loop over ``items``."""
    sms = _SM_COUNT.get(device)
    if sms is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _SM_COUNT[device] = sms
    return max(1, min((items + block - 1) // block, sms * 16))
