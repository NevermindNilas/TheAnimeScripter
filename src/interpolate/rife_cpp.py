import torch

from src.infra.isCudaInit import CudaChecker
from src.infra.logAndPrint import logAndPrint
from src.interpolate._padding import _padMultiple
from src.interpolate._timesteps import interpolateTimestep
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap

checker = CudaChecker()

_MAX = 65535


class RifeCpp:
    """RIFE on rife.cpp's own kernels (the ``-vulkan`` methods).

    ``rife4.25-lite-vulkan`` runs the original weights at the full size and
    samples the frames bilinearly, like the other rife4.25-lite methods, but its
    network sees the brightness of the frames only.
    ``rife4.25-lite-enhanced-vulkan`` runs the engine's defaults with the fine-tuned
    weights inside the ``rife-cpp`` wheel.

    Frames go to the engine and back with 16 bits per sample. With CUDA they are in
    the card's memory, so rife.cpp's CUDA kernels run there and read and write them
    in place. Vulkan cannot reach torch's memory: a ROCm frame goes through the CPU.
    """

    def __init__(self, interpolateMethod, ensemble=False):
        try:
            import rife  # ty: ignore[unresolved-import]
        except ImportError as error:
            message = (
                f"{interpolateMethod} needs the rife-cpp package: pip install rife-cpp"
            )
            logAndPrint(message, "red", level="ERROR")
            raise ImportError(message) from error

        if ensemble:
            logAndPrint(
                f"{interpolateMethod} has no ensemble; running without it.", "yellow"
            )

        self._cuda = checker.cudaAvailable and not checker.isRocm
        options = {"backend": "cuda" if self._cuda else "vulkan"}
        self._multiple = 1
        if interpolateMethod == "rife4.25-lite-vulkan":
            # Zero-padded like on CUDA; rife.cpp itself would stretch the frame.
            self._multiple = _padMultiple("rife4.25-lite", 1, False)
            modelPath = resolveWeightPath(
                interpolateMethod, modelsMap(interpolateMethod)
            )
            options |= {
                "model": modelPath,
                "level": "all/4",
                "off": ("all",),
                "output_filter": "bilinear",
            }
        self._interpolator = rife.Interpolator(**options)
        # On CUDA the samples stay where _asPicture puts them, without a copy.
        self._picture = rife.Picture.lent if self._cuda else self._interpolator.picture
        self._frame0 = None

    def _asPicture(self, frame):
        # Rounded while the planes are still apart: a third of the time on the CPU.
        samples = frame.squeeze(0).float().clamp(0, 1).mul_(_MAX).round_()
        samples = samples.to(torch.uint16).permute(1, 2, 0)
        height, width = samples.shape[:2]
        right, bottom = -width % self._multiple, -height % self._multiple
        if right or bottom:
            padded = samples.new_zeros(height + bottom, width + right, 3)
            padded[:height, :width] = samples
            samples = padded
        samples = samples.contiguous()
        self._finish()
        return self._picture(samples)

    def _finish(self):
        # rife.cpp runs on a stream of its own, and the caller may reuse its frame.
        if self._cuda:
            torch.cuda.current_stream().synchronize()

    def cacheFrameReset(self, frame):
        # Scene-cut reset: the next pair starts at `frame`.
        self._frame0 = self._asPicture(frame)

    @torch.inference_mode()
    def __call__(self, frame, interpQueue, framesToInsert=1, timesteps=None):
        frame1 = self._asPicture(frame)
        if self._frame0 is None:
            self._frame0 = frame1
            return False

        height, width = frame.shape[-2:]
        for i in range(framesToInsert):
            t = interpolateTimestep(i, framesToInsert, timesteps)
            output = self._interpolator(self._frame0, frame1, t)
            output = output[:height, :width].permute(2, 0, 1).unsqueeze(0)
            output = output.to(torch.float32, memory_format=torch.contiguous_format)
            output = output.div_(_MAX).to(frame.dtype)
            self._finish()
            interpQueue.put(output)

        self._frame0 = frame1
