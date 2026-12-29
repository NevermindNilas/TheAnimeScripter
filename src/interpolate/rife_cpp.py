import torch

from src.infra.logAndPrint import logAndPrint
from src.interpolate._timesteps import interpolateTimestep

_MAX = 65535


class RifeCpp:
    """RIFE on rife.cpp's own Vulkan kernels (the ``-vulkan`` method).

    Frames go to the engine and back with 16 bits per sample. The weights are
    part of the ``rife-cpp`` wheel, so there is nothing to download or build.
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

        self._interpolator = rife.Interpolator()
        self._picture = self._interpolator.picture
        self._frame0 = None

    def _asPicture(self, frame):
        # Rounded while the planes are still apart: a third of the time on the CPU.
        samples = frame.squeeze(0).float().clamp(0, 1).mul_(_MAX).round_()
        return self._picture(samples.to(torch.uint16).permute(1, 2, 0).contiguous())

    def cacheFrameReset(self, frame):
        # Scene-cut reset: the next pair starts at `frame`.
        self._frame0 = self._asPicture(frame)

    @torch.inference_mode()
    def __call__(self, frame, interpQueue, framesToInsert=1, timesteps=None):
        frame1 = self._asPicture(frame)
        if self._frame0 is None:
            self._frame0 = frame1
            return False

        for i in range(framesToInsert):
            t = interpolateTimestep(i, framesToInsert, timesteps)
            output = self._interpolator(self._frame0, frame1, t)
            output = output.permute(2, 0, 1).unsqueeze(0).contiguous()
            interpQueue.put(output.float().div_(_MAX).to(frame.dtype))

        self._frame0 = frame1
