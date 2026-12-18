"""DedupNet: a small CNN that decides whether frame B shows a real change over frame A.

Trained on anime (https://github.com/NevermindNilas/anime-dedup). It looks at two
frames at a working resolution of at most 540 lines and returns one logit: above 0
the picture changed, at or below 0 the frames are the same drawing and differ only
by compression artefacts. There is no threshold to tune; the calibration is folded
into the weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Frames of 720 lines and more are area-downscaled to this height.
WORK_HEIGHT = 540


def workSize(height: int, width: int) -> tuple[int, int]:
    """The (height, width) DedupNet looks at for a source frame size."""
    if height < 720:
        return height, width
    return WORK_HEIGHT, int(round(width * WORK_HEIGHT / height / 2)) * 2


def toWorkSize(frame: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) -> working resolution with a box filter, as in training."""
    height, width = frame.shape[-2:]
    workHeight, workWidth = workSize(height, width)
    if (workHeight, workWidth) == (height, width):
        return frame
    if (
        height % workHeight == 0
        and width % workWidth == 0
        and height // workHeight == width // workWidth
    ):
        # The same box filter as mode="area", several times faster.
        return F.avg_pool2d(frame, height // workHeight)
    return F.interpolate(frame, size=(workHeight, workWidth), mode="area")


class _ConvBNAct(nn.Sequential):
    def __init__(self, inChannels: int, outChannels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(inChannels, outChannels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
        )


class _Block(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.a = _ConvBNAct(channels, channels)
        self.b = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


class DedupNetArch(nn.Module):
    """Early fusion of (A, B - A, |B - A|), stride 16, max/mean pooled head.

    The module and parameter names match the released state dict.
    """

    def __init__(
        self,
        width=(16, 32, 64, 128),
        blocks=(1, 2, 2),
        diffGain: float = 8.0,
        head: int = 64,
    ):
        super().__init__()
        self.diffGain = diffGain
        w0, w1, w2, w3 = width
        self.stem = nn.Sequential(_ConvBNAct(9, w0, 2), _ConvBNAct(w0, w1, 2))
        self.s4 = nn.Sequential(*[_Block(w1) for _ in range(blocks[0])])
        self.d8 = _ConvBNAct(w1, w2, 2)
        self.s8 = nn.Sequential(*[_Block(w2) for _ in range(blocks[1])])
        self.d16 = _ConvBNAct(w2, w3, 2)
        self.s16 = nn.Sequential(*[_Block(w3) for _ in range(blocks[2])])
        self.cell = nn.Conv2d(w3, 1, 1)
        self.agg = nn.Sequential(
            nn.Linear(2 * w3 + 2, head), nn.ReLU(inplace=True), nn.Linear(head, 1)
        )

    def forward(self, a, b):
        """a, b: (N, 3, H, W) RGB in 0..1 at working resolution -> (N,) logits."""
        d = (b - a) * self.diffGain
        x = torch.cat([a, d, d.abs()], 1)
        x = self.s4(self.stem(x))
        x = self.s8(self.d8(x))
        x = self.s16(self.d16(x))
        cell = self.cell(x).flatten(1)
        pooled = torch.cat(
            [
                x.amax((2, 3)),
                x.mean((2, 3)),
                cell.amax(1, keepdim=True),
                cell.mean(1, keepdim=True),
            ],
            1,
        )
        return self.agg(pooled).squeeze(1)
