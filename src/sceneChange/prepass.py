"""
Whole-video scene-cut detectors for ``--scenechange``.

TransNetV2 and OmniShotCut score 100-frame windows, so neither can judge a ``(prev, curr)`` pair inside the frame loop the way the detectors in
``detector.py`` do. Holding a window of full-size frames in the chain would cost
about 1 GB at 1080p. They run once over the input before the pipeline starts
instead (``src/autoclip``'s own readers, at the models' tiny input sizes), and
the chain's scene-cut unit becomes a lookup of the frames they found.
"""

import gc
import logging

PREPASS_METHODS = (
    "transnetv2",
    "transnetv2-rocm",
    "omnishotcut",
    "omnishotcut-rocm",
    "transnetv2-kernel",
    "omnishotcut-kernel",
)


class PrepassSceneChange:
    """Scene-cut lookup: True for the slot whose frame opens a new shot.

    ``cutFrames`` are 0-based decoded-frame indices, each the first frame of a
    shot. The detector is asked with the slot's 1-based ``sourcePos`` (the scene
    cut node passes it to a detector that sets ``takesSourcePos``). A smooth
    dedup filter ahead of it drops slots, so positions can skip: a cut on any
    frame since the last call counts, as a dropped slot's own cut does. The
    first frame it is asked about is never a cut.
    """

    takesSourcePos = True
    supportsScoreReuse = False

    def __init__(self, cutFrames, frameCount=None):
        self.cutFrames = sorted({int(frame) for frame in cutFrames})
        # Frames the prepass scored, when it knows; only reported.
        self.frameCount = frameCount
        self._next = 0
        self._started = False

    def __call__(self, frame, sourcePos):
        index = sourcePos - 1
        cuts = self.cutFrames
        at = self._next
        hit = False
        while at < len(cuts) and cuts[at] <= index:
            at += 1
            hit = True
        self._next = at
        if not self._started:
            self._started = True
            return False
        return hit


def _scan(method, videoInput, inPoint, outPoint, threshold, half):
    """Run the autoclip detector for ``method`` and return its cut frames."""
    from src.factories.kernelFallback import runnableMethod

    # A -kernel method becomes its PyTorch one where the kernels cannot run.
    method = runnableMethod(method)
    title = f"Scene cuts ({method})"
    status = f"Detecting scene cuts ({method})..."
    base = method.removesuffix("-rocm")

    if base == "transnetv2":
        from src.autoclip.autoclipTransnetv2 import AutoClipTransnetv2

        scanner = AutoClipTransnetv2(
            videoInput, None, threshold, inPoint, outPoint, half, autoRun=False
        )
    elif base == "omnishotcut":
        from src.autoclip.autoclipOmniShotCut import AutoClipOmniShotCut

        scanner = AutoClipOmniShotCut(
            videoInput, None, inPoint, outPoint, autoRun=False
        )
    elif base == "transnetv2-kernel":
        from src.autoclip.kernel import AutoClipTransnetv2Kernel

        scanner = AutoClipTransnetv2Kernel(
            videoInput, None, threshold, inPoint, outPoint, half, autoRun=False
        )
    elif base == "omnishotcut-kernel":
        from src.autoclip.kernel import AutoClipOmniShotCutKernel

        scanner = AutoClipOmniShotCutKernel(
            videoInput, None, inPoint, outPoint, autoRun=False
        )
    else:
        raise ValueError(f"Unknown scene-cut prepass method: {method}")

    # Frame k of the scan has to be frame k of the run that follows.
    scanner.exactIndex = True
    scanner.barTitle = title
    scanner.barStatus = status
    return scanner.detectCutFrames()


def buildPrepassDetector(method, videoInput, inPoint, outPoint, threshold, half):
    """Scan ``videoInput`` for cuts with an autoclip detector; return the lookup.

    The scan's model, CUDA graph and reader are gone when this returns (the
    lookup keeps plain ints), so the run that follows has the GPU to itself.
    """
    try:
        frames = [
            int(f)
            for f in _scan(method, videoInput, inPoint, outPoint, threshold, half)
        ]
    except Exception as error:
        raise RuntimeError(
            f"--scenechange {method} could not scan {videoInput} for scene cuts: "
            f"{error}. The per-frame detectors (ssim-cuda, mse-cuda, "
            "maxxvit-tensorrt) do not need the scan."
        ) from error
    finally:
        gc.collect()

    logging.info(f"Scene-cut prepass ({method}): {len(frames)} cuts at {frames}")
    return PrepassSceneChange(frames)
