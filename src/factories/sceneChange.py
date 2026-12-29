"""
Streaming scene-change detector factory.

buildSceneChangeProcess(self) -> callable(frame) -> bool

Only built when ``--scenechange`` is set next to an interpolation (a chain
unit) or ``--moblur`` (src/factories/standalone.py:motionBlur). The
returned callable holds its own reference frame and returns True on a hard cut.
Mirrors src/factories/dedup.py. The autoclip methods cannot judge one pair of
frames: they scan the whole input here and return a lookup that takes
``(frame, sourcePos)`` (``src/sceneChange/prepass.py``).
"""

from src.sceneChange.prepass import PREPASS_METHODS


def buildSceneChangeProcess(self):
    method = self.sceneChangeMethod
    threshold = self.sceneChangeThreshold

    if method == "maxxvit-kernel":
        from src.factories.kernelFallback import runnableMethod

        # The ONNX backends run the same weights where the kernels cannot.
        method = runnableMethod(method)

    match method:
        case "ssim":
            from src.sceneChange.detector import SceneChangeSSIM

            return SceneChangeSSIM(threshold)

        case "ssim-cuda":
            from src.sceneChange.detector import SceneChangeSSIMCuda

            return SceneChangeSSIMCuda(threshold, self.half)

        case "ssim-rocm":
            from src.sceneChange.detector import SceneChangeSSIMROCm

            return SceneChangeSSIMROCm(threshold, self.half)

        case "mse":
            from src.sceneChange.detector import SceneChangeMSE

            return SceneChangeMSE(threshold)

        case "mse-cuda":
            from src.sceneChange.detector import SceneChangeMSECuda

            return SceneChangeMSECuda(threshold, self.half)

        case "mse-rocm":
            from src.sceneChange.detector import SceneChangeMSEROCm

            return SceneChangeMSEROCm(threshold, self.half)

        case "maxxvit-tensorrt" | "maxxvit-directml":
            from src.sceneChange.detector import SceneChangeScorer6chDetector

            return SceneChangeScorer6chDetector(method, threshold, self.half, size=224)

        case "maxxvit-kernel":
            from src.sceneChange.detector import SceneChangeMaxxvitKernel

            return SceneChangeMaxxvitKernel(
                threshold, self.half, self.height, self.width
            )

        case _ if method in PREPASS_METHODS:
            # Whole-video detectors: scan the input now, look the cuts up later.
            from src.sceneChange.prepass import buildPrepassDetector

            return buildPrepassDetector(
                method, self.input, self.inpoint, self.outpoint, threshold, self.half
            )

        case _:
            raise ValueError(f"Unknown scene-cut method: {method}")
