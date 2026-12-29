"""Builds duplicate-frame detectors.

buildDedupProcess(self, method=None, sens=None, width=None, height=None) -> callable
"""


def buildDedupProcess(self, method=None, sens=None, width=None, height=None):
    """Build a duplicate detector.

    ``method``/``sens`` default to the --dedup knobs, which is how the standalone
    --dedup run (``src/factories/standalone.py:dedup``) calls it. `--smooth_dedup`
    drives the same backends off its own --smooth_dedup_method/--smooth_dedup_sens,
    so it passes them in.
    ``width``/``height`` are the frame size the detector sees (FlowNetS and the -kernel
    detectors are built for it); they default to the source size.
    """
    method = self.dedupMethod if method is None else method
    sens = self.dedupSens if sens is None else sens
    width = self.width if width is None else width
    height = self.height if height is None else height

    from src.factories.kernelFallback import runnableMethod

    # A -kernel method becomes its PyTorch one where the kernels cannot run.
    method = runnableMethod(method)

    match method:
        case "ssim":
            from src.dedup.dedup import DedupSSIM

            return DedupSSIM(
                sens,
            )

        case "mse":
            from src.dedup.dedup import DedupMSE

            return DedupMSE(
                sens,
            )

        case "ssim-cuda":
            from src.dedup.dedup import DedupSSIMCuda

            return DedupSSIMCuda(
                sens,
                self.half,
            )

        case "ssim-rocm":
            from src.dedup.dedup import DedupSSIMROCm

            return DedupSSIMROCm(
                sens,
                self.half,
            )

        case "block":
            from src.dedup.dedup import DedupBlock

            return DedupBlock(sens)

        case "dedupnet":
            from src.dedup.dedup import DedupNet

            # One fixed decision: the sensitivity does not apply.
            return DedupNet(half=self.half)

        case "vmaf" | "vmaf-cuda" | "vmaf-rocm":
            from src.dedup.dedup import DedupVMAF

            return DedupVMAF(
                dedupMethod=method,
                treshold=sens,
                half=self.half,
            )

        case "mse-cuda":
            from src.dedup.dedup import DedupMSECuda

            return DedupMSECuda(
                sens,
                self.half,
            )

        case "mse-rocm":
            from src.dedup.dedup import DedupMSEROCm

            return DedupMSEROCm(
                sens,
                self.half,
            )

        case "flownets":
            from src.dedup.dedup import DedupFlownetS

            return DedupFlownetS(
                half=self.half,
                dedupSens=sens,
                height=height,
                width=width,
            )

        case "flownets-kernel":
            from src.dedup.kernel import DedupFlownetSKernel

            return DedupFlownetSKernel(
                half=self.half,
                dedupSens=sens,
                height=height,
                width=width,
            )

        case "dedupnet-kernel":
            from src.dedup.kernel import DedupNetKernel

            # One fixed decision: the sensitivity does not apply.
            return DedupNetKernel(half=self.half, height=height, width=width)

        case "block-kernel":
            from src.dedup.kernel import DedupBlockKernel

            return DedupBlockKernel(sens, half=self.half, height=height, width=width)

        case "flownets-rocm":
            from src.dedup.dedup import DedupFlownetSROCm

            return DedupFlownetSROCm(
                half=self.half,
                dedupSens=sens,
                height=height,
                width=width,
            )

        case _:
            raise ValueError(f"No dedup backend is wired up for method '{method}'.")
