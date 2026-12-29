import logging
import os

import torch

from src.autoclip._frames import eightBit, openResizedReader, warnIfVariableRate
from src.autoclip._results import runAutoclip, writeCutResults
from src.infra.cudaStreams import waitForCaller
from src.infra.logAndPrint import logAndPrint
from src.infra.progressBarLogic import ProgressBarLogic
from src.io.getVideoMetadata import isTrimUnset
from src.model.download import downloadModels
from src.model.registry import modelsMap, weightsDir


def cutTimes(preds, threshold, startSec, fps):
    """Cut timestamps (seconds) from TransNetV2's per-frame probabilities.

    The first frame of a run above ``threshold`` is the last frame of the
    outgoing shot (upstream's ``predictions_to_scenes`` ends the scene there),
    so the cut is written at the next frame, where the new shot starts, as the
    other autoclip methods do.
    """
    return [startSec + frame / fps for frame in cutFrameIndices(preds, threshold)]


def cutFrameIndices(preds, threshold):
    """The frame each new shot starts on, from the per-frame probabilities.

    0-based, relative to the first frame scored. A run that starts on the last
    frame gives an index one past the end, as ``cutTimes`` has always written.
    """
    frames = []
    prevHigh = False
    for i, p in enumerate(preds):
        high = p > threshold
        if high and not prevHigh and i > 0:
            frames.append(i + 1)
        prevHigh = high
    return frames


class AutoClipTransnetv2:
    """
    Scene-change autoclip using TransNetV2 (Soucek & Lokoc, ACM MM 2024).

    Streams nelux-decoded frames at the model's native 48x27 resolution in
    non-overlapping STRIDE-sized chunks. A rolling buffer of WINDOW+STRIDE
    frames feeds the sliding-window inference (window=100, stride=50, keep
    middle 50). Per-frame logits go through sigmoid; rising-edge crossings
    of the threshold mark scene cuts.

    Memory bound is ~3 chunks (~600 KB at 48x27x3 uint8) regardless of video
    length — a 4-hour movie buffers no more than a 1-minute clip.
    """

    H, W = 27, 48
    WINDOW = 100
    STRIDE = 50
    PAD_LEFT = 25
    PAD_RIGHT_BASE = 25

    # What a --scenechange prepass overrides on its instance (class-level, so
    # an instance built without __init__ still runs as --autoclip does).
    exactIndex = False
    label = "transnetv2"
    barTitle = "AutoClip (transnetv2)"
    barStatus: str | None = None

    def __init__(
        self, input, output, threshold, inPoint, outPoint, half, *, autoRun=True
    ):
        self.input = input
        self.output = output
        self.threshold = threshold
        self.inPoint = inPoint
        self.outPoint = outPoint
        self.half = half

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            logAndPrint(
                "CUDA not available; running TransNetV2 on CPU. This will be "
                "significantly slower (~5-10x).",
                "yellow",
            )

        self._loadModel()

        if autoRun:
            runAutoclip(self._run, self.label, self.output)

    def _resolveModelPath(self):
        filename = modelsMap("transnetv2")
        modelPath = os.path.join(weightsDir, "transnetv2", filename)
        if not os.path.exists(modelPath):
            modelPath = downloadModels("transnetv2")
        return modelPath

    def _loadModel(self):
        from src.autoclip.transnetv2_arch import TransNetV2

        modelPath = self._resolveModelPath()
        logging.info(f"Loading TransNetV2 weights from {modelPath}")
        # Drop the many_hot head: it doubles the dict-output path with no
        # autoclip use, and dict outputs complicate CUDA-graph capture.
        # strict=False so the unused cls_layer2.* keys in the checkpoint
        # are silently ignored.
        self.model = TransNetV2(use_many_hot_targets=False)
        state = torch.load(modelPath, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=False)
        self.model.eval()
        self.model.to(self.device)
        # Note: channels_last_3d was tried and benchmarked ~10% slower for
        # this model. cuDNN's NDHWC Conv3d kernels aren't well-tuned for
        # TransNet's separable conv blocks at tiny spatial dims (27x48 down
        # to 3x6). Stay in NCHW.
        self._setupCudaGraph()

    def _setupCudaGraph(self):
        """Capture inference once with a static input tensor; replay per
        window. Falls back to plain forward if capture fails."""
        self.cudaGraph = None
        if self.device.type != "cuda":
            return
        try:
            self.staticInput = torch.zeros(
                (1, self.WINDOW, self.H, self.W, 3),
                dtype=torch.uint8,
                device=self.device,
            )
            self.cudaStream = torch.cuda.Stream()
            waitForCaller(self.cudaStream)
            with torch.cuda.stream(self.cudaStream):
                with torch.inference_mode():
                    for _ in range(3):
                        warm = self.model(self.staticInput)
            self.cudaStream.synchronize()
            self.staticLogits = torch.empty_like(warm)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.cudaStream):
                with torch.inference_mode():
                    out = self.model(self.staticInput)
                    self.staticLogits.copy_(out)
            self.cudaGraph = graph
            logging.info("TransNetV2 CUDA graph captured")
        except Exception as e:
            logging.warning(
                f"CUDA graph capture failed for TransNetV2: {e}. "
                f"Falling back to eager forward."
            )
            self.cudaGraph = None

    def _openDecoder(self):
        return openResizedReader(
            self.input,
            self.W,
            self.H,
            self.inPoint,
            self.outPoint,
            exactIndex=self.exactIndex,
        )

    @torch.inference_mode()
    def _runWindow(self, window):
        """One inference call. window: [WINDOW, H, W, 3] uint8 CPU tensor."""
        batched = window.unsqueeze(0)
        if self.cudaGraph is not None:
            waitForCaller(self.cudaStream)
            with torch.cuda.stream(self.cudaStream):
                self.staticInput.copy_(batched, non_blocking=True)
                self.cudaGraph.replay()
            self.cudaStream.synchronize()
            logits = self.staticLogits
        else:
            logits = self.model(batched.to(self.device, non_blocking=True))
        return torch.sigmoid(logits[0, :, 0])  # [WINDOW] on device

    def _decodeChunk(self, decoderIter, want):
        """Pull up to `want` frames from the nelux iterator and stack them.

        nelux 0.9.2+ allocates a fresh tensor per iteration (verified via
        ``data_ptr()``), so no clone is required. Older versions reused one
        underlying buffer and would have needed ``f.clone()`` here.
        """
        chunk = []
        for _ in range(want):
            try:
                chunk.append(next(decoderIter))
            except StopIteration:
                break
        if not chunk:
            return None
        return eightBit(torch.stack(chunk, dim=0))

    def _run(self):
        preds, fps, startFrame = self._predictions()
        writeCutResults(
            cutTimes(preds, self.threshold, startFrame / fps, fps), self.output
        )

    def detectCutFrames(self):
        """The frames that open a new shot, 0-based from the first trimmed frame."""
        preds, _, _ = self._predictions()
        return [f for f in cutFrameIndices(preds, self.threshold) if f < len(preds)]

    def _predictions(self):
        """``(per-frame cut probabilities, fps, startFrame)`` over the trim."""
        decoderIter, fps, startFrame, endFrame = self._openDecoder()
        if not self.exactIndex:
            # Cut times are frame index / average fps; a prepass uses indices.
            warnIfVariableRate(self.input, fps)
        # A trimmed stream is exactly its range, so decoding stops there, as
        # it always did. One that starts at frame 0 with no out point (an in
        # point that rounds to 0 included) ends where the decoder does: its
        # endFrame is the container's header count, a progress estimate.
        # An exact-index stream stops itself at the out point.
        if self.exactIndex or (startFrame == 0 and isTrimUnset(self.outPoint)):
            cap = None
        else:
            cap = endFrame - startFrame

        # Pull the first real chunk so we have a first-frame template to
        # replicate for the PAD_LEFT prefix.
        firstChunk = self._decodeChunk(decoderIter, self.STRIDE)
        if firstChunk is None or firstChunk.shape[0] == 0:
            raise RuntimeError(f"Decoded zero frames from {self.input}")
        firstFrame = firstChunk[0:1]
        lastFrame = firstChunk[-1:]

        # Seed buffer with PAD_LEFT replicated copies of the first frame
        # followed by the first real chunk.
        buf = torch.cat(
            [firstFrame.expand(self.PAD_LEFT, -1, -1, -1), firstChunk], dim=0
        )
        decodedSoFar = firstChunk.shape[0]
        endOfStream = cap is not None and decodedSoFar >= cap

        # The original TransNet padding recipe: PAD_LEFT copies of the first
        # frame, then copies of the last one until the window whose middle
        # slice holds the final real frame is full. Window k's middle covers
        # real frames [k*STRIDE, (k+1)*STRIDE), so the windows run until one
        # starts past the last real frame, which is known once the stream ends.
        cutPredsCpu = []  # list of [STRIDE]-sized tensors (each on CPU)
        winIdx = 0
        with ProgressBarLogic(
            endFrame - startFrame, title=self.barTitle, status=self.barStatus
        ) as pbar:
            while True:
                # Refill the buffer until it holds at least WINDOW frames.
                while buf.shape[0] < self.WINDOW:
                    if not endOfStream:
                        want = (
                            self.STRIDE
                            if cap is None
                            else min(self.STRIDE, cap - decodedSoFar)
                        )
                        chunk = self._decodeChunk(decoderIter, want)
                        if chunk is None or chunk.shape[0] == 0:
                            endOfStream = True
                            continue
                        decodedSoFar += chunk.shape[0]
                        if cap is not None and decodedSoFar >= cap:
                            endOfStream = True
                        lastFrame = chunk[-1:]
                        buf = torch.cat([buf, chunk], dim=0)
                    else:
                        # Past end: replicate last decoded frame.
                        need = self.WINDOW - buf.shape[0]
                        buf = torch.cat(
                            [buf, lastFrame.expand(need, -1, -1, -1)], dim=0
                        )

                realStart = winIdx * self.STRIDE
                if endOfStream and realStart >= decodedSoFar:
                    break

                window = buf[: self.WINDOW]
                probs = self._runWindow(window)  # [WINDOW] on device
                middle = probs[self.PAD_LEFT : self.PAD_LEFT + self.STRIDE].cpu()
                cutPredsCpu.append(middle)

                realEnd = realStart + self.STRIDE
                if endOfStream:
                    realEnd = min(decodedSoFar, realEnd)
                pbar.advance(realEnd - realStart)

                # Slide forward by STRIDE.
                buf = buf[self.STRIDE :]
                winIdx += 1

            n = decodedSoFar if cap is None else min(decodedSoFar, cap)
            pbar.updateTotal(n)  # the container's count can be wrong

        return torch.cat(cutPredsCpu, dim=0)[:n].numpy(), fps, startFrame
