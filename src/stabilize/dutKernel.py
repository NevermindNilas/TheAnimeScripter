"""``--stabilize_method dut-kernel``: DUT's networks and warp on tas-kernels (0.9.0+).

``VideoStabilizeDUT`` with its stages on the CUDA kernels: the same weights, passes,
readers, writers and error reporting. k-means and RANSAC stay on the CPU, between the
stages.

It does not give ``dut``'s bits. Where a pair needs two homographies, ``dut`` inverts one
badly conditioned fp32 matrix per mesh cell, which puts keypoints up to 3 px off (16 px
when the inverse runs on the CPU); ``homographies`` here solves the cells in closed form.
"""

import importlib
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.infra.cudaStreams import waitForCaller
from src.io.ffmpegSettings import closeWriterAndDrainReader
from src.io.runOutcome import truncatedDecodeError
from src.model.download import resolveWeightPath
from src.model.registry import modelsMap
from src.stabilize.dut import config as dutCfg
from src.stabilize.dut.projection import MotionDistanceMeasure, _kmeans2Cluster
from src.stabilize.dutStabilizer import PROPAGATE_IN_FLIGHT, VideoStabilizeDUT
from src.upscale.kernel import finishStream, readStateDict

_COLS = dutCfg.WIDTH // dutCfg.PIXELS
_ROWS = dutCfg.HEIGHT // dutCfg.PIXELS


def _homography(old, new):
    """The RANSAC homography from ``old`` to ``new``, or None when there is none."""
    return cv2.findHomography(old, new, cv2.RANSAC)[0]


def _project(homography, x, y):
    """Where ``homography`` puts the points (x, y): ``[..., 2]`` (x, y), fp64."""
    h = homography
    z = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    return np.stack(
        [
            (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / z,
            (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / z,
        ],
        -1,
    )


def _cross(a, b):
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]


def _throughCells(points, vertices):
    """``points`` ``[N, 2]`` (x, y) moved by the homographies that take the corners of
    their mesh cells to ``vertices`` ``[_ROWS, _COLS, 2]``, solved in closed form (the
    square-to-quadrilateral mapping) instead of by a matrix inverse per cell."""
    cell = dutCfg.PIXELS
    cx = np.minimum(points[:, 0] // cell, _COLS - 2).astype(int)
    cy = np.minimum(points[:, 1] // cell, _ROWS - 2).astype(int)
    u = (points[:, 0:1].astype(np.float64) - cx[:, None] * cell) / cell
    v = (points[:, 1:2].astype(np.float64) - cy[:, None] * cell) / cell
    # The images of the unit square's corners (0, 0), (1, 0), (1, 1), (0, 1).
    a, b = vertices[cy, cx], vertices[cy, cx + 1]
    c, d = vertices[cy + 1, cx + 1], vertices[cy + 1, cx]
    s, p, q = a - b + c - d, b - c, d - c
    with np.errstate(divide="ignore", invalid="ignore"):
        g, h = _cross(s, q) / _cross(p, q), _cross(p, s) / _cross(p, q)
        moved = ((b - a + g * b) * u + (d - a + h * d) * v + a) / (g * u + h * v + 1)
    # A cell folded onto a line has no homography: bilinear between its corners.
    bad = ~np.isfinite(moved).all(1)
    if bad.any():
        blend = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
        moved[bad] = blend[bad]
    return moved


def homographies(keypoints, motion):
    """``projection.multiHomoEstimate``'s CPU part for MotionProModel.

    ``keypoints`` ``[512, 2]`` (y, x) and ``motion`` ``[512, 2]`` (x, y) are arrays.
    Returns fp32 arrays: where one global homography, or the blend of two when the motion
    has two clusters, puts the keypoints, ``[512, 2]`` (x, y); and mesh vertex - its
    projection, ``[1200, 2]`` (x, y).
    """
    old = keypoints[:, ::-1].astype(np.float32)
    new = old + motion
    moved = new - old

    labels = _kmeans2Cluster(moved)
    if labels.sum() > dutCfg.TOPK / 2:
        labels = 1 - labels
    minor = labels == 1

    first = _homography(old[~minor], new[~minor])
    if first is None:
        first = np.eye(3)

    gridX, gridY = np.meshgrid(
        np.arange(0, dutCfg.WIDTH, dutCfg.PIXELS),
        np.arange(0, dutCfg.HEIGHT, dutCfg.PIXELS),
    )
    grid = np.stack([gridX, gridY], -1)
    vertices = _project(first, gridX, gridY)

    if minor.sum() > dutCfg.THRESHOLDPOINT and MotionDistanceMeasure(
        moved[~minor].mean(0), moved[minor].mean(0)
    ):
        second = _homography(old[minor], new[minor])
        if second is None:
            second = first
        # Each vertex follows the two by the share of the minor cluster around it.
        near = (new[:, 0] - gridX[..., None]) ** 2 + (
            new[:, 1] - gridY[..., None]
        ) ** 2 < dutCfg.RADIUS**2
        share = ((near & minor).sum(-1) / (near.sum(-1) + 1e-9))[..., None]
        vertices = share * _project(second, gridX, gridY) + (1 - share) * vertices
        projected = _throughCells(old, vertices)
    else:
        projected = _project(first, old[:, 0], old[:, 1])

    return (
        projected.astype(np.float32),
        (grid - vertices).reshape(-1, 2).astype(np.float32),
    )


def _event():
    """An event the host waits on: asleep under --low_cpu, as ``finishStream`` does."""
    lowCpu = getattr(torch.cuda.Stream.synchronize, "_tasHybridWait", False)
    return torch.cuda.Event(blocking=lowCpu)


class _Pair:
    """Host copies of one frame pair's keypoints and motion, on their way to the CPU part."""

    def __init__(self):
        size = (dutCfg.TOPK, 2)
        self.keypoints = torch.empty(size, dtype=torch.int32).pin_memory()
        self.motion = torch.empty(size, dtype=torch.float32).pin_memory()
        self.ready = _event()


class VideoStabilizeDUTKernel(VideoStabilizeDUT):
    """``VideoStabilizeDUT`` on the kernels; see the top of the file."""

    def _loadModels(self):
        self.dut = importlib.import_module("tas_kernels.dut")

        def weights(name):
            path = resolveWeightPath(name, modelsMap(name))
            return readStateDict(path, trusted=True)

        self.rfDet = self.dut.RfDetModel(weights("dut_rfdet"), rgb8=True)
        self.pwcNet = self.dut.PwcNetModel(weights("dut_pwcnet"), rgb8=True)
        self.motionPro = self.dut.MotionProModel(weights("dut_motionpro"))
        self.smoother = self.dut.SmootherModel(weights("dut_smoother"))

    @torch.no_grad()
    def _analyzeFrames(self, progressBar=None, advance=1):
        size = (dutCfg.HEIGHT, dutCfg.WIDTH, 3)
        # Every upload, flow and keypoint search runs on this one stream, in order, so
        # one device frame and one set of last keypoints are enough. The propagator
        # thread alone uses the other stream.
        stream, propagateStream = torch.cuda.Stream(), torch.cuda.Stream()
        waitForCaller(stream)
        waitForCaller(propagateStream)
        # Host frames, each with the event that says its upload is done.
        uploads = [
            (torch.empty(size, dtype=torch.uint8).pin_memory(), _event())
            for _ in range(3)
        ]
        # More than can be in flight: a pair is taken again only after its result is in.
        pairs = [_Pair() for _ in range(PROPAGATE_IN_FLIGHT + 2)]
        small = torch.empty(size, dtype=torch.uint8, device=self.device)
        prevKpts = torch.empty((dutCfg.TOPK, 2), dtype=torch.int32, device=self.device)

        @torch.no_grad()  # grad mode is thread-local
        def propagate(pair):
            pair.ready.synchronize()
            projected, grid = homographies(pair.keypoints.numpy(), pair.motion.numpy())
            with torch.cuda.stream(propagateStream):
                return self.motionPro(
                    pair.keypoints,
                    pair.motion,
                    torch.from_numpy(projected),
                    torch.from_numpy(grid),
                ).cpu()

        frameCount = 0
        gridMotions = []
        pending = deque()
        analysisStart = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=1) as propagator:
                # To the sentinel, as in VideoStabilizeDUT: totalFrames is an estimate.
                while (frame := self.readBuffer.read()) is not None:
                    if frame.dtype != np.uint8:
                        frame = (frame >> 8).astype(np.uint8)
                    host, uploaded = uploads[frameCount % len(uploads)]
                    uploaded.synchronize()  # of three frames ago
                    host.copy_(
                        torch.from_numpy(
                            cv2.resize(
                                frame,
                                (dutCfg.WIDTH, dutCfg.HEIGHT),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        )
                    )
                    with torch.cuda.stream(stream):
                        small.copy_(host, non_blocking=True)
                        uploaded.record(stream)
                        if frameCount == 0:
                            self.pwcNet.start(small)
                        else:
                            pair = pairs[frameCount % len(pairs)]
                            motion = self.pwcNet(small, prevKpts)
                            pair.keypoints.copy_(prevKpts, non_blocking=True)
                            pair.motion.copy_(motion, non_blocking=True)
                            pair.ready.record(stream)
                            pending.append(propagator.submit(propagate, pair))
                        # After the copies above: they read the last frame's keypoints.
                        prevKpts.copy_(self.rfDet(small)[0])
                    while len(pending) > PROPAGATE_IN_FLIGHT:
                        gridMotions.append(pending.popleft().result())

                    frameCount += 1
                    if progressBar is not None:
                        progressBar(advance)

                    if (
                        self.readBuffer.isReadFinished()
                        and self.readBuffer.isQueueEmpty()
                    ):
                        break

                while pending:
                    gridMotions.append(pending.popleft().result())
        finally:
            # Nothing may still run on the buffers above, whatever was raised.
            finishStream(stream)
            finishStream(propagateStream)

        self.gridMotions = gridMotions
        self.analyzedFrames = frameCount
        elapsed = time.perf_counter() - analysisStart
        logging.info(
            f"DUT analyzed {frameCount} frames for stabilization in "
            f"{elapsed:.1f}s ({frameCount / max(elapsed, 1e-6):.2f} fps)"
        )

    def _smoothChunked(self, path):
        # The model splits a long clip itself, with the result of the whole one.
        stream = torch.cuda.Stream()
        waitForCaller(stream)
        with torch.cuda.stream(stream):
            smoothed = self.smoother(path)
        finishStream(stream)
        return smoothed

    @torch.no_grad()
    def _renderFrames(self, progressBar=None, advance=1):
        frameCount = 0
        try:
            stream = torch.cuda.Stream()
            waitForCaller(stream)
            # [T, 2, 30, 40]; one upload instead of one per frame.
            moves = (
                None
                if self.gridDisplacement is None
                else self.gridDisplacement[0]
                .transpose(0, 1)
                .contiguous()
                .to(self.device)
            )
            numCorrected = 0 if moves is None else moves.shape[0]
            warp = None

            # The frame-count rules are VideoStabilizeDUT._renderFrames': frames past
            # the last correction are written as they are.
            while (frame := self.readBuffer.read()) is not None:
                isRgb8 = frame.dtype == np.uint8
                if frameCount < numCorrected:
                    if warp is None:
                        warp = self.dut.MeshWarpModel(
                            self.height, self.width, rgb8=isRgb8
                        )
                        waitForCaller(stream)
                    with torch.cuda.stream(stream):
                        # A >8-bit source decodes to uint16, warped in fp32.
                        source = torch.from_numpy(frame).to(
                            self.device,
                            dtype=torch.uint8 if isRgb8 else torch.float32,
                        )
                        warped = warp(source, moves[frameCount])
                        if not isRgb8:
                            warped = warped.clamp(0.0, 65535.0)
                        stabilized = (
                            warped.cpu().numpy().astype(frame.dtype, copy=False)
                        )
                else:
                    stabilized = frame

                if self.writeHwcUint8:
                    outputTensor = torch.from_numpy(np.ascontiguousarray(stabilized))
                else:
                    outputTensor = (
                        torch.from_numpy(stabilized)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(torch.float32)
                        .mul_(1.0 / 255.0 if isRgb8 else self.readBuffer._uint16Norm)
                    )

                self.writeBuffer.write(outputTensor)
                frameCount += 1
                if progressBar is not None:
                    progressBar(advance)

                if self.readBuffer.isReadFinished() and self.readBuffer.isQueueEmpty():
                    break

            logging.info(f"DUT processed {frameCount} frames")
        finally:
            # Same truncated-decode + drain contract as VideoStabilizeDUT.
            decodeError = truncatedDecodeError(
                self.readBuffer, self.totalFrames, self.writeBuffer
            )
            if decodeError is not None and self.processingError is None:
                self.processingError = decodeError
            closeWriterAndDrainReader(self.writeBuffer, self.readBuffer)
