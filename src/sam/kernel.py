"""SAM 2.1 for ``--sam_session`` on the tas-kernels package's CUDA kernels (opt-in).

A front end asks for it in ``open``: ``"model": "anime-kernel"`` or ``"base-kernel"``,
the same checkpoints as ``anime`` and ``base``. When the kernels cannot run here, the
session says so and uses the PyTorch predictor.

``KernelVideoPredictor`` is the vendored predictor with its network steps replaced.
All bookkeeping (which frames are remembered, clicks, removal, what a pass visits)
stays the vendored code's, and so do the entries it stores, so a step can run on
either side:

  * the image encoder, and with it the predictor's one-frame feature cache;
  * a tracking step, for every object of the frame in one call;
  * a click, and the memory of a confirmed click;
  * the matte and labels a track writes (``matte``), from the low-resolution masks;
  * the resize and normalization of a decoded frame (``KernelFrameSource``).

An object with more than ``_MOST_CLICKED_FRAMES`` clicked frames is tracked by the
vendored step instead: the kernels gather at most 63 memories a call, TAS has no limit.

Everything runs on the session's one thread and on the stream that is current there,
as the PyTorch predictor does, so no work crosses from one stream to another.
"""

import importlib
import logging

import numpy as np
import torch

from src.infra.logAndPrint import logWarning
from src.sam.build import buildPredictor
from src.sam.sam2.sam2_video_predictor import SAM2VideoPredictor
from src.sam.session import _FRAME_CACHE, FrameSource
from src.upscale.kernel import (
    KERNEL_SUFFIX,
    familyUnavailableReason,
    readStateDict,
)

# A call takes 63 memories: these and the six frames before the one being tracked.
_MOST_CLICKED_FRAMES = 57
# Decoded frames are kept as they are, so their size follows the video's: past this
# many bytes fewer are kept, though never less than a decode run and a scene cut's reach.
_FRAME_CACHE_BYTES = 400 << 20
_FEWEST_CACHED_FRAMES = 12


class KernelFrameSource(FrameSource):
    """``FrameSource`` whose pictures are made on the GPU when they are asked for."""

    def __init__(self, path: str, device):
        self._device = device
        self._resizer = None
        super().__init__(path)

    def _decode(self, start: int, end: int) -> None:
        frames = self._readRange(start, end)
        for offset, frame in enumerate(frames):
            self._cache[start + offset] = frame.clone()
            self._cache.move_to_end(start + offset)
        size = max(1, frames[0].numel() * frames[0].element_size())
        limit = max(_FEWEST_CACHED_FRAMES, _FRAME_CACHE_BYTES // size)
        while len(self._cache) > min(_FRAME_CACHE, limit):
            self._cache.popitem(last=False)

    def __getitem__(self, index: int):
        frame = super().__getitem__(index)
        if self._resizer is None:
            sam2 = importlib.import_module("tas_kernels.sam2")
            self._resizer = sam2.Sam2Frames(
                frame.shape[0], frame.shape[1], device=self._device
            )
        return self._resizer(frame)[0]


class KernelVideoPredictor(SAM2VideoPredictor):
    # The Sam2Tracker; set by buildKernelPredictor.
    tracker = None
    _positions = None

    def openFrames(self, path: str) -> KernelFrameSource:
        return KernelFrameSource(path, self.tracker.device)

    def init_state(
        self,
        images,
        video_height,
        video_width,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
    ):
        state = super().init_state(
            images,
            video_height,
            video_width,
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
        )
        # In the state, not here: a failed ``open`` keeps the session's old video.
        state["kernelMasks"] = importlib.import_module("tas_kernels.sam2").Sam2Masks(
            video_height, video_width, device=self.tracker.device
        )
        return state

    def forward_image(self, img_batch: torch.Tensor):
        # The encoder's s0 and s1 are those after the mask decoder's conv_s0, conv_s1,
        # as forward_image returns them.
        vision, high0, high1 = self.tracker.features(img_batch)
        levels = [high0, high1, vision]
        if self._positions is None:
            encoding = self.image_encoder.neck.position_encoding
            self._positions = [encoding(x[:1]).to(x.dtype) for x in levels]
        return {
            "vision_features": vision,
            "vision_pos_enc": [
                p.expand(len(vision), -1, -1, -1) for p in self._positions
            ],
            "backbone_fpn": levels,
        }

    def _features(self, state, frame: int):
        """The tracker's (f16, s0, s1) of a frame, from the predictor's own cache."""
        self._get_image_feature(state, frame, batch_size=1)
        high0, high1, vision = state["cached_features"][frame][1]["backbone_fpn"]
        return vision, high0, high1

    @staticmethod
    def _fits(output_dict) -> bool:
        return len(output_dict["cond_frame_outputs"]) <= _MOST_CLICKED_FRAMES

    def _run_single_frame_inference(
        self,
        inference_state,
        output_dict,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
    ):
        tracking = point_inputs is None
        if (
            mask_inputs is not None
            or batch_size != 1
            or tracking != run_mem_encoder
            or not (is_init_cond_frame or self._fits(output_dict))
        ):
            return super()._run_single_frame_inference(
                inference_state=inference_state,
                output_dict=output_dict,
                frame_idx=frame_idx,
                batch_size=batch_size,
                is_init_cond_frame=is_init_cond_frame,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                reverse=reverse,
                run_mem_encoder=run_mem_encoder,
                prev_sam_mask_logits=prev_sam_mask_logits,
            )
        features = self._features(inference_state, frame_idx)
        count = inference_state["num_frames"]
        if tracking:
            out = self.tracker.track(
                features, [output_dict], frame_idx, count, reverse=reverse
            )[0]
        else:
            out = self.tracker.click(
                features,
                output_dict,
                frame_idx,
                count,
                point_inputs["point_coords"][0],
                point_inputs["point_labels"][0],
                previous=prev_sam_mask_logits,
                first=is_init_cond_frame,
                reverse=reverse,
            )
        return out, out["pred_masks"]

    def _run_memory_encoder(
        self,
        inference_state,
        frame_idx,
        batch_size,
        high_res_masks,
        object_score_logits,
        is_mask_from_pts,
    ):
        if batch_size != 1:
            return super()._run_memory_encoder(
                inference_state=inference_state,
                frame_idx=frame_idx,
                batch_size=batch_size,
                high_res_masks=high_res_masks,
                object_score_logits=object_score_logits,
                is_mask_from_pts=is_mask_from_pts,
            )
        encoder = self.tracker.memoryEncoder
        memory = encoder(
            self._features(inference_state, frame_idx)[0],
            high_res_masks,
            object_score_logits,
            clicked=is_mask_from_pts,
        )
        return memory, [encoder.position]

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """The vendored pass with a frame's objects tracked in one call. Yields the
        masks as the network makes them, [objects, 1, 256, 256]: see ``matte``."""
        self.propagate_in_video_preflight(inference_state)
        outputs = inference_state["output_dict_per_obj"]
        tracked = inference_state["frames_tracked_per_obj"]
        count = inference_state["num_frames"]
        objects = range(self._get_obj_num(inference_state))
        start, most = start_frame_idx, max_frame_num_to_track
        if start is None:
            start = min(t for o in outputs.values() for t in o["cond_frame_outputs"])
        if most is None:
            most = count
        if not reverse:
            order = range(start, min(start + most, count - 1) + 1)
        elif start > 0:
            order = range(start, max(start - most, 0) - 1, -1)
        else:
            order = []  # as the vendored one: no reverse pass from frame 0

        for frame in order:
            current = {}
            batch = []
            for k in objects:
                clicked = outputs[k]["cond_frame_outputs"].get(frame)
                if clicked is not None:
                    current[k] = clicked
                elif self._fits(outputs[k]):
                    batch.append(k)
                else:
                    current[k], _ = self._run_single_frame_inference(
                        inference_state=inference_state,
                        output_dict=outputs[k],
                        frame_idx=frame,
                        batch_size=1,
                        is_init_cond_frame=False,
                        point_inputs=None,
                        mask_inputs=None,
                        reverse=reverse,
                        run_mem_encoder=True,
                    )
                    outputs[k]["non_cond_frame_outputs"][frame] = current[k]
            if batch:
                entries = self.tracker.track(
                    self._features(inference_state, frame),
                    [outputs[k] for k in batch],
                    frame,
                    count,
                    reverse=reverse,
                )
                for k, entry in zip(batch, entries, strict=True):
                    outputs[k]["non_cond_frame_outputs"][frame] = current[k] = entry
            for k in objects:
                tracked[k][frame] = {"reverse": reverse}
            masks = torch.cat([current[k]["pred_masks"].float() for k in objects])
            yield frame, inference_state["obj_ids"], masks

    @staticmethod
    def matte(state, labels: list[int], masks) -> tuple[np.ndarray, np.ndarray]:
        """(matte, labels) of a frame as uint8 [height, width]: what the session writes
        for the masks ``propagate_in_video`` yielded. ``labels``: one per object."""
        matte, picked = state["kernelMasks"].matte(masks, labels)
        return matte.cpu().numpy(), picked.cpu().numpy()


def buildKernelPredictor(checkpoint: str, device, model: str, status=None):
    """The predictor for ``model`` (``anime-kernel``, ``base-kernel``) and whether it
    runs on the kernels. Falls back to the PyTorch one when they cannot run; a
    checkpoint they refuse (ValueError) is raised."""
    tracker = None
    reason = familyUnavailableReason("sam2")
    if reason is None:
        sam2 = importlib.import_module("tas_kernels.sam2")
        try:
            tracker = sam2.Sam2Tracker(
                readStateDict(checkpoint, trusted=True), device=device
            )
        except (RuntimeError, OSError, AttributeError, ImportError) as error:
            reason = str(error)
    if tracker is None:
        message = (
            f"{model} cannot run here: {reason}. "
            f"Using {model.removesuffix(KERNEL_SUFFIX)} instead."
        )
        logWarning(message)
        if status is not None:
            status(message)
        return buildPredictor(checkpoint, device), False

    predictor = buildPredictor(checkpoint, device, predictorClass=KernelVideoPredictor)
    predictor.tracker = tracker
    logging.info(f"SAM 2 on the tas-kernels CUDA kernels: {model}")
    return predictor, True
