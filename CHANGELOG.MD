# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **The `-kernel` methods of RIFE 4.17 to 4.26 are faster and closer to the real frame above 1080p** (not `rife4.26-ultra-kernel`). The network now runs on half-size frames in fp16 (`rife4.26_int8-kernel` now works there too) and the full-size frames are warped with its motion. Model time on an RTX 3090 at 4K 2x, ms per source frame: `rife4.26-kernel` 5.8 → 2.1, `rife4.26-heavy-kernel` 10.1 → 3.2, `rife4.25-kernel` 5.7 → 2.1, `rife4.25-lite-kernel` 4.5 → 1.6, `rife4.25-heavy-kernel` 8.3 → 4.6, `rife4.22-kernel` 8.9 → 3.9, `rife4.22-lite-kernel` 5.8 → 2.2, `rife4.17-kernel` to `rife4.21-kernel` 8.3-8.7 → 3.6-4.0. At 4K the encoder is often the limit. Not on AMD. Needs tas-kernels 0.9.2.
- **tas-kernels 0.9.2, with license 1.1.** It now comes from kernels.nevermindnilas.dev instead of PyPI; the profiles install it as before. The [license](https://kernels.nevermindnilas.dev/LICENSE-1.1.txt) now says who may use the `-kernel` methods: you on the command line, your own private scripts and our two apps, but not other people's apps, scripts shared with others or modified TAS builds (except to test a change meant for TAS).

### Fixed

- **Wrong block scales in `rife4.25-lite`, on every backend.** Large motion is now handled better: on 36 1080p anime drawings with jumps over 100 px, 6.7% closer to the real one (LPIPS 0.1504 -> 0.1403); smaller motion is about the same. The first run rebuilds this model's TensorRT engine or ONNX export. tas-kernels 0.9.1.
- **RIFE `-directml` and `-openvino` above 1080p.** These stopped with a tensor size error: `rife4.6` to `rife4.22-lite` at 1440p (2560x1440, 3440x1440), and `rife4.25-lite` at 3440x1440 and 4K. The network now pads the frame as the driver does.

## [3.3.0] - 2026-12-29

### Added

- **`-kernel` methods on AMD (experimental).** The `windows-rocm` and `linux-rocm` profiles now install `tas-kernels`, which runs the RIFE, DistilDRBA, GMFSS, NeuFlow, Limbo, Compact, SPAN, Real-CUGAN and RealPLKSR `-kernel` methods on the Radeon RX 7000 and RX 9000 series. On another Radeon the stage warns and runs the plain method instead. tas-kernels 0.9.0.
- **`adore-kernel`.** Adore on the hand-written `tas-kernels` CUDA kernels (RTX 30 or newer), with no engine build; on real frames the output matches the fp32 ONNX to within 1/255. Where the kernels cannot run it warns and runs `adore-directml`.
- **`--interpolate neuflow-kernel` and `neuflow_int8-kernel`.** GMFSS with NeuFlow v2 in place of its optical flow network, GMFlow, and a fusion network fine-tuned for it on anime with a GAN: faster, with fewer ghosts and broken lines. Closer to the real frame than `gmfss-kernel` on 386 of 487 test frames (LPIPS); where the motion estimate fails, small fast objects can fade out. Model time on an RTX 3090, fp16, 2x: 1080p 41 → 29 ms per source frame against `gmfss-kernel`, 720p 18 → 13 ms; with int8, 1080p 35 → 22 ms against `gmfss_int8-kernel`. NVIDIA RTX 30 series or newer. tas-kernels 0.9.0.
- **Almost every model now has a `-kernel` method.** The hand-written `tas-kernels` CUDA kernels (RTX 30 or newer, no engine build, same weights) now also run:
  - Upscale: `rtmosr`, `saryn`, `gauss`, `smosr`, `figsr`, `smovsr`, `animesr`, `artcnn_*`
  - Restore: `scunet`, `nafnet`, `dpir`, `gater3`, `deepdeband-f`, `temporalfix`, `fastlinedarken`, `autocas`, `linethinner-*`
  - Depth: `small_v2`, `small_v3`, `base_v3`, `large_v3`, `video_small_v2`, `video_small_v3`, `video_base_v3`, `moge3`
  - Segment: `anime`, `birefnet`, and the click-to-select models of `--sam_session` (`anime-kernel`, `base-kernel`). Object detection: `yolov9_*`. Stabilize: `dut`
  - Dedup: `block`, `dedupnet`, `flownets`. Scene cuts and autoclip: `maxxvit`, `transnetv2`, `omnishotcut`

  Where the kernels cannot run (AMD included), the stage warns and runs the method it stands in for. Needs tas-kernels 0.9.0.
- **`--interpolate neuflow-ultra-kernel` and `neuflow-ultra_int8-kernel`.** `neuflow-kernel`'s quality mode: the optical flow is averaged over four flips of each pair and RIFE's frame comes from RIFE 4.26 ultra. On 327 1080p anime triplets, 3.5% closer to the real frame (LPIPS) at about 1.7x the time. Needs tas-kernels 0.9.0.
- **Limbo depth on DirectML.** `--depth_method limbo-directml`, `limbo_v2-directml` and `limbo_v3-directml` run the anime depth models on AMD, Intel and NVIDIA GPUs on Windows. Without a usable NVIDIA GPU, `limbo`, `limbo_v2` and `limbo_v3` now switch to them.
- **Frames straight from After Effects.** `--input ae-bridge:<pipe>:<session>` reads the frames and audio of a comp from the TAS panel's After Effects plug-in while it renders, with no rendered file in between. Upscale, interpolate, restore, resize and the other frame-loop stages take it; stages that read the input themselves (depth, dedup, motion blur, background removal, object detection, stabilize, autoclip, the TransNetV2 and OmniShotCut detectors) and in/out points refuse it.

### Changed

- **Software encoding uses less CPU for the same output.** Per 720p frame: x265 17-22% less, x264 up to 7% less, ProRes about 70% less. nelux 0.27.0.
- **Faster `-kernel` methods.** Model speed on an RTX 3090 at 720p, fp16: `cyte-kernel` +15%, `shufflecugan-kernel` +9%, the SPAN models +7 to +11%, the Compact models +6%, `real-plksr-kernel` +6%, RIFE and DistilDRBA +1 to +6%, GMFSS +3%. Most models gain more on smaller GPUs; RIFE and DistilDRBA at 1080p on a 3090 are unchanged. tas-kernels 0.8.0.

### Fixed

- **Colors shifted when an RGB file was resized while reading.** RGB sources and RGB pre-renders with a leading `--resize` came out up to 22 of 255 levels off; they now keep their colors. nelux 0.27.1.
- **Silent MP4/MOV from WMV sources.** WMA audio (and stereo PCM from WAV/AVI sources) was left out of MP4 and MOV outputs without any notice; it is now kept (WMA is re-encoded to AAC). nelux 0.26.0.
- **Audio or subtitle tracks left out without notice.** When a source track cannot be written to the output format, TAS now prints a warning naming it (console and log; the run still completes).
- **Limbo and GMFSS `-kernel` fixes.** Limbo could give wrong depth in some 32-frame windows, and GMFSS was wrong on frames up to 64 px wide. tas-kernels 0.8.0.

## [3.2.0] - 2026-12-20

### Highlight: `-kernel` interpolation

RIFE and DistilDRBA on the hand-written CUDA kernels of `tas-kernels` 0.2.0, against the same model's `-tensorrt` engines. Full TAS runs (`--benchmark`: decode + interpolate, no encode), 1920×1080 anime clip, fp16, RTX 3090, output frames per second:

| Method | 2x `-kernel` | 2x `-tensorrt` | 4x `-kernel` | 4x `-tensorrt` | Speed-up 2x / 4x |
|:--|--:|--:|--:|--:|:-:|
| `rife4.6-kernel` | **663** | 378 | **525** | 266 | **1.8× / 2.0×** |
| `rife4.22-kernel` | **493** | 215 | **390** | 164 | **2.3× / 2.4×** |
| `rife4.25-kernel` | **829** | 312 | **722** | 237 | **2.7× / 3.0×** |
| `rife4.26-kernel` | **826** | 310 | **717** | 236 | **2.7× / 3.0×** |
| `rife4.26-heavy-kernel` | **643** | 208 | **528** | 163 | **3.1× / 3.2×** |
| `rife4.26-ultra-kernel` | **200** | 49 | **146** | 36 | **4.1× / 4.0×** |
| `rife_elexor-kernel` | **566** | 246 | **460** | 178 | **2.3× / 2.6×** |
| `distildrba-kernel` | **717** | 161 | **672** | 110 | **4.4× / 6.1×** |
| `distildrba-lite-kernel` | **1,595** | 780 | **1,912** | 634 | **2.0× / 3.0×** |

Every RIFE method and both DistilDRBA models have a `-kernel` variant, and all of them beat `-tensorrt` at every size and factor tested (1.6× to 6.0× at 720p). Warps, flow and the final blend run in fp32, so slow pans do not flicker the way the fp16 CUDA and TensorRT paths can. Repeated runs, and runs with every GPU call forced synchronous, produce bit-identical frames.

### Added
- `--dedup_method dedupnet` / `--smooth_dedup_method dedupnet`: a trained duplicate detector for anime with one fixed decision (no sensitivity). On 25 held-out shows it kept 99.2–99.8% of real changes and caught 98.8–99.99% of duplicates across encodes from high-bitrate to 360p; `block` at its default kept 92–94% of real changes. About 1 ms per 1080p frame on an RTX 3090.
- `--dedup_frames` (JSON `"dedup_frames": true`, implies `--dedup`): the `--dedup` run writes the frames it keeps as a `.json` list (`start_frame`, `fps`, `frames`, `kept`) instead of encoding a video, so a host can drop them itself. Nothing is encoded, so it takes about as long as decoding the clip. A run that reads no frames fails, and an `--output` that is not `.json` is refused.
- `--restore temporalfix` (`-rocm`, `-tensorrt`): pifroggi's TemporalFix AI model removes the frame-to-frame flicker single-image upscalers leave (wiggling lines, fizzling texture) from 3 frames on each side of every frame; `strength=0-3` (default 2, `--restore_strength`). Each frame is encoded once: RTX 3090 1080p fp16 26 fps eager (upstream's loop 23), 50 fps TensorRT; 4K 6.5 / 14 fps.
- `--custom_encoder "<string>"` (JSON `"custom_encoder"`): your own encoder settings in ffmpeg's vocabulary, e.g. `"libx265 10bit crf=16 slow"` or `"-c:v libx264 -crf 16 -vf hqdn3d"`, starting from an `--encode_method` preset or any encoder in the build. Unknown options, pixel formats, filters and codec/container mismatches stop at startup with the closest names, and a filter or codec that depends on the frame size is checked at the run's real size before any model loads (the standalone modes report it when the output opens); needs Nelux 0.25.0.
- `--scenechange transnetv2` / `omnishotcut` (and the `-rocm` names): the `--autoclip` detectors as scene-cut detectors for interpolation. They scan the input once before the first frame, then the run looks the cuts up; `omnishotcut` holds only at hard cuts, not inside dissolves.
- `--scenechange` works with `--moblur`: the frames next to a hard cut are no longer blended with RIFE's morph into the other shot (a ghost of the old shot on the new one); each keeps the blur from its own side only.
- Opt-in batched upscaling (`--upscale <method> batch=N` / `--upscale_batch N`) for every CUDA and `-tensorrt` upscaler, custom models included; other backends warn and run per frame. Batch N may differ from batch 1 (CUDA: rounding, usually at most one fp16 step, up to ~2 8-bit levels on high-frequency patterns; TensorRT: other kernels, up to ~20 8-bit levels at edges on span but no farther from fp32 than batch 1), and is deterministic run to run; batch 1 is unchanged.
- `--upscale_batch` / `batch=N` now batches the `-kernel` upscalers too (tas-kernels 0.4.0), custom models included and under any `--compile_mode`, with output identical to batch 1: 720p `cyte-kernel` batch 4 410 → 443 fps, `span-kernel` and `shufflecugan-kernel` unchanged (within 1.5%).
- `-kernel` upscale and restore methods (NVIDIA RTX 30 series or newer, Windows and Linux): `shufflecugan-kernel`, `cyte-kernel`, `span-kernel`, `open-proteus-kernel`, `aniscale2-kernel`, `fallin_soft-kernel`, `fallin_strong-kernel` and `real-plksr-kernel`, `anime1080fixer-kernel`, `deh264_real-kernel`, `deh264_span-kernel`, `hurrdeblur-kernel`, `dehalo-kernel`. They run the CUDA method's weights on the hand-written CUDA kernels of the new `tas-kernels` dependency (in the `windows-cuda` and `linux-cuda` profiles), with no engine build. `--custom_model` works with a `-kernel` upscale method for Compact, SPAN, Real-CUGAN 2x and RealPLKSR files. On an unsupported GPU the stage warns and runs the CUDA method.
- `-kernel` interpolate methods for every CUDA RIFE method (`rife4.6-kernel` ... `rife4.26-ultra-kernel`, `rife_elexor-kernel`) and `distildrba-kernel`, `distildrba-lite-kernel` (tas-kernels 0.2.0): 1.75x to 4.1x the `-tensorrt` speed for RIFE and 4.4x for DistilDRBA in full 1080p 2x runs on an RTX 3090 (table above), with fp32 warps that do not flicker on slow pans. `--ensemble`, `--dynamic_scale` and `--static_step` fall back to the CUDA method.
- `--interpolate rife4.26_int8-kernel`: `rife4.26-kernel` with the residual layers of its three fine blocks in int8 on the tensor cores. Model time at 2x on an RTX 3090, fp16: 1080p 1.68 → 1.53 ms per source frame (−9%), 720p −6%, 540p −11%. Against the true middle frame the average PSNR is unchanged on footage it was not calibrated on (worst anime frame −0.17 dB); motion beyond about 240 px was not calibrated. Only pairs that get one inserted frame run in int8, so 3x and up gain nothing, and frames above 1920×1080 (fp32) run like `rife4.26-kernel`. It needs `tas-kernels` 0.6.3 or newer (0.7.0 is pinned); with an older one it warns and runs `rife4.26-kernel`, and on an NVIDIA card older than the RTX 30 series `rife4.26`.
- `--interpolate gmfss-kernel` and `gmfss_int8-kernel`: GMFSS Fortuna (union) is back, now only on the CUDA kernels (tas-kernels 0.6.0; NVIDIA RTX 30 series or newer, Windows and Linux). 2x on an RTX 3090 (model time, fp16): 1080p 173 → 38 ms per source frame against the PyTorch `gmfss` TAS removed in 3.0.0 (4.5x, 26 source fps), 720p 72 → 17 ms, with 0.9 GB of VRAM at 1080p instead of 2.9 GB and output closer to the fp32 model. `gmfss_int8-kernel` runs the frame-fusion network in int8: 1080p 31.5 ms (32 source fps), 4x 70 → 51 ms, about 52 dB from `gmfss-kernel` on 86 test clips. Above 1920×1080 both compute the optical flow at half resolution. Arbitrary and fractional factors, `--scenechange` and `--smooth_dedup` work. There is no CUDA fallback: on other machines they stop with the reason.
- `-kernel` depth methods for Limbo: `limbo-kernel`, `limbo_v2-kernel`, `limbo_v3-kernel` and the streaming `video_limbo-kernel`, `video_limbo_v2-kernel`, `video_limbo_v3-kernel` (tas-kernels 0.3.0). The whole Depth Anything 3 small forward runs as hand-written CUDA kernels. Full 720p TAS runs on an RTX 3090 (3150 frames, x264 encode included) reach 515 fps for `limbo_v3-kernel` against 134 for `limbo_v3` (844 with `--depth_batch 4 --encode_method nvenc_h264`, where x264 caps near 540), and 241 fps for `video_limbo_v3-kernel` against 116. The depth is also closer to the fp32 model: the written maps are about 68 dB PSNR from it, against 48 dB for the CUDA path's bf16 autocast. Without a supported GPU the method warns and runs the CUDA method.
- `--detect_ahead` (opt-in, NVIDIA CUDA): the `--smooth_dedup` / `--scenechange` detectors judge the next frame on their own thread while the interpolation model runs, instead of idling the GPU between them. 720p on an RTX 3090: `rife4.26` +2-3% FPS, `rife4.26-kernel` +9%, output unchanged, for +10-60 MB VRAM and 2-6% more CPU time.
- `--moblur_method rife4.6-kernel` and `rife4.25-kernel`: motion blur's samples on the same RIFE kernels, interpolating only the timesteps inside the shutter window. Same fallbacks as the interpolate stage; without CUDA they are downgraded like `-tensorrt`.
- `--trt_opt_level 0-5` (default 3, TensorRT's default): the TensorRT builder optimization level, which TAS could not change before. vs-mlrt builds at 5, and on an RTX 4090 level 3 was much slower for compact at batch 1. Each level builds its own engines; level 3 keeps the existing ones.
- `--upscale smovsr` (`-tensorrt`, `-directml`, `-openvino`, `-rocm`, `-mps`): umzi's 2x_umzi_anime_smovsr, a 2x anime video upscaler for compression removal that reads frames before and after each one. It streams in 12-frame windows, 8 written per window, with the forward state carried across windows. Compared with running the model over each whole shot: mean difference 0.13/255, no visible seam between windows. Scene cuts from `--scenechange` restart it.

### Changed
- The `-kernel` RIFE and DistilDRBA methods are faster, with byte-identical output (tas-kernels 0.6.1; 0.7.0 is the pinned version). Full TAS runs at 2x (`--benchmark`, fp16, RTX 3090), 1080p: `rife4.25-kernel` 870 → 1,040 fps, `rife4.6-kernel` 680 → 717, `rife4.22-kernel` 502 → 537, `distildrba-lite-kernel` 1,842 → 2,001; 720p: 1,627 → 1,933, 1,298 → 1,398, 979 → 1,050, 3,301 → 3,636. `rife4.25`/`rife4.26` also need 23 MiB less VRAM at 1080p. Next to other GPU work, such as an upscaler in the same run, interpolation now takes a larger share of the GPU.
- `--low_cpu` now also covers the `-kernel` upscale, restore, interpolate and Limbo depth stages, and there it sleeps through the whole wait: each wait is a blocking CUDA event, where the hybrid wait `--low_cpu` uses for the other CUDA stages spins the last ~4 ms of each wait and all of any wait under ~5 ms (which is every wait of 720p interpolation). Without `--low_cpu` nothing changes: these stages busy-wait as before, at the same FPS. 720p on an RTX 3090, `--benchmark`, process CPU per input frame without → with `--low_cpu` (the hybrid wait on the same stage in brackets): `open-proteus-kernel` 13.7 → 3.3 ms (7.2), `span-kernel` 10.6 → 2.6 ms (6.6), `shufflecugan-kernel` 8.1 → 2.4 ms (6.4), `--restore real-plksr-kernel` 136 → 4.8 ms (17.3), `--restore dehalo-kernel` 13.6 → 3.1 ms (7.3), `limbo_v3-kernel` 3.9 → 2.8 ms (3.9), `rife4.25-kernel` 2x 3.4 → 2.3 ms (3.4), `rife4.6-kernel` 2x 3.6 → 2.3 ms (3.6), `distildrba-kernel` 2x 3.6 → 2.4 ms (3.6). The trade, when the GPU is the limit, is FPS: up to 3% lower than without `--low_cpu` for upscale and restore, ~3% for Limbo depth and 2.5-4.6% for 720p 2x interpolation at 1,300-1,650 output fps, where the hybrid wait stayed within ~1.5% (the thread wakes a little later after each frame, which weighs more the shorter each frame is). Output is bit-identical.
- The main loop's own cost per decoded frame (frame engine, progress bar, queues to the decode and encode threads; model time not included) is 2.7-3.5x lower on common chains (about 1.6x with `resample=`, 2x with `--mask` or long `--smooth_dedup` holds): upscale 2.73 → 0.86 µs, interpolate 2x 5.18 → 1.72 µs. Full runs gain 0-4% FPS (360p `rife4.6-kernel` 3472 → 3598 fps), with bit-identical output and unchanged RAM and VRAM.
- `--scenechange` takes its detector inline: `--scenechange mse-cuda` (JSON: `"scenechange": "mse-cuda"`). `--scenechange_method` and its JSON key were removed and stop with the value to use.
- RIFE CUDA interpolation (and motion blur's RIFE) replaces the glue between its convolutions with runtime-compiled kernels (NVRTC from the PyTorch install; no CUDA toolkit needed) that reproduce PyTorch's arithmetic exactly: one-pass block-input packing, fused flow upsample-and-accumulate, a fused last pass, and warped block inputs built in one kernel. rife4.26 2x on an RTX 3090 goes from 277 to 413 fps at 1080p (+49%; 4x +53%, fp32 +22%, 720p with NVENC 534 to 766), with 7-12% fewer CPU-seconds and 200 MiB less peak VRAM, byte-identical output. Without NVRTC the old PyTorch ops run.
- CPU decoding reads the next frames on nelux's own thread while the previous frame is uploaded to the GPU: decode-bound runs are faster (720p passthrough 2323 → 2639 fps, 1080p `--dedup` 2.61 → 2.44 s) with 4–5% fewer CPU-seconds and identical output; GPU-bound runs are unchanged.
- `--obj_detect` with `yolov9_*-tensorrt` runs each frame's inference while the previous frame is drawn: 600 frames take 3.30 s instead of 4.14 s at 720p and 3.56 s instead of 4.91 s at 1080p, with identical output, for 3-10% more CPU time (TensorRT spin-waits a core during each inference) and 20 MiB more VRAM.
- The default `--autoclip` (pyscenedetect, the After Effects Auto Cut) no longer loads PyTorch, which it never used: a 4 s clip takes 0.26 s instead of 0.94 s and peaks at 181 MiB of RAM instead of 746 MiB, with the same cut list. Its log no longer shows the video metadata block.
- `--autoclip_method transnetv2`, `omnishotcut` and `maxxvit-*` no longer decode the whole video once just to count its frames before starting: a 77 s clip goes from 2.07 to 1.63 s at 720p and 3.90 to 2.51 s at 1080p with `transnetv2` (`omnishotcut` 720p 2.99 → 2.45 s), with identical cut lists.
- `--depth` with `small_v2-tensorrt` and `limbo*-tensorrt` no longer waits for the GPU between frames, and the depth post-process no longer blocks on a tiny host-to-device copy each frame: 720p on an RTX 3090, 600 frames, `small_v2-tensorrt` 2.65 → 2.49 s wall (GPU 89 → 100% busy), `limbo_v2-tensorrt` 2.36 → 2.07 s, `small_v3` 6.42 → 6.16 s; output byte-identical.
- `--dedup` is no longer a stage of the chain: it runs on its own, like `--depth` (decode, drop duplicates, encode; one `--resize` allowed). `--dedup` next to `--upscale`, `--interpolate` or `--restore` now stops with a message, and so does a `"dedup ..."` entry in a JSON `"chain"`; use `--smooth_dedup` to interpolate across duplicates, or run `--dedup` as a first pass. It takes no inline values any more: `--dedup mse 40` is `--dedup --dedup_method mse --dedup_sens 40`.
- `--dedup_method vmaf` / `vmaf-cuda` (and `--smooth_dedup_method`) score with frame_analytics' libvmaf-exact VMAF instead of `vmaf-torch`, which is no longer installed: 1000 frames of 1080p `--dedup` with `vmaf-cuda` take 2.72 s instead of 3.97 s (CPU `vmaf` 3.1 ms a frame instead of 8-10 ms), with the same drops.
- `--moblur` blends its samples in one fused CUDA kernel instead of eight full-frame passes: 1080p `--moblur_method rife4.25-kernel` 126 → 139 fps, `rife4.25` 39.9 → 41.4 fps, 60 MiB less VRAM, identical output.
- PyTorch CUDA upscale and restore with Compact and SPAN models (`aniscale2`, `open-proteus`, `cyte`, `span`, `anime1080fixer`, `hurrdeblur`, `dehalo`, `deh264_span`) run each conv's bias add and activation (and SPAN's attention tail) as one runtime-compiled kernel: 720p `span` 34.2 → 47.0 fps with 600 MB less VRAM, `cyte` 195 → 258 fps (RTX 3090, NVENC), bit-identical output.
- The same fusion for the RealCUGAN-fast CUDA upscalers (`shufflecugan`, the default, `fallin_soft`, `fallin_strong`): 720p `shufflecugan` 53.6 → 61.5 fps (+15%), bit-identical output.
- Compact models also finish in one kernel (the last conv's bias, the pixel shuffle and the added input): 720p `cyte` 196 → 303 fps and `--restore anime1080fixer` 223 → 318 fps against the release before these changes, bit-identical output.
- `--half True/False` is replaced by `--precision fp16|fp32` (default `fp16`). `--half` and the JSON `"half"` key now stop with the `--precision` value to use (`--half False` → `--precision fp32`).

### Fixed
- A disk that filled up during the encode ended as a successful run with an unplayable file; the run now fails and says the disk is full.
- `x265`, `slow_x265` and `x265_10bit` could write a file with no video in it for a clip of 1 or 2 frames and report success; such clips are now encoded without B-frames, which avoids it.
- A cut-off `.mkv` or `.webm` input (an incomplete download or copy) ended as a successful run with a short video; the run now fails and says the input is cut off, like it does for the other formats. The part that could be read is still written.
- `--encode_method prores_segment` with an `.mp4`, `.avi` or similar input and no explicit file name always failed, because the output was named after the input; it is now a `.mov`, like `prores`.
- A `-kernel` method on a machine without a usable NVIDIA GPU downloaded the model and then stopped with a raw CUDA error; it now runs the method's build for that machine where there is one, as the plain method does, and says so.
- A CUDA RIFE model with `resample=3` or more on a machine without CUDA was refused, because the NCNN build that replaces it takes 2 passes; it now runs with 2 and a warning.
- `--output name.json` or `name.txt` on a run that writes a video wrote an MP4 under that name; it is now refused.
- Windows: an output path with non-ASCII characters in a folder or the file name (full-width or Japanese ones, on a Japanese system for example) could fail with "No mapping for the Unicode character exists in the target multi-byte code page" (issue #457). Fixed in `nelux` 0.25.1, now pinned in every profile. Single-image output, which OpenCV wrote with the same limit, now works at such paths too, and a transparent PNG read from one keeps its alpha.
- A run whose encoder raised an error (it could not open its output, or refused a frame) went on decoding and running every model over the rest of the input before it reported the error: 10 minutes for a 155 s clip in issue #457, and a retry took as long again. The decode now ends at the next frame, and the run fails with the encoder's error at once.
- A run whose encoder failed (or could not open) hung for good instead of reporting the error when the next frame took more than 5 s to arrive (a slow model): the writer stopped draining and the frame loop blocked on the full queue. Frames written after that are now dropped.
- `--restore fastlinedarken` on an NVIDIA GPU crashed on the first frame when an earlier stage handed on CPU frames (`--upscale span-directml`, any `-openvino` or `-ncnn` stage): the frame is now moved to the GPU first.
- A folder or `%0Nd` pattern of frames numbered from 5 or later (`shot_1001.png`, ...) failed to open with "No such file or directory"; it is now read through a temporary 0-based link folder.
- A folder of digit-only frame names (`0001.png`, Blender's default) silently dropped every frame from `1000.png` on; unpadded digit-only names (`1.png`) were not detected as a sequence, and unpadded names like `u_7.png` ... `u_12.png` got the wrong padding and failed to open.
- `--output clip.gif` kept the x264 default and failed at the first frame; a `.gif` output is now encoded with `gif`. A `.gif` input with `--output clip.mp4` no longer forces the gif encoder into the mp4.
- YouTube links typed without `https://` (`www.youtube.com/...`) and `m.youtube.com` / `music.youtube.com` links were refused as "not a YouTube URL".
- A URL input with a bare `--output clip.mp4` crashed with `FileNotFoundError` before downloading.
- A URL input with an `--output` folder that did not exist yet wrote the download as an extension-less file named like the folder; an `--output` without a video extension now names a folder, as it does for local inputs.
- A frame folder with one unrelated image that sorts before the frames (`cover.png`) was not detected as an image sequence ("No videos found to process").
- A `;`-separated `--input` whose last entry was `.png` or `.gif` ran the whole list in single-image or GIF mode, so a video in it was written as one PNG frame or a GIF; image and GIF mode now need every entry to be one.
- Relative paths in a `.txt` batch list are looked up next to the list first (a `dir /b > list.txt` list only worked when TAS was started from the video folder).
- `--upscale animesr* ... --custom_model` is refused: the model was silently ignored, and at 3x/4x the output was 2x while the rest of the chain was sized for the custom scale.
- Without usable CUDA (outside macOS), `--upscale my.pth` said to drop a backend suffix and use `shufflecugan`, which failed the same way. It now says PyTorch models need CUDA, ROCm or Apple MPS, and to export the model to ONNX for `-directml` (or `-openvino` on Windows).
- `--json`: a `null` value crashed startup (`segment_batch`, `depth_batch`), or turned motion blur on (`moblur_factor`); it now keeps the default. `"restore_method": "anime1080fixer"` as a string no longer adds a restore stage.
- Without CUDA, `--interpolate rife4.26 dynamic_scale` fell back to DirectML/NCNN with `dynamic_scale` still set and shown in the Order line; it is now dropped with the usual warning.
- `--upscale animesr-directml` / `animesr-openvino` in fp32 (`--precision fp32`, formerly `--half False`) loaded the FP16 model once it was cached and failed on the first frame.
- `--preview`: closing a video's preview server left every open `/stream` connection and its thread running until the process exited.
- A failed FFmpeg install (stalled download, or files in use) left its `ffmpeg-download-*` archive in `ffmpeg_shared/` for good.
- `--stabilize` (classic) turned camera roll into translation shake, about 19 px per degree at 1080p: a ±2° roll moved a 640x360 picture by 22 px, now 1 px.
- `--dynamic_scale` treated a strongly anti-correlated frame pair (an inverted flash frame) as a similar one and picked a finer flow scale.
- `--moblur`: some factor and shutter angle pairs (240° at `--moblur_factor` 9, 15, 18, 21, ...; 330° at 24) dropped one shutter sample on one side, leaving the blur off-centre.
- `--depth_method small_v2-directml` / `-openvino` (also the CUDA-less fallback for the default `small_v2`) fed the model un-normalized frames: 26.7 dB against the PyTorch `small_v2`, now 74.9 dB.
- `--restore fastlinedarken` died on the first frame on a machine without CUDA, and turned a solid black frame into NaN on every backend.
- On a ROCm build of PyTorch with an unusable GPU, `--dedup` rewrote its CPU method (`vmaf`, `ssim`, `mse`) to the `-rocm` one and died with "No CUDA GPUs are available".
- An abbreviated long option counts as the option argparse resolved: `--jso cfg.json` was refused as "--json with other command line arguments", and `--depth_meth small_v2` did not enable `--depth`.
- `--autoclip_method` alone now enables `--autoclip`, as documented; it stopped with "No processing methods specified".
- A failed FFmpeg upgrade that had already replaced the old install (a bad unpack, or a new binary that does not run) no longer continues as if the old FFmpeg were still there.
- `--autoclip` on a single image named its cut list `<name>-Autoclip.png`; it is a `.txt`.
- An explicit `--output` whose container cannot hold the `--encode_method` (`render.mp4` with `prores`, `.mov` with `av1`/`vp9`, `.avi`/`.m4v` with `x265`, `.mp4` with `gif`, `.png` with a video encoder) processed every frame and then failed in the muxer; it now stops before any model loads and names the containers that work.
- `--dedup_method flownets` / `--smooth_dedup_method flownets` at the default sensitivity called real motion a duplicate (threshold 0.35 on a flow score where holds are about 0.006 and a blink in a close-up about 0.15) and dropped 83 of 105 frames of an eye close-up; the default now maps to 0.015. The blink is kept; small-area motion such as a moving pupil can still be dropped (the score is a whole-frame mean), so use `block` where that matters.
- `--restore nafnet` (`nafnet-rocm`, `nafnet-mps`) at the default fp16 precision wrote noise (PSNR 7 dB vs the input): NAFNet overflows fp16, so it now always runs in fp32 (44 dB, about 1.8x slower than the broken fp16 path, same as `--precision fp32`).
- `--compile_mode max` / `max-graphs` with a PyTorch CUDA upscaler (`shufflecugan`, `span`, `cyte`, `fallin_*`, `open-proteus`, `aniscale2`, `saryn`, `figsr`, `smosr`, `gauss`) exited with no output after autotuning; `max` now compiles without inductor CUDA graphs, as documented.
- `--upscale rtmosr` (and `-mps`, `-rocm`) ran a different, broken checkpoint from `rtmosr-tensorrt`/`-directml`: a fine checkerboard and lifted, washed-out blacks. It now runs the same v2 weights as the ONNX backends (a one-time 1 MB download). These are read with the `onnx` package, which every install profile already pins; an install missing it now stops at model load instead of running the wrong model.

### Removed
- `--upscale_method adore`, `adore-rocm` and `adore-mps`: the `adore.pth` weight is retired. Adore stays available as `adore-tensorrt`, `adore-directml` and `adore-openvino`.

## [3.1.0] - 2026-11-15

### Added
- `--dedup_method block` / `--smooth_dedup_method block`: full-resolution duplicate detection that compares 32 px block means of the luma against the last kept frame. On bit-exact labels from a lossless anime master and six re-encodes it drops 2.0–2.2% of real changes and misses at most 1.3% of duplicates, against 18–19% of real changes dropped by `ssim`.
- `resample=N` on `--interpolate` (and `--interpolate_resample N`): SVFI-style resampling that re-times every frame to the flow midpoint of its neighbours, N passes, removing the judder of anime on twos (2 passes; 3 reduce threes) without duplicate detection; frame count, fps and audio are kept, and `--interpolate rife4.26 1x resample=2` resamples at the source rate. First interpolation only; not with `--smooth_dedup`, and not with `distildrba`, whose passes keep held drawings held (52% of animated frames vs 6% with `rife4.26`).
- `--autoclip_method omnishotcut` (plus `omnishotcut-rocm`; CPU when there is no GPU): OmniShotCut shot detection, which also recognizes dissolves and fades and cuts at their middle. On a 10-minute anime episode it found 6 hard cuts that `transnetv2` missed and missed 4 that it found, with 123 of its 155 cuts within 2 frames of `transnetv2`'s; both are limited by decoding (1650 vs 1880 fps on 1080p). `--autoclip_sens` has no effect on it.
- `--autoclip_method transnetv2` warns when the input is not provably constant frame rate, since its cut times then drift (as `omnishotcut`'s do).
- `--depth_method moge3` (plus `-mps`, `-rocm`, `-tensorrt`, `-directml`, `-openvino`): MoGe-3 ViT-L depth with its sparse 3D refiner, using vendored FlexGEMM on CUDA and TensorRT where Triton can compile (on an RTX 3090 at 720p about 10.2 and 11.6 fps at `--depth_quality low`, 4.4 at `high`, with 1.1 to 1.8 GB peak VRAM; 15 s of first-run setup) and a plain torch refiner elsewhere, including macOS. Refiner output matches upstream to about 1e-4 in log depth.
- `--mask` accepts a folder of per-frame masks named by source frame (`000123.png`), for protecting an object that moves.
- `--low_cpu`: on NVIDIA CUDA the processing thread sleeps through most of each GPU wait instead of busy-waiting a whole core. A 1080p `span` upscale drops from 110% to 19% of a core (720p `shufflecugan`: 113% to 35%) at 0.5-1% lower FPS; 1080p `rife4.26` uses ~19% less CPU at 0.7% lower FPS (little change at 720p); with x264 on 4 cores it is ~1% faster.
- `--segment_mask <folder or roto.json>`: rotoscoping. Cuts objects out with alpha from one matte per source frame (white is the object) instead of running a segmentation model. A roto document adds keyframed Bezier and painted shapes plus Refine Edge (feather, contrast, shift edge, reduce chatter, specks, holes, edge colour decontamination).
- `--sam_session` tracks forward or backward from a frame onto a copy of an earlier track, stops at scene cuts on request, and previews a roto document's final matte (`composite`).
- `--sam_session`: a SAM 2.1 click-to-track session a front end drives over stdin and stdout. It writes `--segment_mask` folders with soft edges. Weights are the Meta Base+ release or an anime finetune, both Apache-2.0, downloaded from the TAS model host on first use.
- Linux x86_64 portable release: `TAS-<version>-Linux-x86_64.tar.gz`, built and smoke-tested in CI; install a profile with `./run.sh --download_requirements linux-cuda` (or `linux-lite`, `linux-rocm`).
- `--depth_method limbo_v3` (plus `-mps`, `-rocm`, `-tensorrt`, `-openvino`, and streaming `video_limbo_v3`, `video_limbo_v3-rocm`, `video_limbo_v3-tensorrt`): Limbo-V3, a finetune of V2 with the same setup and backends, with 12–22% less flicker than V2 in streaming depth.
- `-rocm` methods now run on Windows through the new `windows-rocm` profile (experimental): AMD's torch 2.15 and torchvision builds plus the GPU kernels for the AMD target the installer detects, overridable with `ROCM_BOOTSTRAP_FORCE_GFX_ARCH` (e.g. `gfx1100`). On ROCm the encoder gets 8-bit host copies of the frames and `--decode_method nvdec` falls back to CPU decoding, since nelux's GPU paths are NVIDIA-only.

### Changed
- `--dedup` and `--smooth_dedup` default to the `block` detector (was `ssim`); `--smooth_dedup_max_diff` applies only to the other detectors. `--dedup_method ssim` restores the old behaviour.
- `--smooth_dedup`: a run longer than `--smooth_dedup_max_span` (default now 4, was 6) holds the previous drawing and interpolates only its last frames, instead of filling the whole gap with copies and jumping to the next drawing with no in-between. Shorter runs are unchanged.
- `--smooth_dedup` re-checks every frame its detector calls a duplicate at full resolution and keeps it when any pixel changed by more than `--smooth_dedup_max_diff` (new, default 40 of 255; `max_diff=` inline; 255 turns it off). On a 77 s anime clip the default SSIM detector dropped 66% of frames, including mouth flaps, HUD pop-ins and slow pans; with the check, 52%.
- Portable builds and CI use Python 3.14.10 (was 3.14.6).
- RIFE CUDA interpolation (and motion blur's RIFE) runs each conv's bias add, residual add and LeakyReLU as one kernel and finishes only flow and mask on the last pass: rife4.26 1080p 2x goes from 243 to 277 fps (+14%) on an RTX 3090 (720p with NVENC: 483 to 538; 4K: +9%), byte-identical output. Reserved VRAM drops ~115 MiB at 1080p but rises ~300 MiB at 4K.
- RIFE CUDA and TensorRT interpolation no longer wait for the GPU between the steps of a frame pair, only before handing each frame on, and TensorRT writes each frame straight into its padded input: rife4.26-tensorrt 1080p 2x goes from 300 to 311 fps (+3.6%) at unchanged VRAM, bit-identical output.
- Lower VRAM for the main upscale/interpolate/restore/dedup pipeline at the same FPS, with output bit-identical wherever the baseline is deterministic (ArtCNN TensorRT already varies run to run): the flownets warmup no longer keeps autograd activations, build leftovers are freed after each model, a run with a PyTorch CUDA model uses expandable allocator segments (unless `PYTORCH_CUDA_ALLOC_CONF`/`PYTORCH_ALLOC_CONF` is set; TensorRT-only runs keep fixed ones, which are lighter there at 1080p), and the TensorRT upscalers other than ArtCNN size activation memory for the input instead of 1080p. RTX 3090, nvidia-smi peak: `shufflecugan` 1080p 4.6 → 2.8 GB, `span-tensorrt` 720p 2.5 → 1.5 GB, `shufflecugan-tensorrt` 720p 2.0 → 1.3 GB, `adore-tensorrt` 540p 1.9 → 1.0 GB, `shufflecugan` + `rife4.26` 720p 4.1 → 3.4 GB. Expandable segments cost about 30 MB more host RAM.
- Short runs finish sooner: the process exits without the interpreter's teardown once the output is closed (~0.1–0.15 s per launch), and on Linux a run that uses CUDA creates its context in the background while torch imports (~0.1 s more). On an RTX 3090 a 4 s clip saves 0.25–0.3 s (RIFE 2x 1.56 → 1.30 s, `shufflecugan` 3.21 → 2.93 s); the output is unchanged (bit-identical wherever the baseline is deterministic).
- PyTorch CUDA upscalers warm up without recording autograd: model load is ~60 ms faster for `span` and its peak VRAM drops from 4.6 to 1.7 GB at 714p (`shufflecugan` 1.7 → 0.7 GB); output is bit-identical. TorchScript models (`rtmosr`) keep the old warmup.
- `--stabilize` (classic) runs its motion analysis on worker threads: a 1854-frame 720p clip takes 9.6 s instead of 13.5 s (900 frames of 1080p: 7.7 s instead of 9.7 s), with byte-identical output. Above 1080p it scales threads and frames in flight down to bound RAM: 300 frames at 4K take 5.2 s instead of 5.7 s for ~85 MiB more (the full counts held ~0.9 GB more).
- The `small_v3`/`base_v3`/`large_v3` and streaming `video_*_v3`/`video_limbo*` depth methods on CUDA, ROCm and TensorRT keep their post-process on the GPU (normalization, 1/depth and percentile stretch, chunk alignment, the resize to the output) and write each frame while the next forward runs: at 720p on an RTX 3090 `small_v3` 93 → 125 fps, `video_small_v3` 82 → 112, `video_limbo_v2` 101 → 115, `video_limbo_v2-tensorrt` 141 → 177, on about 2 CPU cores instead of 3 to 7.5. Output differs by at most 1 level on ~0.4% of pixels at 8 bits (GPU vs CPU resize rounding; up to 7/1023 on ~24% at `--bit_depth 16bit`), and VRAM rises 25–150 MiB (+0.4–0.7 GB for 1080p `--depth_quality high` streaming); `video_small_v2-tensorrt` also stops round-tripping each map through the host (59% less CPU, identical output).
- `small_v2` on CUDA, ROCm and MPS no longer squashes the frame into a square at `--depth_quality low`/`medium`: it keeps the source aspect ratio like upstream Depth Anything V2 (1080p `low`: 518×518 → 924×518, 1.78× the pixels). TensorRT, DirectML and OpenVINO stay at 518×518.
- Every model now downloads from the TAS model host; BiRefNet, TransNetV2, Depth Anything V2 small, Cyte and Limbo V2/V3 no longer depend on third-party locations.

### Fixed
- A video that failed while loading its models (or in depth, segment, object detection or stabilize) printed only "Processing failed for video: <path>"; the line now ends with the error's first line, and the traceback stays in TAS-Log.log.
- Fresh installs had no `ffmpeg_shared/` (since 3.0.0 it was only fetched for a URL input), so the After Effects panel's Auto Cut review failed with "ffprobe binary not found"; `--download_requirements` now installs it on Windows and Linux, warning instead of failing if that download does.
- `--autoclip` (pyscenedetect) failed with "Framerate must be of type int/float." on Linux for every untrimmed constant-frame-rate video long enough to use the faster nelux decoder (1080p past ~14 s): its frame rate was a `Fraction`, which the pinned scenedetect 0.6.7 refuses.
- `--segment_method anime-tensorrt` and `anime-directml` ran the segmentation model on the frame at its own size instead of the 1024 square the `anime` (CUDA) method uses, and wrote nearly empty mattes (alpha mean 0.03 vs 0.62 on a 720p anime frame); they now match `anime`. TensorRT builds a new engine on first use.
- `--segment_method anime-directml`: falling back to the CPU after a DirectML error lost the frame it retried and reported the run as failed; a second error on the CPU was dropped without failing the run.
- `--compile_mode` is ignored with a warning for `video_small_v3-rocm`, `video_base_v3-rocm` and `video_limbo*-rocm`, as for every other ROCm depth method; it used to compile them.
- `--restore linethinner-lite`/`-medium`/`-heavy` (the CPU variants) wrote pure noise under the default `--half`: torch's CPU fp16 `grid_sample` returns NaN at the frame border. The CPU path now computes in fp32.
- `--restore dpir` crashed on the first frame at any size not a multiple of 8 (854x480 included); eager restore now pads to the size multiple spandrel reports for the model, as it did for scunet.
- `distildrba*` placed inserted frames late in each gap (the 2x midpoint at 75% of the motion, 4x at 62/75/88%), so motion juddered; they now land at their own time.
- A custom upscale model whose own scale differs from its stage's factor (`--upscale span --custom_model my4x.pth`, stage 2x) is refused at startup naming the factor to use. TensorRT used to write the 4x frame past its 2x output buffer and encode garbage; CUDA squashed it to 2x or crashed the next stage; DirectML failed. A 1x model still runs on the PyTorch upscale methods as before; on `-tensorrt`/`-directml`/`-openvino`, where it never produced a correct frame, it is refused with a message naming the PyTorch method to use.
- `--moblur --dynamic_scale` ran motion blur without dynamic scale (a log-only "no effect without --interpolate"); motion blur's RIFE now gets it, as it gets `--ensemble` and `--static_step`.
- An argument error on a command line that also has `-h`/`--help`/`-v`/`--version` (`--upscale_factor 7 -h`) exited 0 after printing the error; it exits 2.
- `--autoclip_method transnetv2` wrote every cut one frame early, on the last frame of the outgoing shot; cuts now land on the new shot's first frame, as with the other autoclip methods (23 of 24 cuts on a test clip moved by exactly one frame).
- Videos at widths 2, 4 or 6 past a multiple of 16 (854, 1268, 1366, 642, ...) decoded on the CPU had those last 2-6 columns filled with leftovers from earlier frames (run-to-run noise or black edges); `nelux` 0.23.0 decodes every column, in every profile.
- RIFE CUDA `--dynamic_scale`: pairs that picked scale 2.0 (with `--ensemble`, scale 1.0 too) replayed a CUDA graph reading stale encoder features, so ~80% of interpolated frames at 720p `rife4.26` differed from the eager forward (min 26 dB), and `--ensemble --dynamic_scale` crashed with an illegal memory access. Output now matches the eager forward exactly.
- Depth no longer resets the other keys of a user's `PYTORCH_CUDA_ALLOC_CONF` (e.g. `max_split_size_mb`, `garbage_collection_threshold`) for the rest of the run; TAS now leaves a user-set allocator config alone.
- GPU stages could read a frame before the work producing it had finished: their private CUDA streams never waited for the caller's stream. Every stage now does (`src/infra/cudaStreams.waitForCaller`), with unchanged speed and bit-identical output on renders that were already correct. The SCUNet and AutoCAS restore paths were the ones where it showed (garbage restores in the padding tests).
- `--segment_mask` refuses a run whose trimmed frames have no mattes or shapes, instead of writing a fully transparent video and exiting 0, and logs how many frames it leaves transparent when coverage is partial.
- `--mask` refuses a `--sam_session` track folder: a track is white on the object, so read as a protect mask it protected everything except the object.
- `rife*-ncnn` on Linux wrote pure black inserted frames and exited 0 because the model path never reached the loader (macOS took the same path). It now loads, and a model folder missing `flownet.param`/`flownet.bin` stops the run with an error.
- `--upscale_method span-ncnn`/`shufflecugan-ncnn` crashed with `ModuleNotFoundError` on every OS. They now run on PyPI's `ncnn` wheel, on AMD, Intel and NVIDIA GPUs, tiling frames that do not fit the GPU's memory.
- NCNN always used Vulkan device 0, even on a hybrid machine with a faster GPU; it now picks the best one. `rife*-ncnn` without a Vulkan driver segfaulted; it now stops with a message, and automatic fallback skips NCNN there.
- Without CUDA on Linux and macOS, an automatic upscale fallback now picks `-ncnn` (GPU) instead of `-directml` (CPU there) where a sibling exists.
- An RTX card without a working CUDA (CPU-only torch, broken driver) crashed on `--upscale` and other CUDA stages; it now falls back like any other GPU.
- On a Linux system with no CA certificates, every model download failed with `CERTIFICATE_VERIFY_FAILED`; TAS now uses certifi's bundle there.
- The Linux profiles no longer install non-headless OpenCV, which needed GUI libraries that minimal systems lack. The `CPU:` log line is no longer blank on Linux.
- On Linux and macOS, a `-directml` or `-openvino` method that fell back to the CPU told users to check DirectX 12; it now says the stage is on the CPU and names `-ncnn`, `-rocm` or `-mps`. The Linux lite profile and docs no longer claim DirectML/OpenVINO support.
- The `--download_requirements` picker on Windows offered the `linux-rocm` profile.
- The portable build left out `extra-requirements-linux-rocm.txt`, so `--download_requirements linux-rocm` failed with "Requirements file not found".
- A single-PNG input to `--depth`, `--segment`, `--obj_detect`, `--stabilize` or `--moblur` wrote `<name>_00000001.png` instead of `<name>.png`, so TAS reported "Processing failed" and exited 1 though the image was saved. It now writes the named file and succeeds.
- A 16-bit RGBA `--mask` on the default half-precision path protected every opaque pixel and wrote NaN where it was transparent white: its values overflowed fp16 before being normalized.
- `--upscale <model> 3x`/`4x` with a 2x-only model (every bundled model except `maxine-*`) is now refused at startup, naming the stage and the fix; it crashed DirectML/OpenVINO on the first frame, scrambled TensorRT output and silently stretched CUDA output. For 4x, type the stage twice: `--upscale span 2x --upscale`.
- A fractional `--interpolate_factor` is now stamped at the rate its frames are planned on: `2.5025` on a 23.976 fps source wrote 60 fps instead of 59.94, ending 1.5 s before the audio on a 24-minute episode.
- A run that fails before its first frame now exits 1 even when `--output` already holds an earlier run's file; it counted as a success while the AE panel was told it failed.
- `rife*-directml`/`-openvino` reused a cached ONNX export built with the other `--ensemble` setting at the same size, silently ignoring `--ensemble`.
- In an `--ae` batch, a video that fails before processing starts after a completed one is now reported as failed; the panel kept showing the previous video's "completed".
- `--static_step` crashed on the first frame pair on the CUDA, ROCm and MPS RIFE paths, and was silently dropped for a whole factor given as `--interpolate_factor 2` or in `--json`.
- A `--json` config saved with a byte-order mark (Notepad's "UTF-8 with BOM", Windows PowerShell's UTF-16) now loads instead of failing with "Unexpected UTF-8 BOM".
- A custom ONNX upscale model on `-directml`/`-openvino` (including `artcnn_*`) now runs in its own precision and with its own tensor names; an fp32 or mixed-precision export under `--half`, or tensors not named `input`/`output`, crashed on the first frame.
- `--upscale animesr` (CUDA, ROCm) crashed when the stage before it handed on fp32 or CPU frames (interpolation above 1080p, `scunet-directml`, any `-directml`/`-ncnn` stage).
- `--resize 1080` (a bare number of 16 or more) is now refused as ambiguous, asking for `1080p` or `1080x`; it was taken as a 1080x scale and crashed later. Bare scales below 16 (`0.5`, `2`) are unchanged.
- A `--json` list for a single-valued option (`"input": ["a.mp4"]`, `"upscale_method": ["span"]`) or an empty `"restore_method": []` is refused at startup naming the key, instead of crashing later or running a restore stage with no model.
- A missing or unreadable `--mask` now stops the run at startup when interpolation or motion blur would use it; the job used to run without the protection and exit 0.
- `--stabilize`, `--moblur`, `--obj_detect` and the `anime-tensorrt`/`-directml`/`-openvino` segment methods ignored `--resize` at decode: stabilize wrote the top-left corner of the picture, and object detection and segment failed on every frame.
- `--stabilize` failed on every 10-bit or 16-bit source and turned a 16-bit PNG white, and `--stabilize_method dut` clamped such frames; both now keep the source's range, and 8-bit output is unchanged.
- An uppercase `.WEBM` output (`CLIP.WEBM` input or `--output OUT.WEBM`) kept x264 and failed after processing; it now gets vp9 like `.webm`.
- On macOS and Linux, an `--ae` render started within about a minute of the previous one reported the AE port as in use and sent the panel no progress.
- A `.txt` batch list saved as UTF-16 or UTF-8 with a BOM, or named with an uppercase `.TXT`, aborted the batch; lists are now read by their BOM, then as UTF-8, then in the system encoding.
- A local input whose name starts with `http` or `www` (`http_clip.mp4`, a `www` folder) was rejected as an invalid URL.
- `--obj_detect` on a 10-bit or 16-bit source fed the model out-of-range inputs and dropped every frame with a detection, failing the run.
- `--autoclip` with `--encode_method png` or `jpeg` wrote its cut list into a folder named `<name>-Autoclip.txt`.
- An `--output` that names an input video now stops before processing; it overwrote the source while reading it, failing part-way and destroying the original. A single still can still be written in place.
- The portable build left out `THIRD_PARTY_NOTICES.md`.
- A run that encoded no frames (`--inpoint` past the end) wrote a header-only video and exited 0, or reported an older file at `--output` as its result; it now fails, as does an encoder error raised after the last frame.
- A YouTube URL run without a terminal crashed in the quality picker with `termios.error`; it now downloads the best quality and says so.
- `--segment` with `--encode_method png` or `jpeg` segmented every frame and then failed; the matte is written as `<name>-Segment.mov`, and an explicit `--output` that cannot hold ProRes 4444 (anything but `.mov`/`.mkv`) is refused at startup.
- `--depth` methods that decode on the CPU, and `--autoclip` `transnetv2`/`maxxvit`, read 10-bit and 16-bit frames as if they were 8-bit (garbage depth with exit 0, a TransNetV2 crash on CPU); they now get 8-bit frames.
- A YouTube link copied from a playlist or mix (`watch?v=...&list=...`) failed with "No valid resolutions found"; TAS now downloads just that video.
- A `python build.py` interrupted while downloading Python left a truncated archive that broke every later build; downloads are now kept only once complete.
- A `python build.py` interrupted while unpacking Python left an interpreter without its standard library that every later build reused; extraction is now trusted only once it has finished.
- Portrait phone videos (stored landscape with a 90-degree rotation flag) were planned at the stored size while the decoder delivered upright frames: `--resize` wrote a squashed video, `--stabilize` a cropped one, `--autoclip transnetv2` crashed, and fixed-size models were built for the wrong shape.
- The AE panel missed a video's "completed" or "failed" whenever another update followed it quickly (about 1 in 3 two-video `--ae` batches under load): the relay forwarded only the newest queued update. Terminal statuses are now always delivered, in order.
- In an `--ae` run the panel never received the last video's "completed" or "failed" (the only status of a single-video run): the relay process was killed at exit before sending it. TAS now delivers it before exiting (waiting at most 1.5 s), and Ctrl-C no longer leaves the AE server running and holding its port.
- When nelux could not decode an input and TAS fell back to OpenCV, a decoder `--resize` (and the object detect, stabilize and video depth decode size) was ignored and frames arrived at the source size, failing on a shape mismatch.
- A model or FFmpeg download whose connection stalled hung the run forever; reads now time out after 60 s, and a model download is retried (a timed-out FFmpeg download fails or warns instead of hanging).
- Without an output file name, the output copied the input's container even when `--encode_method` cannot be written into it (`.mov` with `av1`/`vp9`, `.avi` or `.m4v` with `x265`), failing at the first frame after the models loaded; such outputs are now `.mp4`.
- `--ae` runs told the panel "Downloading model ..." on every model load, even with the weights already on disk.
- A URL run processed an earlier download with the same title (another quality, or another video) instead of downloading again.
- A download-only URL run to an `--output` that already existed failed on Windows after the whole download.
- A TensorRT engine built from a `--custom_model` (or RIFE weights) that was later replaced under the same file name kept running the old weights; an engine older than its model is now rebuilt.

### Removed
- Every `og_*` depth method. Use `small_v2`, `video_small_v2` (`--half false` for fp32) or `large_v3`; `og_large_v3`'s metric checkpoint has no replacement.

## TAS Adobe Edition
### New
- **Add step** in the processing pipeline: add another Restore, Interpolate or Upscale to the chain, each with its own settings and its own place in the order, so a clip can be interpolated 2x and then 3x. Added steps are numbered ("Interpolate 2"), saved with presets and can be removed from their row. Smooth held frames and resampling apply only to the first interpolation: when an added Interpolate runs before the base one they are skipped, and the Interpolate step says so.
- **Block** duplicate detector for Smooth held frames: it compares the full-resolution frame in small blocks, keeps mouth flaps and blinks the downscaled detectors miss, runs on any device and is free.
- **Max pixel change** for Smooth held frames (default 40 of 255; slide to the top to turn it off): a frame the SSIM, MSE, VMAF or FlowNetS detector calls a duplicate is checked again at full resolution and kept when any pixel changed by more than this. Block does not need it.
- **Resample held drawings** on Interpolate (off, or 1 to 6 passes; 2 for twos, 3 for threes): re-times every frame to the motion midpoint of its neighbours, keeping frame count, frame rate and audio; with the factor at 1x it resamples at the source frame rate. Not with Smooth held frames, DistilDRBA or Maxine; NCNN models take at most 2 passes. It switches off Remove dead frames, and the queue summary shows "Resample N".
- Depth models: Limbo V3 (CUDA, ROCm, TensorRT, OpenVINO, MPS) and Video Limbo V3 (CUDA, ROCm, TensorRT), and MoGe-3 (CUDA, ROCm, TensorRT, MPS, OpenVINO and DirectML; the last two run its refiner on the CPU). All are sponsor features except MoGe-3 DirectML.
- OmniShotCut auto-cut detection (CUDA and ROCm, sponsor tier), which also finds dissolves and fades and cuts at their middle. It decides every cut itself, so the sensitivity slider is disabled while it is selected.
- ShuffleCugan and SPAN NCNN upscalers in a new NCNN section, for any Vulkan GPU.
- **Low CPU usage (NVIDIA)** switch in Settings (`--low_cpu`): while a CUDA model runs, TAS sleeps through GPU waits instead of keeping a CPU core busy. No effect on other GPUs.

### Changed
- The panel layout is rebuilt on one Spectrum system: one page gutter and card header everywhere, buttons that stack instead of wrapping in narrow docks, a single-card queue with flat rows, reordered Settings with inline help, and a compact empty state in docked tabs.
- The panel follows the host's colour: it picks Spectrum's darkest or dark theme from the host panel colour, paints the exact host colour when it is close, and on first run follows the host's light or dark setting.
- Smooth held frames follows the backend's new defaults: the Block detector (was SSIM) and a max held-frame span of 4 (was 6). A hold longer than the span now keeps the previous drawing and moves only over its last frames instead of staying as copies. Saved settings and presets that never turned Smooth held frames on move from SSIM to Block and from a span of 6 to 4; ones that turned it on keep their detector and span.
- After Effects renders (active comp, selected layers) and queue pre-renders now cover only the comp's work area even when the default render-settings template uses "Length of Comp". With nothing selected, rendering the active comp now renders your work area, not the whole comp.
- On macOS, a non-sponsor's Upscale falls back to ShuffleCugan NCNN instead of being switched off.
- Windows AMD sponsors get the experimental AMD ROCm runtime from TheAnimeScripter 3.1.0. The panel used to look for installer files no backend release shipped, so it always installed the lite (DirectML) runtime. When the backend has no Windows ROCm build for the GPU (no Polaris, Vega or older Ryzen graphics), a first install falls back to the lite runtime instead of failing, and the panel stops retrying ROCm in the background for that backend version and those GPUs (a backend update or a GPU swap tries again). A first install reports any other ROCm failure as it is; the background upgrade stays silent and leaves the current install untouched.

### Fixed
- On macOS, a non-sponsor can no longer run the sponsor-only MPS models. Restore and Depth have no free model there, so those steps are switched off at run time; a job left with nothing to run now fails straight away with a message saying so instead of reaching the backend empty.
- Backspace on a queue row's Failed toggle no longer deletes the job.
- ProRes and GIF outputs are written as `.mov` and `.gif` (including object-detection-only runs and Premiere Pro). They were named `.mp4`, so the backend processed every frame and then failed at the muxer.
- Premiere Pro refuses PNG and JPEG sequence encodes before the run starts, with a message to pick a video encoder; it used to process every frame and then fail with "Output file not found".
- The queue no longer stops for good when the progress connection drops. The backend's progress server is down during pre-renders, model loads and between items; the panel gave up after about 25 seconds of that, lost progress for the rest of the session and could leave the queue paused before the next item.
- Cancelling a job while it is still being prepared stops it; it used to launch anyway and finish as done.
- A run that read the layer's source file directly (no pre-render) is imported into the layer's comp, above that layer, at its in point, instead of into whatever comp was active at a start time left over from an earlier item.
- A PNG or JPEG sequence run that wrote no frames no longer imports an earlier run's sequence folder, and Auto Cut no longer reviews a previous video's cuts when a run writes none.
- Premiere Pro: a linked clip whose audio is listed first in the selection is placed on the correct video track, and a result imported into the bin selected in the Project panel (or with its path spelled differently) is found and placed.
- "Open in default player" in the Media Browser no longer runs commands hidden in a file or folder name containing `&` or `|` (Windows).
- The queue list no longer pulls focus and scroll back to the focused row on every progress update during a run.
- Once a newer TheAnimeScripter release was published, the panel reopened the backend installer on every launch: it accepted only a backend of exactly its own version but installed the latest one. It now accepts a backend of its own major.minor that is at least its own version (3.1.0 or a later 3.1 patch for panel 3.1.0), installs the newest such release, and offers a newer 3.1 patch with a non-blocking Update notice. A backend from another minor, or older than the panel, still opens the installer. When no matching backend can be downloaded, the installer stops with a message instead of downloading an incompatible one.
- A second Interpolate step silently inherited Ensemble or Dynamic Scale from an earlier one; later steps now send their own settings.
- A Restore row left on with no models ran the backend's CUDA default (`anime1080fixer`), which fails on AMD, Intel and Mac; it now gets the free fallback model, or Restore is skipped on macOS.
- Settings > Reinstall refuses to delete a backend folder that is a git checkout, as the installer already did.
- The installer falls back to the newest compatible TheAnimeScripter release when the latest one has no archive for this platform yet.
- Remove Dead Frames on a trimmed layer blended the first frame, played every kept frame one frame late and added the source's last frame.
- Trim to Work Area with nothing selected turned layers outside the work area into 1-frame flashes (or failed with TRIM ERROR); they are now left alone.
- A failed Remove Dead Frames step now fails the queue item instead of reporting it done.
- Queue Cancel and Stop now stop a YouTube download and its re-encode, and a cancelled YouTube item is no longer imported or marked completed.
- A failed first yt-dlp setup (for example offline) no longer breaks YouTube import until After Effects restarts.
- Account linking: a denied, expired or timed-out Patreon link no longer waits forever, and cancelling then starting a new GitHub or Patreon link no longer lets the old one overwrite the new one with "Authorization timed out".
- The account badge showed $10 and $12 sponsors as Bronze and $30 as Silver.
- Auto Cut review: kept clips can be previewed after Apply, and Clear cache no longer leaves a clip showing Failed.
- Media Browser: folders and files with `%` in their name can be chosen.
- Graph editor: lock-angle and lock-length drags keep handles inside 0 to 1, so the exported `cubic-bezier()` matches the drawn curve.
- Trace tab: quota, rate-limit and network errors show their real reason, reopening the Source section no longer re-runs the auto trace, and the source switch has a proper screen-reader label.

### Removed
- The `og_` depth builds (`og_small_v2`, `og_video_small_v2`, `og_large_v3` and their TensorRT, OpenVINO, ROCm and MPS twins), which the backend dropped. Persisted selections, presets and already-queued items move to the same checkpoint on the same accelerator (`og_small_v2` → `small_v2`, `og_large_v3-mps` → `large_v3-mps`, and so on; queue store v5).
- The depth map **Normalize over time** toggle: the backend no longer has `--depth_norm`, and the panel no longer sends it.

## TAS-Standalone
### New
- **macOS and Linux.** TheAnimeScripter now runs on Apple Silicon Macs (a `.dmg`) and on x86_64 Linux (an AppImage and a `.deb`), next to Windows. Each installs the TAS engine built for its own system, with its own dependency sets (Linux: CPU, NVIDIA CUDA or AMD ROCm; macOS: CPU or Apple Metal), and the Linux engine downloads like the Windows one. The macOS app is not notarized, so the first launch needs System Settings > Privacy & Security > Open Anyway, and it checks for updates but links to the release instead of installing them. On Linux, updates install into the AppImage or the installed `.deb`. Intel Macs and Arm Linux are not supported.
- **AMD graphics on Windows.** With a sponsor account, a PC with an AMD GPU and no NVIDIA one now installs the AMD ROCm dependency set (experimental in TAS), which runs the `-rocm` models. If it cannot install (TAS has no Windows ROCm build for some AMD GPUs, such as Vega APUs and Polaris), the engine screen offers **Install the standard engine instead**, so a sponsor is never stuck there.
- **Draw a protect mask.** The Protect mask on Motion blur, now also shown on the Interpolate card, can be drawn over the video instead of supplied as an image: rectangles, ellipses, polygons and brush strokes, subtracted areas, feathering, named regions, a one-click subtitle band and "protect everything except the marked areas", with undo, redo and zoom. A drawn mask can be reopened and edited. A folder of per-frame masks (`000123.png`) is accepted too, for an area that moves.
- **Rotoscoping on the Segment pane.** Open rotoscope lets you click the objects to cut out and has SAM 2 follow them through the video (an anime or a general model), with AI click and AI brush, painted and Pen shapes that can follow the picture, Refine Edge, several views, a timeline and undo. Tracking stops at scene cuts, and Trim to tracked frames limits the render to what was tracked. While a rotoscope is set, the objects are cut out with transparency instead of running the segmentation model. No sponsor account is needed. Tracking runs on the GPU when the engine's PyTorch can use it (CUDA or Apple Metal) and on the CPU otherwise, which is always the case with the standard dependency set on Windows.
- **New engine features from TAS 3.1.0:** Resample passes on the Interpolate step (smooths animation drawn on twos or threes without detecting duplicates; with Factor 1 it only re-times the source), the Block duplicate detector, Max pixel change for Smooth dedup, a Low CPU use option for NVIDIA GPUs, Limbo-V3 and MoGe-3 depth, and the OmniShotCut detector for Auto clip, which also finds dissolves and fades. Limbo-V3 needs a sponsor account, like the other Limbo models.
- **The Chain reads as a thread.** A line runs through every step from a Source cap (the video's size and frame rate) to an Output cap (what the chain produces); each step's node lights up when the step will actually run and shows the size or frame rate after it. Drag a step by its node to reorder the chain (or focus the node and use the arrow keys), and remove any step, including a main card, from its overflow menu; Add step brings it back.
- Warnings under the Chain when the result would be larger than 8K or faster than 240 fps.
- Steps rule out settings their model cannot do (a 2x-only upscaler offers no 3x or 4x) and say why, and the Resize box explains a target TAS would refuse, understanding "Full HD", "UHD" and "1920 x 1080".
- Model pickers show a one-line description under each model, and locked options say "Needs a sponsor account".
- The queue keeps jobs waiting while no engine is found and starts them once one is set, and retries instead of failing a job while the engine is busy (a run, an install or the rotoscope window). Adding a job that repeats another, or writes the same output file, asks first.
- A run or queued job that could not start is recorded with its reason, in the Logs pane and in History.
- **Copy command** in the Logs pane copies the exact command Run would start.

### Changed
- **The engine is TAS 3.1.0.** On the next launch the engine screen asks to update an existing install (about 100 MB), and its dependencies are re-checked.
- Deduplicate and Smooth dedup default to the new Block detector, which compares the full-resolution picture and keeps mouth flaps and small changes. Smooth dedup's Max duplicate span defaults to 4 (was 6), and a longer hold keeps the previous drawing and interpolates only its last frames instead of filling it with copies.
- The feature tabs (Depth, Segment, Object detection, Motion blur, Auto clip) are modes: opening one selects it and the Run button names it ("Run depth"); returning to Chain switches them off again. They no longer have their own on/off switch.
- New settings, the Suggested chain and the built-in presets start on models that use this computer's GPU without a sponsor account: DirectML on Windows, NCNN on Linux and macOS. Pickers hide builds that cannot run on this system, list the CPU-only DirectML and OpenVINO builds last off Windows, and explain a saved model that suits another system poorly.
- History **Re-run** restores the run's settings and trim, not only its video, and goes through Run's own checks and overwrite question. Older entries restore only the video, with a note.
- Applying a preset replaces the chain instead of merging into it. The Presets menu groups saved and built-in presets, marks a preset you changed after applying it, and warns when a preset from another system uses models that run poorly here. Reset to defaults asks first, and preset names keep their punctuation and non-English characters.
- The Suggested chain sits at the top of an empty Chain while a video is loaded, with a Not now button.
- Run is also blocked when the output would overwrite the input or the input is not a video, and the Run button lists every remaining blocker. The free-space check measures the drive the output is written to, not the input's.
- Output naming follows TAS: an output path with no extension is a folder, a typed name gets the run's extension, and choosing a new video clears an output named after the previous one. The filename template's placeholder is `{INPUT}{CHAIN}`, the engine's own naming.
- The queue shows a failed job's reason on its card, reorders only waiting jobs, and History marks runs that never started.
- Show in folder on a moved or deleted file opens the nearest folder that still exists.
- Settings: Choose folder refuses a folder that cannot run TAS and says why, and Detect again reports what it found. Window material appears only on Windows; elsewhere Match system follows the desktop's colour scheme. The engine setup screen shows its two steps with their sizes.
- The Encoding pane's size estimate became Size and time, using the trimmed length.
- A refused typed trim value explains why instead of being dropped or clamped.
- Protect masks may be WebP, BMP or TIFF as well as PNG and JPEG on engines that read them, and a mask the engine cannot read now blocks the run (an older engine used to render with nothing protected).
- Plainer labels and help throughout, and the titlebar shows the TheAnimeScripter logo.
- Live progress bars, the log, theme switches and the mask and rotoscope editors do much less work while they update, and the log keeps following a fast run until you scroll up.

### Fixed
- Smooth dedup with the Interpolate card off ran TAS's default CUDA model without the sponsor check. It now uses the card's model and factor and checks them.
- A second Run shortly after the first could replace the first output without asking.
- Cancel did nothing for a job the queue had started by itself, and the first log lines of such a job could be lost.
- A failure that merely mentioned a cancellation was reported as Cancelled and paused the queue. A Cancel that arrived just after TAS exited no longer retries the run, and the queue no longer stalls after a run that failed on its retry.
- Switching to a different dependency set (for example back to the standard one after a GPU set) kept the previous set's several-GB PyTorch build. It is now replaced.
- A failure's last log lines (missing dependencies, out of memory, no processing method) could be lost, so the failure was misclassified. A command TAS refuses outright is no longer retried.
- A crash or power loss while saving could wipe the settings, the queue or the history. Settings, presets and other files saved with a byte order mark (Notepad, PowerShell) now load.
- Reading a video's details could hang forever on a stuck network share or a broken driver.
- An engine download whose connection dropped ended in a confusing extract error instead of saying so.
- Window shortcuts and the mouse side buttons could act behind an open dialog.
- Number boxes showed 2.5 as 3.
- A non-video file could be chosen as the source.
- A sponsor-gated restore model could run without a sponsor account: a Restore card left on with an empty model list sent a bare `--restore`, which TAS runs with its CUDA default. Run now asks for at least one model.
- Presets that name a withdrawn model: a restore list or a repeated step with a model that no longer exists is left out and named in the preset warning (a stale step loads switched off) instead of silently running the CUDA default.
- An engine install interrupted while unpacking or copying is no longer taken for a complete engine; the next launch finishes it.
- A GPU check that fails or times out on Windows is asked again instead of remembered for the session, and a sponsor's GPU install stops with a message instead of silently installing the standard set.
- Removing or clearing a queued job while it was starting launched a render with no job behind it (no progress, no Cancel, no History entry).
- A successful render of a file whose name contains words like "no processing" or "out of memory" was reported as failed; failures are now classified from TAS's error text, not from file names.
- The run status now shows TAS's Loading model, Downloading model and Building buffers steps instead of skipping them.
- Video length used the container's duration, so a clip with longer audio read too long (wrong bitrate estimate and MKV frame count).
- The preview stopped working (seek and scrub failed) after switching between more than 8 videos and back.
- Custom background: an import that fails keeps the current background, and a new picture with the same file name shows at once.
- Clearing a number box and clicking away saved 0; it now keeps the previous value.
- Progress ETA showed "1m 60s" for half a second before each minute.
- Check for updates no longer hides the macOS Download update link or a running download's progress.
- Uninstall on Linux now also stops a leftover dependency install when the data folder path goes through a symlink.
- Copy command quotes a video at a drive root (`E:\clip.mkv`) and, on macOS and Linux, any path with shell characters correctly.
- Predicted output names keep the input extension's case, use `.mp4` when the input container cannot hold the chosen encoder (as TAS does), and a `www.` URL input no longer sends `--output www.youtube.com`.
- Developer: `bun run fetch:base` works on Linux (bsdtar or unzip) and keeps the existing `base-tas` when it cannot extract.

### Removed
- The Keep audio, Keep subtitles and Keep metadata switches, the Tiling option and the Autopilot suggestion box. None of them reached the engine; presets that contain them still load.

## [3.0.0] - 2026-11-01

### Added
- Stages repeat and take their settings as values, run in the order typed: `--resize 720p --upscale span --interpolate rife4.26 --upscale shufflecugan --interpolate 3x --restore scunet nafnet`. A repeat without values reuses the previous stage's settings; `--upscale_method`-style flags still work and apply to the last stage of their kind typed before them. See PARAMETERS.MD, Stages and values.
- `--resize` is a stage with a target (`1920x1080`, `1440p`, `4k`, `0.5`, `50%`) that runs wherever it is typed; typed first it is done by the decoder, bit-identical to the old `--resize --resize_factor`.
- `--smooth_dedup` takes values and can be followed by a second interpolation: `--smooth_dedup 1x --interpolate 2x`. Without values of its own it still takes over a single `--interpolate`, whatever long flags surround them.
- `--json` takes a `"chain"` list (`["resize 1440p", "upscale span", "interpolate rife4.26 3x"]`) with the command line's value grammar.
- Added NVIDIA Maxine Video Frame Generation interpolation (`--interpolate_method maxine-low`, `maxine-medium`, `maxine-high`) from `nvidia-vfx` 0.2.0.0. Requires an RTX 40/50 (Ada/Blackwell) GPU; older GPUs now fail with that requirement named instead of `code -1999`.
- Added `rife4.26-ultra` interpolation (also `-tensorrt`, `-directml`, `-openvino`, `-rocm`, `-mps`): rife4.26-heavy's weights run as four flipped views averaged after every block, finished with a Catmull-Rom warp. On 442 held-out anime frames LPIPS 0.0842 → 0.0819 (closer on 87%), and on a panning fence the generated frames no longer lose 17% of their detail; it costs about 3–4× rife4.26-heavy's time and 4× its working VRAM (RTX 3090).
- Added RIFE 4.26 and 4.26-heavy interpolation (`rife4.26`, `rife4.26-heavy`, each also `-tensorrt`, `-directml`, `-openvino`, `-mps`). 4.26 reuses the 4.25 architecture; 4.26-heavy keeps 4.25's block widths and widens the feature encoder to 16 channels.
- Added `birefnet` and `birefnet-rocm` segmentation methods for anime video frames, using Zarxrax's BiRefNet Lite checkpoint and writing an RGBA matte.
- Added `-rocm` (AMD ROCm/HIP, Linux) counterparts for all PyTorch CUDA paths: upscale, interpolate (RIFE/DistilDRBA), restore, dedup, scene-cut, segment, depth, motion blur, transnetv2 autoclip, and DUT stabilize. Eager, no CUDA graphs; shares `.pth` weights with CUDA. New `linux-rocm` dependency profile.

### Changed
- PyTorch 2.14.1 → 2.15.0, torchvision 0.29.2 and `nelux` 0.22.0 (its 2.15 build; 0.21.0 does not import under 2.15) in every profile. Linux CUDA moves from cu130 to cu132 (2.15 has no cu130 wheels), ROCm from 7.2 to 7.14 (gfx900/gfx906 no longer supported), `triton-windows` to 3.9; MPS now needs macOS 15 or newer.
- Every `--encode_method` now encodes in-process through Nelux; the FFmpeg-subprocess writer is gone. The plain names (`x264`, `nvenc_h264`, `prores`, ...) now give what their `*_nelux` twins did: within 0.2 dB of the old output and up to 18% smaller. QSV, AMF (not yet tested on AMD hardware), ProRes 4444 segment output and PNG/JPEG sequences included.
- FFmpeg is no longer downloaded at startup (or installed with Homebrew on macOS): TAS fetches it the first time it is given a YouTube URL, for yt-dlp's stream merge.
- RIFE `-tensorrt` no longer loads the PyTorch model when its engines are cached: the first frame's and a scene cut's encoder features now come from the pair engine, as every other frame's already did. Driver build 459 → 281 ms (`rife4.26`, 720p, RTX 3090); the first interpolated frame and the first one after a cut change slightly (~58-60 dB), all others are bit-identical.
- PyTorch upscale and restore models load through the one spandrel architecture that claimed that weight file last time (recorded in `.spandrelArchCache.json`) instead of importing all ~47: −65 ms per start after the first. A changed weight file or any changed spandrel source falls back to full detection.
- `--ae` no longer waits for the panel server to report its port before starting up (−85 ms per launch); a busy port is still reported.
- `--ae` on a port that was already in use no longer hangs at exit: progress kept queueing for the server that never started, and after ~800 updates (a few long videos in one batch) TAS never exited.
- Startup skips the NVML GPU probe when torch already reports CUDA and reads total RAM from the OS instead of importing psutil: −35 ms on every run.
- A word after a stage flag is now that stage's value: `--upscale spam` names the stage and the closest method instead of "unrecognized arguments", and `--interpolate rife 4.26` asks for `rife4.26` instead of reading a factor. A long flag given twice for the same stage with different values (`--upscale --upscale_factor 3 --upscale_factor 4`) is now an error, not last-wins; typed before every stage of its kind, the last one still wins.
- `--depth_quality high` needs far less VRAM on the CUDA/ROCm depth methods: the depth heads build their full-resolution stages in row bands, DualDPT (`small_v3`, `base_v3`, `limbo*`) skips its unused ray branch, the VDA frame cache is concatenated per level, and depth runs use expandable allocator segments. 1080p on an RTX 3090 (nvidia-smi): `small_v2` 1.5 → 0.84 GB, `large_v3` 6.6 → 3.0 GB, `video_small_v2` 3.4 → 1.7 GB, `video_small_v3` 18.5 → 5.3 GB; output stays within the rounding the models already run at, and `low` is bit-identical.
- fp32 depth (`--half false`, `og_video_small_v2`) switches DINOv2 attention to SDPA once the full attention matrix would exceed 256 MB instead of materializing it: 1080p high `small_v2 --half false` 8.3 → 0.9 GB, `og_video_small_v2` 8.6 → 3.1 GB.
- Bumped `barflow` `0.5.1` → `0.6.0`: resizing the terminal mid-run no longer leaves stale progress-bar frames stacked above the live one or hides the bar. Ctrl+C now closes open bars before the force-exit, so the shell keeps its cursor (0.6.0 hides it while drawing) and the interrupt warning gets its own line instead of overwriting the bar.
- Bumped `nvidia-vfx` to 0.2.0.0 (Windows and Linux CUDA profiles). The wheel no longer bundles TensorRT, so first install drops from ~793 MB to ~537 MB on Windows, and the post-install step that pruned ~470 MB of unused TensorRT libs is removed.
- Bumped PyTorch to 2.14.1 and torchvision to 0.29.1 in every dependency profile (Nelux 0.19.0 unchanged, same 2.14 ABI). The `linux-rocm` profile now pulls from the `rocm7.2` index; `rocm6.4` has no 2.14 wheels, so the profile could not install.
- Every Limbo method (`limbo*`, `video_limbo*`, all backends) now honors `--depth_quality` instead of forcing `low`: `medium`/`high` keep the source aspect with a 700 px or native longest side, and TensorRT/OpenVINO export their ONNX locally at that size on first use. `low` is unchanged (1080p `limbo_v2` CUDA on an RTX 3090: 46.9 / 44.2 / 8.4 fps at 504x280 / 700x392 / 1932x1078).
- Progress bar: speed and ETA track the last ~2 s instead of the whole-run average, so warm-up stops skewing the ETA and slowdowns show up (simulated throttle: 53 fps shown vs 50 true, was 76). With interpolation it shows output and source fps; the bar is titled with the input name and the encoded resolution/fps (e.g. `Input │ 2160p/60fps`, a final `--resize` included) instead of a random verb, and standalone tasks name themselves (`Depth`, `Stabilize: render (2/2)`); live dedup/scene-cut counts follow the bar; the bitrate waits 3 s for the encoder to catch up. The line is fitted to the terminal width, dropping the least useful fields first, instead of letting barflow hide the bar.
- The terminal tab is titled `TAS: <video>` (`[n/total]` in batch runs) and the shell's own title is restored on exit, Ctrl+C included, instead of being left as `TAS`. On Windows it goes through `SetConsoleTitleW`, so it also works in consoles with VT processing off (~36 µs, no new imports).
- URL downloads (yt-dlp) show one barflow bar per stream (`Downloading video`, `Downloading audio`) instead of yt-dlp's own `[download]` line, which ran together with TAS's on one line and redrew for every fragment. On fragmented (HLS/DASH) streams the bar climbs steadily instead of jumping between 100% and ~30%.
- URL downloads are named after the video title plus the run's suffixes (`D's Raid on Maelstrom - Cyberpunk Edgerunners 2 - Clip - Netflix Anime-Int2.mp4`) instead of `TAS-YTDLP-Int2.mp4`; `TAS-YTDLP` remains the fallback for a title with no usable characters.
- When stderr is not a terminal, the bar no longer writes ANSI redraws into logs (43 KB for a 30 s run); a plain status line is printed every 10 s and at the end.
- RIFE on CUDA (all variants, fp16 and fp32) and TensorRT now runs one shared implementation, `src/rifearches/rife_fast.py`. RTX 3090, `rife4.26` 720p fp16: CUDA 183 -> 232 fps (+27%), TensorRT 201 -> 332 fps (+65%); 1080p CUDA +27% (4.26) / +39% (4.26-heavy); fp32 ~1.5x. Output is unchanged (ATD-12K GT PSNR within ±0.002 dB). TensorRT engines are rebuilt once (new `_u3` cache name). DirectML/OpenVINO are unchanged.
- `rife_elexor` (CUDA/MPS/ROCm and TensorRT) runs the shared implementation too: CUDA 720p fp16 ~+20%, and fp16 output lands closer to fp32 (+0.05 dB vs ground truth). `--ensemble` keeps the previous arch.
- RIFE runs its feature encoder once per frame pair instead of once per inserted frame when a pair needs several frames (`--interpolate_factor` > 2, motion blur, wide `--smooth_dedup` gaps): `rife4.26` 720p at 4x is +8% on CUDA and +10% on TensorRT, 2x unchanged. TensorRT now builds a small per-pair engine (`*_pair.engine`) next to the main one.
- `--depth` and `--segment` now honor the requested encoder: depth used to swap it for another with a warning. Depth maps keep the method's pixel format and segment output is `prores_segment`.
- Bumped `nelux` `0.20.0` → `0.21.0`. `*_nelux` encoders spend less CPU per frame (h264 NVENC at 4K from CPU frames: 4.8 → 1.95 ms, same fps), NVENC runs in torch's CUDA context instead of a second one (~220 MB less VRAM per encoder), uint16 frames into 10-bit encoders skip torch's per-frame conversion, and opening an encoder no longer blocks other Python threads.
- `*_nelux` writers hand nelux 0.21.0 what it now handles itself: a float frame into an 8-bit YUV format goes over as its CHW view (nelux narrows it on the GPU or with its AVX2 loader, by the writer's own rule), strided uint8/uint16 frames skip `.contiguous()`, and on CUDA hosts the encode is queued on the writer's stream with no per-frame wait, instead of behind the inference on the default stream. Paired against the previous writer (1080p fp32/fp16, RTX 3090): CPU/DirectML/MPS hosts `nvenc_h264_nelux` 157-203 -> 393-414 fps and `x264_nelux` 64-79 -> 107 fps; CUDA hosts 0.57 -> 0.37 ms of process CPU per frame at 1080p, NVENC fps +1%. fp32 frames and every 16-bit path give byte-identical output. fp16 frames now land on the exact value: the fp16 multiply put 131 of the 15,362 fp16 values in [0, 1] one level high (4% of pixels in a random 1080p frame).
- Bumped `nelux` `0.19.0` → `0.20.0`. `*_nelux` encoders keep each codec's own GOP length and B-frames, as their FFmpeg twins do: `x264_nelux` was 2.6 dB below `x264` at 1080p and is now within 0.2 dB at an 18% smaller file. Opus/Vorbis audio into a `.mov` now stays on the Nelux writer (transcoded to AAC) instead of falling back to FFmpeg.
- `nvenc_*_nelux` use the same rate control as their twins (`-cq` is VBR with a target quality, not constant QP): they wrote half the twin's size at 1.0-1.4 dB lower quality and are now within 0.3 dB.
- Flag order is now processing order: `--dedup`, `--restore`, `--upscale` and `--interpolate` run in the order typed (or the `--json` key order), not always dedup → restore → interpolate → upscale. Breaking: `--upscale` typed before `--interpolate` now upscales first, and restore or dedup typed after interpolate or upscale runs on the larger stream. Frontends that build the command line or a `--json` file (the After Effects panel, the Standalone app) must emit the stages in the order the user chose.
- `--dedup` typed after `--interpolate` still runs, with a warning, since dedup discards most frames interpolated across held drawings. `--smooth_dedup` places interpolation at its own position in the order; a smooth-dedup option typed without it does not move an `--interpolate` typed earlier.
- A temporal upscaler after interpolation (`--interpolate ... --upscale animesr`) now gets the next output frame as its neighbour. It used to get the next source frame, one frame off, so output for that combination changes.
- The frame loop runs the typed order as one chain: the startup line shows the resolved order and warns about costs (restore or dedup after upscale runs at the upscaled size; after interpolate it runs on every interpolated frame).

### Removed
- Removed GMFSS (`--interpolate_method gmfss` / `gmfss-rocm`, and motion blur's GMFSS path) along with its prebuilt CUDA softsplat extension; use RIFE or DistilDRBA.
- Removed the `*_nelux` encode methods (`x264_nelux`, `prores_nelux`, ...): every encoder is in-process now, under its plain name. TAS stops with the name to use instead.
- Removed `--output_scale`, `--resize_factor` and the on/off `--resize` (and their JSON keys, including `"resize": true`); each stops with its replacement. Use `--resize WxH` last for an output size: it resizes bicubic in the chain instead of bilinear in the encoder. Standalone capabilities (`--depth`, `--segment`, `--stabilize`, ...) no longer scale in the encoder; they take one `--resize`, applied at decode.
- Removed `--preset`, `--list_presets` and the saved `presets.json` loader; a `--json` file covers the same use. Existing `presets.json` files are no longer read.
- Removed `--interpolate_first`. Type the order instead: `--interpolate ... --upscale` is the old default. A `--json` file that still has the key gets the unknown-key warning.
- Removed the unimplemented `--segment_method cartoon` choice; argparse now rejects it with the list of supported methods.

### Fixed
- Non-integer `--interpolate_factor` values juddered: a source frame was written at the end of every gap even when its time was not an output slot's, so 2.5× showed times 0, 0.4, 1.0, 1.2, … and 1.5× stepped ⅓, ⅔, 1. Every output frame now sits at its own slot time; integer factors are unchanged.
- The progress bar and After Effects frame total for an interpolated run counted `source frames × factor`, one or more frames more than are written (744/744 shown, 743 written at 2×); they now count the frames actually written.
- A URL input with processing downloaded to the same path it was processed into (`output\TAS-YTDLP-Int2.mp4` as both input and output); the download is now the bare title. A URL with `--output <folder>` and no processing failed its final rename with "file already exists".
- RIFE `-rocm` interpolated the first frame pair of every video against the encoder features of its all-zero warmup frames (every RIFE except `rife4.6`, which has no encoder), so the first generated frame was wrong. It now encodes the real first frame.
- `scunet`, `scunet-rocm`, `scunet-mps` and `scunet-openvino` crashed on any frame whose width or height is not a multiple of 64, 1080p included (`EinopsError` / ONNX `Reshape` failure). They now reflect-pad to the multiple and crop back.
- `scunet-tensorrt` stretched any frame whose width or height was not a multiple of 64 to the engine size, then cropped the top-left, so output was magnified and lost its right and bottom edges (22 dB on a real 640×360 frame, 63 dB after). It now reflect-pads and crops.
- Upscalers that pad their input (`adore`, `fallin_*`, `shufflecugan` on CUDA, TensorRT and ROCm, e.g. at 854×480) could hand the writer a frame before its crop finished, writing stale or garbage frames. The crop now completes before the frame is returned.
- `artcnn-tensorrt` could upscale a luma or chroma plane before it was computed. The Y'CbCr split now finishes before the engine and chroma upscale read it.
- `fastlinedarken` (CUDA, ROCm and CPU) darkened the caller's frame in place as well as returning the darkened copy; the input is now left untouched.
- On Windows, a run with no installed dependency profile (a panel install whose pip step failed or was interrupted) hung forever at "Select which Windows dependencies to install" when started from After Effects, Premiere or the Standalone app, because the picker read its keys straight from the hidden console Windows gives a program started from a GUI host, whatever stdin the host passed. TAS now offers the picker only when stdin and stdout are both a console that has a window; stdin redirected from `NUL`, piped or captured stdout (including `| tee` in a terminal) and windowless consoles no longer count. Without one, it prints `TAS_DEPENDENCIES_MISSING` and exits with code 78 when `torch`/`torchvision` is missing or, on Windows, when no dependency profile is recorded, which the hosts answer with their installer. Other missing packages, and on macOS/Linux a missing profile record (from-source installs), are reported and the run continues, as it already did there. A bare `--download_requirements` with no terminal installs the hardware-detected profile instead of asking, and an install whose profile record cannot be written now fails instead of reporting success. Terminal runs still get the picker.
- BT.2020/HDR sources failed to render on macOS ("No such filter: 'zscale'"), because Homebrew's FFmpeg has no zimg. They now render as on every other platform.
- `--bit_depth 16bit` renders came out up to 0.4% too bright (10-bit peak white 943 instead of 940), because swscale's RGB→YUV conversion is off on 16-bit input. Frames now reach the encoder scaled to the white level Nelux expects, so white is 940.
- Sources above 8-bit (HDR, 10-bit encodes) decoded on the CPU, the default `--decode_method`, came out 0.4% darker (peak white 936 instead of 940): nelux's CPU decoder does not place white at 65535. Frames are now scaled by the white level the decoder actually produces, so CPU and NVDEC decodes match.
- `*_nelux` encodes on macOS with an MPS restore model (`--restore` with a `-mps` method) handed the model's MPS tensor straight to Nelux, which read the device buffer as host memory (garbage frames or a crash). The Nelux writer now copies any frame that is not on the CPU or CUDA to the CPU first, as the FFmpeg writer always has.
- `*_nelux` encodes fed from a CUDA pipeline could contain a partly or fully stale frame every few hundred frames (1080p NVENC: a frame at 13-32 dB among 49 dB ones; QSV: a stale first frame). The Nelux writer released each input before its own CUDA stream had read it.
- `rife4.21-directml` and `rife4.21-openvino` crashed at model load (`size mismatch for block0.conv0.0.0.weight`): they were built on the 4.20 network, but 4.21 is the 4.22 network.
- `--preview` in a batch: from the second video on, a preview tab left open from the previous video spun one CPU core at 100% (holding the GIL) for the rest of the batch while showing nothing. Each video's preview server now keeps its own frame source.
- `small_v3`, `base_v3`, `large_v3` and `og_large_v3` depth on CUDA/MPS is bit-identical to its pre-optimization output again; reading both percentile bounds in one call had moved the upper bound by ~1e-6.
- `large_v3` (CUDA, ROCm, MPS) wrote a flat, constant depth map on clean installs: the hosted checkpoint had 50 of its 64 head tensors zeroed. It now downloads `depth_anything_v3_vitl_mono.safetensors`, identical to upstream DA3MONO-LARGE, so cached copies of the bad file are replaced on the next run.
- `rife4.6-tensorrt` built its warp grid in fp16 even in fp32 mode, and in fp16 computed it in half precision (now 5 dB closer to the fp32 reference, +0.05 dB vs ground truth).
- `--static_step` was silently ignored by fp16 RIFE on CUDA/MPS/ROCm.
- `--ensemble` on TensorRT fed the reversed pass a stale feature map; it now matches the CUDA path and the reference arches.
- The progress bar stopped short (e.g. 598/600) when a video ended on duplicate frames under `--dedup`.
- `--depth_quality high` on the DA3 depth methods (`*_v3`, `video_small_v3`/`video_base_v3`; CUDA, ROCm, MPS) stretched the shortest side to the longest, running 16:9 sources at 3.16x their pixel count (4K → 6832x3850). That spilled VRAM into system memory, then OOMed even on 24 GB; 4K `og_large_v3` now runs at native resolution with a 12.3 GiB peak.
- `--depth_quality` was ignored by `video_small_v2` and `og_video_small_v2` (and their `-rocm` variants), which always ran at 518 px; `medium` and `high` now set the shortest side to 700 px and the source's own (1080p `video_small_v2` on an RTX 3090: 16.0 / 11.2 / 4.8 fps).
- Kept local development and agent artifacts out of the repository; portable builds and the manual Limbo exporter remain available from `src`.
- Prevented CUDA depth and held-frame output corruption by ordering batch construction and finishing new output operations before writer handoff. The legacy CUDA writer now protects queued input storage until its asynchronous reads complete.
- Limbo disparity normalization computes both quantiles in one sort; a one-thread CPU benchmark fell from 37.15ms to 18.99ms at 280x504.
- Temporal TensorRT depth normalization shares its quantile sort, reducing the measured 518x924 normalization stage from 0.60ms to 0.41ms on an RTX 3090.
- DA3 CUDA and MPS host postprocessing computes both percentile bounds together, reducing measured 1080p normalization latency by about 20% while preserving exact output bytes.
- Nearest scene-cut sampling casts the small sampled frame instead of the full frame, reducing temporary CUDA allocation by 91–98% when FP32 restored frames feed half-precision detection.
- Unequal-weight motion blur reuses its private frame stack, reducing temporary CUDA allocation by 44–47% with gamma correction enabled; dtype-promotion and broadcasting fallbacks are preserved.
- Restored full-frame object-detection mask blending to preserve OpenCV's exact pixel rounding for small boxes.
- Segmentation with an explicit `prores_segment` encoder now keeps its alpha channel instead of writing an opaque output.
- Startup probes CUDA once and passes it down to the dedup, smooth-dedup, stabilize, scenechange and backend-fallback guards (reusing the live parser instead of building a second one), and CLI action/default maps are cached per parser instead of rebuilt per access; saves ~1-2ms of startup.
- `gapPlan` returns `(count, None)` for integer-factor unit gaps so drivers run their own timestep ladder with the buffer cached, and `FrameWindow.staged()` caches `None` stage results via a sentinel instead of recomputing them.
- I/O queues keep 32 slots at or below 1080p and scale down with frame area above it (floor 8) to bound VRAM on 4K+ renders; decode normalization uses out-of-place math so it cannot mutate an aliased input frame.
- RifeDirectML and DistilDRBA-TensorRT skip redundant timestep buffer fills via shared `fillTimestepBuffer` caching (ORT per-insert rebind and all output clones unchanged); the 6ch scene-change DML path reuses its concat buffer and the AnimeSR-DML / 6ch paths run under `inference_mode`.
- `lookupRequiredMultiple` now strips `-rocm` like the other backend suffixes, so ROCm upscale methods hit the input-multiple table instead of probing; CUDA SSIM/MSE dedup resizes in the source dtype and casts the 224px result, leaving scores and drops unchanged.

## TAS Adobe Edition
### New
- Support for After Effects 2020 and newer.

## TAS-Standalone
### New
- **Default output folder** in Settings, under Output. Single videos and queued jobs without their own output path are written there instead of next to the input. The folder is created if it does not exist yet, and a change also applies to jobs already waiting in the queue.
- Performance options, the Preview toggle, the trim unit (frames or seconds) and the default output folder are now remembered across restarts. They are kept apart from chain presets, so applying a preset or Reset to defaults leaves them alone.
- Keyboard shortcuts: **Ctrl+O** opens a video, **Ctrl+Enter** starts a run (the overwrite prompt still asks first), and **Ctrl+,** opens Settings.
- The mouse back and forward side buttons move through the panes you have visited, like a browser.
- The Logs pane can save the log to a file. Clear log moved into an overflow menu next to it, one step away from a stray click.
- Media details gained a **Show in folder** action once a run has finished, and the preview header gained **Change video**.

### Changed
- Redesigned in the style of the Windows 11 Settings app: flat cards 4px apart, "On"/"Off" labels beside every switch, a standard 32px titlebar that dims while the window is in the background, a slimmer icon rail with Filled glyphs on the selected tab, and one consistent set of type sizes, empty states and animations. Animations follow the system's reduced motion setting.
- Chain cards behave like Windows expanders, and a collapsed card that is on shows what it will run ("ShuffleCUGAN · DirectML · 2x"). The quick-start presets now sit at the top of an empty Chain list.
- Presets are a single command bar under the Chain list: a Presets menu (favorites first), Save as, and an overflow with Reset to defaults. The per-preset list (rename, duplicate, export, delete) lives in Manage presets.
- Entering and leaving the Preview theatre view animates as one smooth motion, instead of the preview shrinking before it grew and the Run button jumping.
- Overlay controls on the preview (fullscreen, the compare labels) fade in on hover or keyboard focus, like a media player. Switching between the compare layouts eases the preview height instead of snapping.
- The overwrite prompt is a themed dialog instead of the unthemed system box.
- Themes use Fluent's own brand colour ramps and keep secondary text and button labels readable on bright palettes. The startup splash uses the last theme instead of flashing dark for light-theme users.
- The trim slider has Windows-style thumbs, and an ETA over an hour reads as h:mm:ss, matching Elapsed.
- The Settings dot on the rail stays neutral until TAS detection has finished, instead of briefly reporting a missing CLI. The Queue tab shows a dot while work is waiting or running.
- Media probing follows the TAS folder actually in use, and a video whose details failed to load is re-read automatically once the engine install supplies the tools.
- Electron 43.2 to 43.7.4.

### Fixed
- Updating the dependency set could fail with `WinError 5` because the engine was started first and locked PyTorch's files before pip could replace them. Dependencies now install without starting the engine.
- A failed, cancelled or interrupted dependency install could later be treated as complete, from a partial torch folder or the previous install's record. It now stays retryable until it actually finishes.
- An engine release zipped inside a top-level folder was downloaded again on every install even though a copy was already on disk.
- A disk error during the engine download could crash the install or leave it stuck on "Downloading…" forever.
- An engine update could leave old files behind, or fail to lay down the new ones, where a file had become a folder or the other way round.
- An older install that could not be moved on the first try (for example, locked by an antivirus scan) was never retried, so the app installed from scratch.
- Cancelling a run in the instant before TAS started let it start anyway, with the UI stuck on "Starting…". Quitting in that window did the same.
- The final log lines could arrive after the run already showed Completed.
- Windows line endings added an empty line after every log line.
- The `$ ...` command line in the log is quoted, so a path with spaces pastes back correctly.
- A failed metadata read was cached and kept failing until the app restarted.
- Copy reported "Copied" even when the clipboard refused the write.
- One unreadable preset file emptied the whole presets list, and a JSON file that was not a preset loaded as an empty preset instead of an error.
- Turning Discord Rich Presence off while it was still connecting turned it back on.
- Manual update checks could report "Checking" after the check had already found an update.
- On a display smaller than the minimum window size, the window opened larger than the screen.
- A dragged trim handle could get stuck in a dead drag after an interrupted gesture, and handles sat slightly to the right of the time they pointed at.
- Account requests left timers running in the background, and a failed unlink stopped the background account check.

## [2.10.0] - 2026-09-19

### Added
- Added `video_limbo-tensorrt` and `video_limbo_v2-tensorrt`: locally exported multi-view engines with 4/8/16/32-frame windows, overlapping depth alignment, and exact-length tails. Source weights, resolution and precision have separate export caches; engines also track window size. Added `tools/export_limbo_streaming.py` for raw safetensors.
- Added CUDA streaming depth methods `video_limbo` and `video_limbo_v2`, using the existing Limbo checkpoints and fixed resolutions with overlapping windows controlled by `--depth_window`.
- Added CUDA depth methods `video_small_v3` and `video_base_v3`, reusing DA3 Small/Base weights with cross-frame attention and overlapping 4/8/16/32-frame windows controlled by `--depth_window`.
- Added `cyte` 2× anime upscaling for CUDA, MPS, TensorRT, DirectML, and OpenVINO; corrected Limbo V2 downloads to use its published upstream files.
- `--inpoint`/`--outpoint` accept frame points with an `f` suffix (e.g. `--inpoint 100f --outpoint 500f`), resolved exactly without fps rounding; plain numbers stay seconds.
- `--depth_method limbo_v2` (plus `limbo_v2-mps`, `limbo_v2-tensorrt`, `limbo_v2-openvino`): Limbo-V2 anime depth finetune with the same fixed-resolution setup and backend coverage as v1; README and PARAMETERS.MD now list Limbo v1 and v2 side by side.

### Changed
- Updated PyTorch to 2.14.0 and torchvision to 0.29.0 across all dependency profiles, with Triton 3.8 on Windows and PyTorch-2.14-compatible Nelux 0.19.0. Corrected mismatched CUDA wheel pins in the Linux profiles.
- An `*_nelux` `--encode_method` combined with `--bit_depth 16bit` now stays on the in-process encoder instead of falling back to the plain FFmpeg twin: frames are carried as uint16 at full precision into a 10-bit pixel format (yuv444p10le, yuv420p10le for `av1_nelux`, p010le for `nvenc_h265/h265/av1_nelux`), mirroring the twin's 16-bit output. Requires nelux >= 0.17.0; an older installed nelux still downgrades loudly, and `nvenc_h264_nelux` stays 8-bit like its twin since NVENC H.264 has no 10-bit path.

### Fixed
- `slow_x265` and `slow_x265_nelux` now select the profile from the output pixel format, allowing 16-bit input to encode without an incompatible `main` profile error.
- RIFE CUDA inference now orders input and timestep writes before inference, refreshes captured encoder features at higher interpolation factors, and clears warmup features when graph capture fails. This prevents intermittent incorrect interpolated frames and stale-feature output in eager fallback.
- `--dedup`/`--smooth_dedup` output names carry the CLI `--dedup_sens` value (e.g. `-Dedup35`) instead of the mapped detector threshold (`-Dedup0.965`), which varied by backend.
- A fractional `--upscale_factor` via `--json`/`--preset` (e.g. 2.5) is rejected at startup instead of silently passing the check while leaving 2.5 stored for model dims; whole-valued floats (2.0) are coerced to int.
- `--segment_method cartoon` is rejected at startup with a `CliValidationError` naming the supported methods instead of failing late with `NotImplementedError` after metadata probing.
- `small_v2-tensorrt` and `og_small_v2-tensorrt` engine builds no longer fail with `Dynamic input tensor input is missing dimensions`; a failed build now raises instead of crashing on `num_io_tensors`.
- Video inputs with only 1 detected frame now warn to check the AE work area / prerender range and time remap.

## TAS Adobe Edition
### New
- AMD ROCm (`-rocm`) counterparts for every CUDA model in the pickers: upscale, interpolate, restore, depth, segmentation, dedup and scene-cut detectors, autoclip, stabilization and motion blur. They sit in a new AMD ROCm section shown on AMD GPUs, are sponsor-gated like their CUDA twins, and the installer gains the `linux-rocm` runtime profile.
- The depth picker matches the backend's `--depth_method` choices exactly, adding `small_v2`, the full MPS image-depth line, `og_small_v2-openvino` and the streaming methods (`video_small_v3`, `video_base_v3`, `video_limbo`, `video_limbo_v2`, their TensorRT builds and `limbo_v2-openvino`). The temporal-window picker applies to all of them.
- Depth Map Settings gains a **Normalize over time** toggle (`--depth_norm`).
- The Encoding Codec picker covers all 54 backend encoders: AV1, VP9, QSV VP9, ProRes Segment, GIF and Lossless NVENC, plus the 18 `*_nelux` twins it was missing. The NVENC twins are sponsor-gated.
- Preview Options gains a port field (`--preview_port`). Left empty, the backend falls back to a free port when 5000 is taken.
- Trims accept frame-exact `<frames>f` values.
- The Media Browser and file pickers list `.m2ts`, `.mts`, `.mpg`, `.mpeg`, `.m2v`, `.flv`, `.wmv` and `.ogv`, which decode normally and are written out as `.mp4`.

### Changed
- Interpolation factors below 1 are rejected in the field and at enqueue time, since the backend exits on them. Factor 1 stays valid for Smooth Held Frames.

### Removed
- Depth picker entries the backend never implemented: the V3 `-tensorrt`/`-directml`/`-openvino` builds, the Giant checkpoints and `og_video_small_v2-tensorrt`. Saved selections and already-queued items move to the closest remaining model on the same accelerator.

### Fixed
- After Effects chain runs ignored Post-Resize: `output_scale` was only sent on the Premiere path, so the backend encoded at full resolution while the log claimed the scale.

## [2.9.6] - 2026-08-25

### Added
- `--depth_method limbo` (plus `limbo-mps`, `limbo-tensorrt`, `limbo-openvino`): Limbo-V1, an anime finetune of Depth Anything 3 small, dual-licensed CC BY-NC 4.0 with commercial use granted to TAS users; 239 fps at 1080p through TensorRT on a 3090. Its input resolution is baked into the model, so TAS picks the export matching the source aspect (504x280 widescreen, 504x378 for 4:3 and squarer), `--depth_quality` is forced to `low`, and `--depth_batch` to 1 on `limbo-tensorrt`.

### Fixed
- TensorRT engine builds no longer fail with `Could not find any implementation for node {ForeignNode[...]}` on models whose whole graph fuses into one Myelin region, which `adore` at 1080p did on some driver/GPU combinations. Every engine now builds with a 4 GiB workspace budget instead of 1 GiB, which was fractionally under what such a build needs; engines already on disk are unaffected and inference VRAM is unchanged.

### Removed
- 47 `--depth_method` choices were removed for licensing reasons, leaving `small_v2`, `og_small_v2`, `video_small_v2`, `og_video_small_v2` and the v3 family (20 in total). A removed method now exits 2 with the list of valid choices.

## TAS Adobe Edition
### New
- The Limbo depth models (`limbo`, `limbo-mps`, `limbo-tensorrt`, `limbo-openvino`) are selectable, and the depth picker gains an Apple Silicon section. macOS previously had no depth model to choose at all.

### Changed
- The default depth model is `small_v2-directml` instead of `distill_small_v2-directml`.

### Removed
- Depth models without a commercial licence: Depth Anything V2 Base, Large and Giant, Video Depth Anything Base and Large, and the whole Distill-Any-Depth family, `og_` builds included. The Apache-2.0 Small checkpoints and the full Depth Anything V3 line remain. Saved selections and already-queued items move to the closest surviving model on the same accelerator; OpenVINO is down to `small_v2-openvino`.

## [2.9.5] - 2026-08-16

> **Behaviour change:** an `*_nelux` `--encode_method` combined with `--bit_depth 16bit` or `--depth` now runs the equivalent plain encoder instead, with a warning — losing the in-process encoder's speed, gaining an output that matches what was asked for. `--output_scale` no longer triggers the swap (nelux 0.18.0 resizes encoder-side); only an installed nelux older than 0.18.0 still downgrades it.

### Added
- `--preview_port` (default 5000) picks the `--preview` server's port.
- For clips whose slowdown was already baked in before export (a precomp render full of duplicate runs), `--smooth_dedup --interpolate_factor 1` regenerates each duplicated slot as a true in-between at unchanged duration/fps; factor 1 is now pinned by tests as a supported path.
- 16 new in-process encoders: every `slow_*`, `*_animation*`, 10-bit, `vp9`, `prores`, `gif` and `lossless*` encode method now has a `*_nelux` twin (22 of 32, from 6). Each mirrors its FFmpeg twin's settings — verified within 0.1 dB PSNR on real frames, prores within 0.03% of the twin's size. `png`/`jpeg` (image sequences) and the QSV/AMF families stay FFmpeg-only.
- `--stabilize_method dut`: DUT deep unsupervised stabilization (RFDet keypoints + PWC-Net flow + learned mesh motion propagation and trajectory smoothing, MIT-licensed, vendored in `src/stabilize/dut/`), rendered as a per-region mesh warp at native resolution. On the 480-frame benchmark clip it cuts camera-path jitter 2.5-3.9x vs `classic` and keeps 87% of content in the worst frame vs 39%; CUDA only, ~19 fps e2e at 360p (24 fps analysis stage) vs classic's ~45.
- `--encode_method jpeg` writes a JPEG image sequence, mirroring `png`'s folder/pattern and audio handling, as full-range 4:4:4 mjpeg at best quality; 8-bit only, so `--bit_depth 16bit` warns and encodes 8-bit. A single PNG input with processing keeps an explicit `jpeg` choice (writes `.jpg`) instead of being forced to png.
- `tests/test_docsDrift.py` fails when a CLI flag or an `--encode_method` choice is missing from `PARAMETERS.MD`, when the docs name a flag the parser does not accept, or when an example uses a value outside a flag's `choices`.
- `tests/test_depthWriters.py` fails if a depth backend encodes with OpenCV instead of the shared writer.
- `tests/test_runOutcome.py` fails if a standalone capability stops reporting its own outcome (a structural check — it pins the wiring, not the runtime behaviour).

### Changed
- FFmpeg now comes from [TAS-FFMPEG](https://github.com/NevermindNilas/TAS-FFMPEG) — one pinned, SHA256-verified 8.1.2 build per platform — instead of BtbN's and johnvansickle's rolling builds, so which FFmpeg you get no longer depends on the day you first ran TAS. macOS still installs FFmpeg with Homebrew and stays unpinned.
- Directory batches now pick up `.m4v` (which `PARAMETERS.MD` already advertised) plus `.m2ts`, `.mts`, `.mpg`, `.mpeg`, `.m2v`, `.flv`, `.wmv` and `.ogv`, and name any media file they still skip instead of dropping it silently. A source in a container TAS cannot write (`.wmv`, `.flv`, ...) now produces an `.mp4` rather than an output the muxer rejects.
- `--interpolate_factor` below 1 is rejected at startup instead of producing a video 1/factor times longer than its audio; 0 and negatives are rejected instead of reaching the encoder as `-r 0.0`. Factor 1 is unchanged and still supported.
- `--smooth_dedup_max_span 0` now disables the cap, interpolating every duplicate run however long; previously values below 1 were clamped to 1. Negatives normalize to 0.
- `*_nelux` encoders honor `--output_scale` natively via nelux 0.18.0's encoder-side resize instead of downgrading to the FFmpeg twin; nelux pin bumped 0.16.0 → 0.18.0.
- `*_nelux` encoders now convert and tag colour like their FFmpeg twins: bt709 by default (byte-identical matrix; previously swscale's default bt470bg/601) and bt2020nc with the source's own transfer for a probed BT.2020 source.
- A `.webm` output no longer swaps `av1_nelux`/`nvenc_av1_nelux` for FFmpeg's `vp9`; webm-compatible `*_nelux` methods are kept, and an incompatible one downgrades to `vp9_nelux`, staying in-process.
- `frame-analytics` pin bumped 0.3.0 → 0.6.0; `ssim`/`mse` keep the same signatures and return bit-identical scores on CPU fp32 and CUDA fp16/fp32, so dedup and scene-cut thresholds are unchanged.
- `numpy` pin bumped 2.3.2 → 2.4.6, the version every backend profile already resolves to: `vmaf-torch` pulls in pandas 3.x, which needs `numpy>=2.3.3` on Python 3.14, so the core install's numpy was uninstalled and re-downloaded during every backend install.
- `README.md` documents TAS-Standalone as a shipped edition with install steps and a screenshot, instead of "coming soon".
- `PARAMETERS.MD` documents `--decode_method`, `--profile`, `--obj_detect_disable_annotations` and the six `*_nelux` encoders. Its debug section told you to run `--preset_list`, and two examples used `--bit_depth 10bit`; neither has ever been accepted.

### Removed
- `--custom_encoder` and its whole pipeline: the flag, the writer's custom-encoder command builder, and the parameter threaded through every standalone driver. Use `--encode_method` (54 encoders); passing the removed flag now fails at startup.
- `--precision`, which was never implemented and never read. `--half` is the real knob.
- `--depth_method og_distill_large_v2` and `og_distill_large_v2-mps`, which always crashed: a Distill-Any-Depth model built against a Depth-Anything-V2 checkpoint. Its architecture has no reference implementation, so `distill_large_v2` is the same model — use that.
- The `shufflespan` upscaler and its `-tensorrt`, `-directml`, `-openvino` and `-mps` variants. Use `span` or `shufflecugan` instead.

### Fixed
- Upgrading users kept whichever FFmpeg their first ever TAS run downloaded, because `ffmpeg_shared/` was only ever checked for existence. TAS now stamps the directory with the build it installed and replaces one whose stamp is missing or names a different build.
- Linux arm64 downloaded the x86_64 FFmpeg build; it now gets the arm64 one, and a platform with no pinned build says so instead of installing the wrong architecture.
- `--output_scale` was silently discarded by `--depth`, `--segment`, `--stabilize`, `--moblur` and `--obj_detect` — the full-resolution file was encoded while the log said the scale had been applied. Every writer now honours it.
- `--segment --interpolate` tagged the matte with the interpolated frame rate, so it played `--interpolate_factor` times too fast and drifted off its audio by half its length. Segment now stamps the source rate, like every other standalone driver.
- `--json` and `--preset` never applied argparse's `type=`, so `"interpolate_factor": "2"` died mid-run with `can't multiply sequence by non-int of type 'float'` and `{"interpolate": "false"}` silently turned interpolation on. Both are now coerced and rejected at startup with the option named, and an unknown key warns on the console with a suggestion.
- Every trimmed `--stabilize`/`--moblur`/`og_*_v2-openvino` render came back one frame short against full-length audio: the metadata floored the frame count while the decoder rounded each endpoint. Both now share one helper.
- An `--outpoint` shorter than half a frame was read as "no trim", re-encoding the whole file — or writing no frames at all when `--inpoint` was set. Such a range now yields exactly one frame.
- Two TAS runs at once could encode with each other's colour metadata (BT.2020 content tagged bt709 or the reverse), because the colour decision round-tripped through one `metadata.json` at a fixed install-dir path. It is now read in-process.
- An interrupted first GMFSS download disabled GMFSS permanently with `rife.pkl not found`, recoverable only by deleting `weights/gmfss` by hand. The guard now checks the checkpoints the loader opens, so a partial download self-heals.
- `--preview` printed a green URL that never answered when port 5000 was busy, or nothing at all on macOS where AirPlay Receiver owns it. The bind is now exclusive, an unpinned busy port falls back to a free one, and a real failure is reported in red.
- `--interpolate_method rife4.22-lite-ncnn --ensemble` 404'd on a zip that was never published; it now falls back to the non-ensemble model like the 4.22 and 4.21 arms. A weight missing from the model host is named instead of retried three times as a network blip.
- Cancelling a `*_nelux` render left a large file with no container header that no player could open. Ctrl-C now gives the in-process encoder a bounded moment to finalize.
- Every AE-panel render died at startup since the strict `--json` validation landed: the panel serializes its decode dropdown as `"decode_method": "CPU"`, which the case-sensitive choice check rejected. `--json` and `--preset` values now match choices case-insensitively and are normalized to the parser's casing.
- RIFE CUDA at `--interpolate_factor 1` produced wrong frames on head-bearing arches (rife4.25 family): the CUDA graph replays a frozen encoder-refresh branch at factors != 2, measured at 22 dB min divergence vs eager. Factor-1 runs on such arches now go eager; headless arches (rife4.6) keep the graph, verified bit-identical.
- A `*_nelux` encoder writing a `.mov` from a source with opus/vorbis audio died at header write for a 0-byte output (the MOV muxer accepts the codec at the compatibility check, then rejects the stream copy). Such runs now use the FFmpeg twin, which transcodes the audio to AAC.
- Every DirectML/OpenVINO RIFE 4.15-4.22 method crashed at ONNX export on UHD input (>1920x1080) with `UnboundLocalError: warpedImgs`: the UHD scale of 0.5 turns the scale list into [16, 8, 4, 2], so the final warp's `scale == 1` guard never ran. The guard is now `scale == scaleList[-1]`, matching the 4.25 family; the same latent guard in the TensorRT arches (masked by their hardcoded scale of 1.0) is fixed too.
- `--autoclip` with `pyscenedetect` (the default) detected nothing at the default sensitivity: `--autoclip_sens 50` mapped to `adaptive_threshold=50` on a scale whose usable range is ~0.5-6, missing even an artificial hard cut. Sensitivity 50 now lands on the detector's default of 3.0 (0 → 6.0, 100 → 0.5). Tuned values change meaning: the old behaviour at `--autoclip_sens 97` is now the default.
- `--autoclip` over a batch wrote every video's cuts to one fixed `autoclipresults.txt` in the install directory, keeping only the last video's results and ignoring `--output`. Each video now gets its own `<name>-Autoclip.txt` next to the other outputs; an explicit `--output cuts.txt` is honoured.
- VFR sources (screen captures, phone video, yt-dlp remuxes) were tagged with `r_frame_rate` while the decoder used the average rate, so the output played ~2.3x too fast against full-length audio. The average rate is now used, with a warning; CFR timing is unchanged.
- `--encode_method png` with an explicit `--output file.mp4` sprayed numbered frames into the parent directory and exited 1 claiming no output; the file's stem now becomes the sequence folder.
- `--encode_method gif` without an explicit `--output *.gif` always died with "Broken pipe": the output kept the input's container. It now resolves `.gif`.
- Two TAS runs downloading the same missing model crashed one of them with a Windows sharing violation on the commit rename. Staging is now per-process with an atomic commit, and a peer's finished download is reused.
- A busy `--ae` port was silently shared on Windows: the After Effects panel sat on its initial state forever with no diagnostic. The bind is now verified and a failure prints the port.
- `--preset` loaded values with no `choices` validation (the same hole `--json` had): a stale preset failed mid-run or silently changed the encoder. Values are validated at parse time and unknown keys are skipped with a warning.
- `--depth_method og_large_v3` and `--restore_method deepdeband-f` 404'd on every clean install; `depth_anything_v3_vitl_metric.safetensors` and `deepdeband_f.pth` are now published on TAS-Models-Host.
- Any BT.2020/HDR10 source failed its entire render. The colour filter asked zscale for `matrix=bt2020:norm=bt2020`, and neither token exists — the matrix constants are `2020_ncl`/`2020_cl` and there is no `norm` option — so FFmpeg rejected the filtergraph with "Undefined constant" for a 0-byte output. The arm now uses `matrix=bt2020nc`, tags the output with the source's own transfer so PQ, HLG and SDR BT.2020 each keep their curve, and works at 16-bit like the BT.709 arm instead of crushing to 8-bit 4:2:0 inside the filtergraph — a 16-bit ramp went from 220 distinct 10-bit codes, every one a multiple of 4, to a full ladder. A BT.2020 source carrying the matrix but no primaries is also detected now, where it used to be converted to BT.709.
- Image-sequence input was completely dead: the metadata probe rejected every `frames_%05d.png` pattern as a missing file, before anything opened it. `--input <folder of PNGs>` now works again.
- A `--json` config auto-enabled capabilities it had itself switched off. The After Effects panel serializes its whole form, so every capability's `*_method` arrives at its default — and each of those counted as "the user asked for this", turning on upscale, depth, segment, dedup and restore for a config that requested interpolation alone. An explicit `"upscale": false` also lost to its own sibling `"upscale_method"`. Both now hold.
- `--encode_method png` and `--autoclip` printed "Processing FAILED" and exited 1 on every successful run, and reported the render as failed inside After Effects. Both now exit 0; a genuinely empty sequence folder still fails.
- A `--depth` inference error was logged and then ignored: the run wrote a short file, exited 0 and told After Effects it succeeded. It now exits 1, and a frame loop that raises no longer hangs the run.
- A `--moblur` worker thread that died took its exception into a discarded future, so the run reported success; a failure in its setup hung the run instead of ending it; and a 0-byte output was still reported to After Effects as completed.
- A decode that died part-way through finished as a shorter "successful" video, on every capability. It now exits 1 — while a decoder error raised after the last frame still exits 0, because that output is complete.
- `--segment` and `--obj_detect` swallowed per-frame errors the same way, so a run that dropped every frame reported success.
- Errors raised outside `start()` — unreadable metadata, a model download out of retries, a validator exit — left the After Effects panel on the last progress string with the run already over. `--depth` never sent a terminal status at all. Every run now sends exactly one.
- `--output_scale` auto-enabled `--resize`, which applied `--resize_factor`'s default of 2 to the decode: `--upscale --output_scale 1280x720` on a 640x360 source ran the model over 1280x720 to 2560x1440 and then scaled back down. The model now sees 4x fewer pixels for the same output.
- `--depth` encoded through OpenCV with a hardcoded `mp4v` fourcc on 25 of the `--depth_method` choices — every `og_*` model and the whole `small_v3`/`base_v3`/`large_v3` family — discarding `--encode_method` and `--bit_depth`. They now use the same writer as every other backend, so `--bit_depth 16bit` gives a 10-bit depth map instead of an 8-bit one. Depth values are unchanged.
- `--depth` with a `*_nelux` `--encode_method` encoded with the container default instead of the requested encoder: a 1-second 360p depth clip came out 31 KB against 71 KB.
- `--encode_method *_nelux` silently ignored `--bit_depth 16bit` and `--output_scale`; `--output_scale 320x180` wrote a 1280x720 file.
- `--bit_depth 16bit` on `nvenc_h265`, `slow_nvenc_h265`, `nvenc_av1` and `slow_nvenc_av1` uploaded 8-bit `nv12` surfaces to the encoder, so 16-bit depth maps were written 8-bit. They now upload `p010le` and come out 10-bit.
- `--smooth_dedup` kept a whole widened gap in memory at once, so VRAM grew with the length of the held drawing: 5.1 GB after a 2-second 1080p hold, 10.9 GB after 12 seconds, against a flat 4.5 GB for plain `--interpolate`. `--smooth_dedup_max_span` never bounded it. Now flat at 4.4 GB, with byte-identical output.
- `--output` with a `.webm` extension kept the default `x264` because the encoder check read the *input* path: FFmpeg refused to write the header and left a 262-byte file that the run reported as a success. It now picks `vp9` from the output, as it always did when the input was already `.webm`.
- `--dedup_method flownets` and `vmaf-cuda` crashed at model init on macOS and CUDA-less Linux with an error that never named the flag. They now fall back like `--smooth_dedup` already did.
- `--dedup_method flownets` advanced its reference frame on duplicates, so a slow pan or fade was deleted frame by frame. On a 96-frame fade it kept 52 frames; it now keeps 68.
- `--interpolate <rife>-directml` set torch's global default dtype to float16 and never restored it, so in a batch run every later stage — including all of videos 2..N — allocated in fp16.
- `--depth_method og_distill_small_v2` and `og_distill_base_v2` resolved `og_small_v2`'s and `og_base_v2`'s weights, so they produced byte-identical output to those models under a name promising a different one. They now load the real Distill-Any-Depth checkpoints.
- An `.mp4`/`.m4v` output stream-copied text subtitles, so any source with a `subrip`/`ass` track — an ordinary anime MKV — aborted the mux at header-write and lost the whole render after the models had loaded. Those now transcode to `mov_text`, while a source whose subtitles the container already accepts (`mov_text`, `ttml`) is still copied. Extensions are matched case-insensitively, so `clip.MP4` is handled too.
- `--segment` pushed its RGBA frames through `yuva420p` before the `yuva444p10le` ProRes 4444 output, discarding half the chroma resolution and two bits ahead of a conversion that cannot recover either. On a 1-pixel chroma pattern the old chain measured 7.3 dB against the source, the new one 48.5 dB. On a real matte that is +0.8 dB of colour and 22% less error along the edges, against -1.6 dB of alpha and 1-3% more file size.
- `--json` configs are now checked against the CLI's `choices` lists. An invalid value fails immediately with the valid options instead of running metadata probing and then dying in the factory — the After Effects bridge sending `depth_method: small_v3-directml` produced `Unsupported depth_method ... no model wired up` eight seconds into the run.

## TAS Adobe Edition
### New
- **Smooth Held Frames**, a chain step for anime animated on twos and threes: pick the duplicate detector, the sensitivity and the longest held run to interpolate across, and get real motion where the drawings were held instead of multiplied duplicates. The CUDA detectors and FlowNetS need an NVIDIA GPU and a sponsor account.
- One-time $99 and $150 purchases are detected automatically, so lifetime access no longer depends on a hand-maintained allowlist. Lapsed monthly sponsors stay locked out.
- The AGPL/GPL components the panel downloads — TheAnimeScripter, nelux and FFmpeg — are disclosed in About, with the notices and full license texts shipped inside the ZXP. The old "License: MIT" entry was never accurate for the panel and is gone.
- Locale coverage broadened for German, Spanish, French, Hungarian, Romanian and Russian, with a parity suite that fails the build on further drift. Japanese remains the outlier.
- Persisted chain and settings blobs are migrated on load instead of being read as-is.

### Changed
- The AI security directive is gone from the shipped panel, along with the obfuscator hardening it justified. A red team found it produced no refusals — the gate is client-side, so there is no trust root behind it. Gating behaviour is unchanged (ADR 0001).
- ExtendScript calls are serialised through a single host gate, so overlapping bridge calls cannot interleave.
- Chain steps, the tool launcher and the queue/progress list moved out of the tab components they had grown inside.

### Fixed
- Packaged ZXPs shipped with the CEP remote-debugging ports open, offering a DevTools session on 8860/8861 with live panel state, entitlement responses and every network call. Package builds now blank the extension list; local and dev builds keep it.
- Model gating compared raw keys, so a key carrying stray whitespace or non-canonical casing — from a persisted preset, a restored queue item or a hand-edited settings blob — walked past the gate.
- Every external link opened twice inside Adobe, because the CEP opener returns `undefined` on success and the `window.open` fallback fired anyway.

## TAS-Standalone
### New
- **Stabilization method** in the Restore section, revealed by the Stabilize toggle: `classic` or the new `dut`. `dut` is CUDA only, so it is locked in the dropdown and refused at run start for accounts without a GPU entitlement, like every other CUDA method.
- The installer now presents the app's own EULA, and the third-party notices, the AGPL-3.0 and GPL-3.0 texts and generated npm and Python attribution roll-ups install next to the executable. Settings gained an "Open source licences" card pointing at all of it.

### Changed
- Tracks the 2.9.5 CLI surface exactly: `--encode_method` gains `jpeg` and the 16 new `*_nelux` twins (54 encoders), the **Custom encoder** field is gone along with `--custom_encoder`, the four `shufflespan-*` upscalers are gone, `.m4v` is offered in the file pickers, and **Smooth Held Frames**' longest-run setting accepts 0 for "no cap" instead of clamping to 1.
- Updating restages the engine, which is a ~91 MB download at 2.9.5, down from ~234 MB at 2.9.0 now that torch has left the base bundle. The multi-GB dependency set is kept and re-verified rather than re-downloaded.
- The titlebar reads its version from the build instead of a hardcoded string, which had it reading "v2.8.0" for the whole 2.9.0 line.

### Fixed
- Media probing preferred any `ffmpeg` on PATH over the pinned, GPL-configured build the backend ships and actually encodes with, so the Media tab and the poster frame could describe something other than what a render would produce. The bundled pair now wins, and both binaries must come from the same install rather than being mixed across builds.

## [2.9.0] - 2026-08-03
### Highlights

**Animation on twos and threes.** `--smooth_dedup` now works — real motion across held drawings, same length, audio kept.

**RIFE on NVIDIA was degraded.** Every `rife4.15`-and-up model reused stale data. Fixed; output matches the reference again.

**RIFE on DirectML is ~2x faster.** Part of the model ran on the CPU. AMD and Intel GPUs now run all of it.

**`--dynamic_scale` was worse than off.** It picked its quality backwards. Corrected, and 10% faster.

**Faster all round.** Dedup +33%, decode +12–21%, autoclip −24%, stabilize +33%, detection +10%. TensorRT rebuilds 24s to 3s.

**Broken output files.** Wrong trim range, empty 16-bit files, 8-bit output from 10-bit NVENC, repeated depth frames.

**Runs that lied or hung.** Failures reported success, some hung silently, and the non-NVIDIA fallback never fired.

**Also fixed.** `large_v3` depth 404'd on install, AnimeSR broke on odd resolutions, OpenVINO restore ran on CUDA.

**TAS-AdobeEdition.** Drive navigation in the Media Browser, ordered restore chains, and install failures that say what went wrong.

**TAS-Standalone.** New Windows desktop app, shipping with its own backend. Every setting, live progress, presets, themes.

**Updated.** TensorRT 11.2, PyTorch 2.13, Python 3.14.6. Engines rebuild once.

> **Behaviour change:** `--smooth_dedup` now disables `--dedup` and enables `--interpolate`. Presets with both give a full-length interpolation.
>
> **Removed:** `--offline`, and six depth choices that were never implemented.

---

### Added
- `--smooth_dedup` is now real dedup-aware interpolation, with `--smooth_dedup_method`, `--smooth_dedup_sens` and `--smooth_dedup_max_span`. Held drawings get interpolated motion at unchanged duration, with audio.
- `ty` static type checking in CI (pinned 0.0.63). It fails only on first-party names that do not exist.

### Changed
- An invalid `--<x>_method` now prints every valid choice, grouped by backend, instead of the first 10.
- Bundled Python 3.14.5 to 3.14.6, and the Linux/macOS standalone build tag to `20260728`.
- TensorRT `11.1.0.106` to `11.2.1.2` on Windows and Linux, fixing 11.1's memory regressions. Engines rebuild once on first run.
- TensorRT rebuilds reuse a timing cache keyed to your GPU and versions: `rife4.25` takes 2.8s instead of 24.0s.
- `--smooth_dedup` now disables `--dedup` and enables `--interpolate`, instead of meaning "dedup, but keep the audio".
- Interpolation drivers refresh the RIFE encoder once per pair, so `--interpolate_factor 3` and up no longer reuse the previous pair's features.
- `--dynamic_scale` keeps CUDA graphs instead of disabling them: +10.5% at 1080p `rife4.25`, identical output. Factor 2 only.
- `PARAMETERS.MD` model tables match `parser.py` again - MPS everywhere it exists, a backend matrix, and the models that were missing.
- PyTorch 2.13.0 and torchvision 0.28.0 across every `extra-requirements-*.txt`.
- `--stabilize` caches ORB features instead of recomputing them: +33% end-to-end, bit-identical.
- `--obj_detect` draws onto the RGB frame directly: +10% at 4K, bit-identical.
- Startup reads metadata with `nelux.probe()` instead of `ffprobe`, saving 20-250 ms. Needs `nelux>=0.15.1`.
- `--preview` samples the writer's own frames, so the encode command is identical with preview on or off, at no throughput cost.
- `--preview` works with the `*_nelux` encoders.
- `importRifeArch` lived as six copies; it is defined once now, so adding an arch is one edit.
- `README.md` and `PARAMETERS.MD` listed Rife Elexor as DirectML- and OpenVINO-capable when the CLI had no such choice. True as of this release.
- `test_frameWindow`'s DistilDRBA guard walks the AST instead of counting occurrences, so a new backend cannot fail it for the wrong reason.
- Second dead-code sweep, no behavior change (-877 lines): shared padding and timestep helpers, plus a dozen unreachable functions and registry arms.
- Dead-code cleanup, no behavior change: duplicate branches folded, repeated Adobe progress blocks extracted, and an accidental `encode_method in "png"` substring test corrected.

### Fixed
- Every `rife*-directml` model warped on the CPU. DirectML now exports at opset 16 and warps natively: 1.9-2.4x faster at 1080p.
- `--depth_method large_v3` 404'd on every clean install - the weights were mis-mapped. `og_large_v3` re-downloads once; `small_v3`/`base_v3` unchanged.
- A fractional `--interpolate_factor` never ran, and planned its frames one gap late. `2.5` now yields 296 frames from 119. Integer factors unchanged.
- The six `{small,base}_v3-{tensorrt,directml,openvino}` depth choices crashed on selection - those backends were never written. Removed until they exist; CUDA and MPS unaffected.
- Every `rife4.15`-and-up CUDA model interpolated against frozen encoder features, 28.6 dB off the reference. Now bit-identical. `rife4.6` was unaffected.
- `--dynamic_scale` picked its scale backwards, costing 0.39 dB against leaving it off. Corrected, it gains 0.48 dB; picks are now 0.5/1.0/2.0.
- `--dynamic_scale` scored the black padding at full resolution, once per inserted frame. It now scores the real image at 256px, once per pair.
- `--dynamic_scale` was silently ignored by TensorRT/DirectML/OpenVINO/NCNN, `gmfss`, `distildrba` and `rife_elexor`. Those combinations now say so and disable it.
- The CUDA-less fallback never fired for `--segment`'s default method or any `rife4.25` choice. Fixed; interpolation still prefers NCNN over DirectML.
- `--restore_method scunet-*` aborted under `--half`, which ships no fp16 file. That pass drops to full precision. `--half False` also loaded fp16 on DirectML/OpenVINO.
- `--segment` and `--obj_detect` reported success after a mid-run failure, and never told the After Effects panel the run had ended.
- `--bit_depth 16bit` produced a 0-byte output on every run. It now scales in fp32; 8-bit is unchanged.
- The bare `rife-tensorrt`, `rife-ncnn` and `rife-mps` aliases were all broken. They now resolve to their `rife4.22` equivalents.
- In a batch run, the first video without an audio track disabled audio for every video after it.
- The six `--restore_method *-openvino` choices ran on CUDA or died outright. They now use the class where OpenVINO actually lives.
- `animesr` was broken at every resolution not divisible by 4 on all three backends, and `animesr-mps` did not exist at all.
- DirectML upscale and DirectML/OpenVINO restore returned the live output buffer, which the next frame overwrote. Both now copy.
- `--moblur` rejected every `-mps` interpolation method, despite MPS motion blur being supported.
- A method with no backend class now raises a named error at startup, instead of failing as `NoneType is not callable` mid-run.
- Ctrl-C during startup died inside its own interrupt handler and exited 1 instead of 130.
- `--segment`, `--obj_detect` and `--stabilize` hung forever with no traceback when their frame loop raised. So did `--stabilize`'s analysis pass.
- `--inpoint`/`--outpoint` silently destroyed video on every pipeline - a 5s render came out 4s, or empty, with ffmpeg exiting 0. Trimming is correct now.
- `--segment_method anime-directml`/`anime-openvino`, `--obj_detect` and `--stabilize` muxed full-length audio against trimmed video.
- `--stabilize` reported success after a partial failure, and left the After Effects panel stuck on its progress string.
- `--autoclip --autoclip_method maxxvit-*` hung permanently if the decode thread raised.
- `--encode_method nvenc_h265_10bit` encoded 8-bit data while tagging the stream as 10-bit.
- The depth-quality clamp missed `-openvino` and ran before the CUDA fallback; `giant_v2-mps` escaped the no-half-precision guard.
- `--dedup_method vmaf` read `--dedup_sens` raw, so raising it made dedup less aggressive - inverted against every other method.
- CUDA image depth emitted byte-exact duplicates of the frame two positions earlier, at positions that moved run to run. 200/200 unique now.
- Output frame rate was quantized to two decimals, so `24000/1001` sources lost a frame or two off the tail.
- Upscaling crashed on input not divisible by 4 with RealCUGAN-family archs, on every backend. They now pad and crop; other archs stay bit-identical.
- `--preview` pinned a full CPU core whenever the page was open before the first preview frame existed, costing 45% throughput.
- `RifeDirectML` set the global default dtype to fp16 and never restored it, so later models silently came out half. Removed; output identical.
- DistilDRBA padded to the wrong multiple above 1080p, so `distildrba-lite` raised and `distildrba` emitted misaligned flow. 1080p and below unchanged.
- fp16 SSIM read frame pairs as more similar than they are: `--dedup` dropped 270 frames at fp16 against 252 at fp32. Both agree now.

### Performance
- The default `--autoclip` decodes through nelux: 5.77s to 4.40s on a 1708-frame 1080p clip (-24%). CFR inputs only, with a cv2 fallback.
- DirectML/OpenVINO/TensorRT upscale startup no longer opens a throwaway session to probe the model: 90-130 ms saved, and one `shufflecugan-tensorrt` crash fixed.
- `--stabilize` no longer builds SuperPoint or downloads its checkpoint - it always fell back to ORB anyway. Output is hash-identical, and offline machines work.
- `nelux` `0.15.1` to `0.16.0` skips motion-vector side data: +12% CPU decode at 1080p, +21% at 4K. Frames are bit-identical.
- SSIM and MSE come from `frame-analytics`: +33% on a 360p `--dedup` run, +25% on `--scenechange`, and +30% on 1080p `--dynamic_scale`.

### Removed
- `src/dedup/ssim.py`, the vendored SSIM module, superseded by `frame-analytics`.
- `--offline`: weights already download on demand the first time a method loads.

## TAS Adobe Edition
### New
- The About tab is merged into Account - one tab instead of two, and one fewer nav icon.
- Media Browser: a **This PC** view with mounted drive tiles on Windows and macOS, with drive-aware breadcrumbs.
- Restore chain models are an ordered chip list with friendly labels and apply-order badges.
- Discord Rich Presence now reaches existing installs, not only fresh ones. It still broadcasts no file, project or model names.

### Changed
- AutoCut: `encodeMethod` spelling is normalized alongside `encodeAlgorithm`.
- Removed ~1500 lines of dead code: legacy After Effects/Premiere utilities, unused hooks, helpers, and store selectors.
- TypeScript `5.9.3` to `7.0.2` (the native port, pinned exactly), with the build config aligned and `watch` typechecking like `build`.
- Queue config assembly now happens in one tested place, shared by preview, the Premiere chain, and `processItem`.
- A manual build-only ZIP workflow, so a build can reach a tester without publishing a public release.

### Fixed
- macOS: the dependency installer ran with an empty environment, which broke the `macos-mps` post-install step.
- The dependency installer died at 1 MB of output, surfacing as "Process exited with code null" over a half-populated runtime. The full transcript is logged now.
- Download and install failures name the cause - a proxy, a rate limit with its wait, a server outage, or a corporate filter page.
- Enqueuing a Premiere chain with restore enabled and no models selected threw a `TypeError`.
- macOS drive navigation: going up from a mounted volume stranded the user with no way back to This PC.
- The non-Windows root tile hard-coded "Macintosh HD"; it is derived from the platform now.
- Media Browser folder cards no longer scroll the panel underneath when activated with Space.
- Update-integrity gate: an empty manifest verified clean. Coverage is now required and derived from what is on disk.
- Integrity findings on the already-installed extension are logged rather than hard-failing - the updater is itself the recovery path.
- The updater's copy fallback degraded to a slow manual copy after one permission error, and could hit `EEXIST` midway.
- The Account tab rendered the credits sentence as a heading instead of the credits title.

## [2.8.0] - 2026-07-11
### Added
- Apple Silicon (MPS) backends for the image depth methods, picked with a `-mps` suffix: v2 `small`/`base`/`large`/`giant` (`small_v2-mps` ...), distill v2 (`distill_*_v2-mps`), og v2 (`og_*_v2-mps`), and v3 `small_v3-mps`, `base_v3-mps`, `large_v3-mps`, `og_large_v3-mps`. `--depth_batch N` works on them; the temporal `video_*` depth methods are unchanged.
- `--mask` now applies to `--interpolate`, not just `--moblur`. Protected pixels — HUDs, hardsubs, watermarks, logos — are restored from the source frame preceding each generated frame instead of being warped by RIFE/GMFSS optical flow. A shared `src/masking.py` (`ProtectionMask`) backs both features, applied at the sink both interpolation orders push into, so every backend is covered without touching a backend class. Overhead ~0.97 ms per generated frame at 1080p, exactly zero when `--mask` is unset.
- `--scenechange` (opt-in): a per-frame-pair detector holds the frame at hard cuts instead of letting RIFE morph across them. `--scenechange_method` selects the cheap `ssim`/`mse` detectors or the `maxxvit` classifier; `--scenechange_sens` sets the threshold. Output frame count is unchanged.
- `--depth_batch N` (default 1): batch N frames per forward for the CUDA and TensorRT image depth methods (v2, distill, `og_*_v2`, v3). Amortizes kernel-launch overhead where the GPU is launch-bound — `small_v2` fp16 at `--depth_quality low` goes 175.6 → 257.3 FPS at N=4 (RTX 3090), while `high` is already compute-bound and gains nothing. `N=1` matches the previous path exactly. Not applied to the temporal `video_*` methods or the DirectML/OpenVINO backends. TensorRT batching needs a dynamic-batch ONNX (re-exported ones are hosted on TAS-Models-Host).
- `--segment_batch N` (default 1): the same for anime segmentation. CUDA resizes into a fixed 1024-box so its gain is resolution-independent (24.2 → 26.7 FPS end-to-end at N=4); TensorRT runs at native resolution, so it wins only where launch-bound (93.8 → 147.1 FPS at 640×360, flat at 720p). Forced to 1 on DirectML/OpenVINO, where batching measured slower.
- `--depth_window {32,16,8,4}` (default 32): temporal-attention window for `video_small_v2`/`video_large_v2`. 16 trims the attended context for ~+14% end-to-end with no added flicker (SSIM 0.997 vs the full window); 8 and 4 trade fidelity for speed. CUDA-only.
- `--depth_method large_v3`: Depth Anything 3 Mono Large (ByteDance, Apache-2.0), alongside `small_v3` and `base_v3`. The metric variant remains `og_large_v3`.
- `--depth_method video_small_v2-tensorrt`: TensorRT backend for temporal Video Depth Anything. It re-runs the full 32-frame window for every output frame, so it is **slower** than the CUDA streaming path (11.9 vs 29.7 FPS on a 300-frame 640×360 clip). Kept as an option; `video_small_v2 --half` stays the recommended default. Also fixes the self-overlapping `copy_` that made this path write only its first frame.
- NCNN (Vulkan) RIFE restored on cp314: `--interpolate_method rife*-ncnn` runs on any Vulkan GPU with no CUDA/TensorRT dependency, on Windows, Linux, and macOS (Apple Silicon).
- macOS now installs FFmpeg for you: when none is found on `PATH` (or under `/opt/homebrew/bin`, `/usr/local/bin`, `/usr/bin`), TAS runs `brew install ffmpeg` on first run instead of failing with an instruction to do it yourself. Homebrew must already be installed; TAS will not install Homebrew itself, and says so if it is missing.

### Changed
- The macOS portable build no longer bundles FFmpeg. `bundle_macos_ffmpeg()` used to copy Homebrew's `ffmpeg`/`ffprobe` and their entire dylib closure into `ffmpeg_shared/`, which made every macOS release asset a redistribution of GPL binaries — without the accompanying licence texts or offer of corresponding source. TAS now ships no FFmpeg bytes on any platform: Windows and Linux already downloaded it at runtime, and macOS installs it through Homebrew on the user's machine. Because the macOS nelux wheel links FFmpeg's shared libraries at absolute Homebrew paths, a Homebrew FFmpeg is what nelux needs anyway.
- **Breaking:** `--moblur_mask` is renamed to `--mask` and moved out of the Motion Blur group into its own Masking group, since it is no longer motion-blur specific. Scripts and presets passing `--moblur_mask` must be updated.
- The frame loop's `currentFrame`/`nextFrame` read pair is now a bounded ring buffer, `FrameWindow` (`src/io/frameWindow.py`). Drivers that need neighbouring frames declare `temporalWindow = (past, future)` as a class attribute, and the pipeline sizes the ring to the widest demand among its active stages — the lookahead now travels with the driver that needs it instead of living in a hardcoded method-name check in `main.py` (see *Fixed*, below, for what that check cost). A pipeline with no temporal driver reads no frame ahead at all, holding one fewer decoded frame (~12 MB at 1080p fp16). Throughput is unchanged: 135.7 vs 133.8 FPS mean over 4 interleaved rounds (900-frame 640×360 `shufflecugan`, RTX 3090), inside run-to-run spread. Output is bit-exact for every configuration that was already correct — `animesr` (CUDA), `distildrba`, non-temporal upscalers, and their combinations with `--restore`, `--dedup`, `--scenechange`, and `--interpolate_first`.
- A driver's neighbour frame is now guaranteed to be in the same domain as the frame it neighbours, and to belong to the same shot. The window has an *entry* stage (dedup, then restore) that every frame passes through before it can serve as anyone's context, so a temporal upscaler or `distildrba` is handed a restored/upscaled neighbour rather than the raw decoded one it used to get. Downstream upscaling in the interpolate-last order is memoized per frame, so a frame read by two stages is still upscaled exactly once, in frame order (keeping AnimeSR's recurrence intact). And under `--scenechange`, `distildrba`'s future frame is withheld across a hard cut — previously it pulled a frame from the *next* shot as motion context for the last generated frame before the cut. On a 37-frame clip with one cut, exactly one output frame changes (the interpolated frame straddling the cut boundary); everything else is bit-identical. Frames that dedup drops never enter the window at all, so no restore work is spent on them and no driver ever sees a duplicate of the frame it already holds.
- Removed `BuildBuffer.peek()` and the `threading.Event` that existed only to serve it; nothing had called it since `distildrba` switched to being handed its next frame. The `--depth video_*`, `--depth *-directml`, `--segment`, and `--obj_detect` process loops each carried a copy-pasted one-frame lookahead that they never read, pinning an extra decoded frame for nothing; they now read one frame at a time.
- Video depth methods (`video_*`, `og_video_*`) encode through the standard `WriteBuffer` — honoring `--encode_method`, `--bit_depth`, and `--custom_encoder` — instead of a hardcoded 8-bit `cv2.VideoWriter`. Depth fidelity against a lossless reference rises from PSNR 44.8 / VMAF 90.8 to PSNR 53.5 / VMAF 95.0 at ~57% smaller files; end-to-end FPS is unchanged, since encode was never the bottleneck.
- Bumped TensorRT `10.16.1.11` → `11.1.0.106`, moving from the hosted cp314 wheels to NVIDIA's current PyPI metapackage. Imports go through a compatibility helper so both the traditional `tensorrt` module and the 11.1 `tensorrt_bindings` layout work.
- `--preview` no longer round-trips through a `preview.jpg` on disk. The writer's ffmpeg now emits the throttled preview as an mjpeg stream on its stdout; a drain thread parses it and pushes the latest JPEG into an in-memory `PreviewSink`, and the preview server hands it to the browser over a `multipart/x-mixed-replace` stream (`/stream`) instead of a 1 Hz `<img>` poll of a file (`/image` is kept as a one-shot fallback). No disk file is written or deleted, torn-frame reads are gone, and the browser is pushed every emitted frame rather than sampling one per second. End-to-end pipeline throughput is unchanged — 720p `--interpolate` runs 371 FPS with preview on vs 382 off (median of 2, RTX 3090), inside the off-runs' own spread. In an isolated 1080p harness the mjpeg pipe matches the old file path on ffmpeg CPU, ffmpeg RAM, and encoder throughput, costing ~0.17 extra host core (the drain thread) and ~4 MB. The `pipe:1` stream **must** be drained unconditionally or ffmpeg blocks on a full OS pipe buffer and back-pressures the encoder, so the drain thread runs whether or not a browser is attached. Nelux encoders still emit no preview.


### Performance
- `--dedup_method ssim` (the default) runs its fp32 SSIM on the GPU when CUDA is available instead of shipping every decoded frame back to the CPU for the 224×224 Gaussian convolutions. The CPU path saturated ~16 cores while the GPU sat at 9% utilization; end-to-end dedup goes 327.9 → 1070.4 FPS (median of 3, 720p, RTX 3090) with bit-identical output (same fp32 math, verified: zero decision flips across 3416 frames on two clips, max SSIM-score delta 2.4e-7, and byte-identical encoded output vs the CPU path). CPU-only machines keep the exact previous path.
- fp16 fast path for `video_small_v2`/`video_large_v2`: DINOv2 attention through `F.scaled_dot_product_attention`, LayerScale folded into the projections, and a cached pos-embed interpolation. **+51% model forward** and 1.69–1.93× end-to-end. fp32 output is unchanged (SDPA is fp16-gated, the folds are algebraically exact); `og_video_*` stays as the fp32 baseline. The temporal motion-module attention was deliberately left off SDPA — it measured −10%.
- The FFmpeg-subprocess `WriteBuffer` writes each frame's tensor to ffmpeg stdin via the buffer protocol instead of `.numpy().tobytes()`, removing one full-frame host copy per frame (~24 MB at 4K). Bytes are identical.
- Startup hardware detection no longer shells out to WMI; compute capability is read from NVML directly. Non-NVIDIA machines that previously hit the WMI fallback drop ~194 ms → ~0.1 ms. Backend selection is unchanged.
- `BuildBuffer.processFrameToTorch` normalizes the fresh CUDA tensor in place and drops the ad-hoc per-frame pin. The 640×360 `rife4.6` 2× benchmark improves ~890 → ~994 FPS in fp16; pixel output verified unchanged.
- RIFE CUDA skips refilling the timestep tensor when its value has not changed, trimming steady-state overhead for 2× interpolation (~1.66 → ~1.59 ms per fp16 call at 640×360).
- The `rife4.25`, `rife4.25-heavy`, and `rife4.25-lite` CUDA/MPS paths padded every frame to a multiple of 128. Their coarsest IFBlock runs at `scale_list[0] = 16` and its `conv0` downsamples 4x more, so a multiple of **64** is sufficient at `scale == 1` — 1080p was padded to 1152 rows instead of 1088, spending ~6% of every forward pass on 64 rows of black. The multiple is now derived from the arch and the scale actually in use. Model forward at 1080p fp16 goes 10.86 → 10.26 ms (`rife4.25`) and 17.26 → 16.27 ms (`rife4.25-heavy`); end-to-end 2x on a 300-frame 1080p clip goes 161.7 → 170.2 FPS and 106.3 → 113.2 FPS (min-of-9 interleaved A/B, RTX 3090). Quality improves slightly rather than regressing: on the 412 anime triplets of ATD-12K (`Japan_v2_*`, drop-middle, paired bootstrap over per-triplet differences) `rife4.25` gains +0.062 dB PSNR (95% CI [+0.033, +0.096]) and +0.00024 SSIM, `rife4.25-heavy` +0.053 dB (95% CI [+0.031, +0.079]) and +0.00022 SSIM — the padded black border was costing accuracy at the coarse scales, not buying any. The 128 remains in force where it is genuinely required: above 1080p (`scale = 0.5`) and under `--dynamic_scale`, which re-picks scale per frame down to 0.5 and needs `4 x 16 / 0.5 = 128`. The `8 / scale` arches (`rife4.6`, `rife4.22`, …) keep their existing 64: dropping them to their architectural floor of 32 changes nothing at 1080p (which pads to 1088 under both) and measured −0.038 dB on `rife4.22`.


### Fixed
- Interpolation combined with upscaling built its model at the wrong resolution in one of the two pipeline orders, and every RIFE/DistilDRBA/GMFSS backend sizes fixed I/O buffers (and, on CUDA, a captured graph) at construction — so the mismatch was not survivable. `initializeModels` passed the interpolation factory the *post-upscale* dimensions unconditionally, but only GMFSS used them; RIFE and DistilDRBA used the *source* dimensions. The result was two mirror-image failures: interpolate-last (`--interpolate_first False`) with RIFE or DistilDRBA fed the input-sized model upscaled frames and died in the buffer copy (the run then hung on the wedged encoder); interpolate-first (the default) with GMFSS fed the output-sized model source frames and hit GMFSS's own shape assertion. The interpolation model is now built at the resolution it will actually receive — source dimensions in interpolate-first order, post-upscale dimensions in interpolate-last order — resolved once in `initializeModels` and passed to every backend uniformly. Interpolate-first without upscale and all upscale-free paths are byte-for-byte unchanged (the resolution handed over is identical); the two broken combinations now produce correct full-resolution output.
- `distildrba` no longer silently bilinearly resamples its future frame (`I2`) to match the current one. That resize only ever fired when the two were in different domains — an upscaled current frame against a source-resolution neighbour — and it papered over the mismatch by feeding the model a blurred, wrong-scale motion cue. The window now supplies the neighbour in the current frame's own domain, so the sizes always agree; a mismatch is a wiring bug and raises instead of degrading the output quietly.
- AnimeSR got no future frame on three of its four backends. AnimeSR is a recurrent 3-frame architecture: it consumes the previous, current, and next frames. `main.py` handed it the next frame only behind `upscaleMethod == "animesr"`, an exact string match, so `animesr-tensorrt`, `animesr-directml`, and `animesr-openvino` (the last two share `AnimeSRDirectML`) always received `nextFrame=None` and each silently substituted the current frame for it — running the model with `next == curr` and no forward temporal context at all. The window is now declared on the backend class, so every AnimeSR backend gets it. Output on those three backends changes, and moves toward the CUDA path that was always correct: measured against `animesr` (CUDA) on a 37-frame 640×360 clip, mean absolute per-pixel difference falls 0.249 → 0.134 for TensorRT and 0.247 → 0.135 for DirectML, with max deviation 18 → 7 of 255. The residual is TensorRT/DirectML-vs-PyTorch numerics. CUDA `animesr` output is bit-identical to before.
- `--dynamic_scale` did nothing on the fp16 CUDA path — the only path it is documented to support. `rife_fast._FastIFNet` stored `self.dynamicScale` and never read it: its `scale_list` was computed once in `__init__` and `forward` just indexed it, so the per-frame scale was never re-picked. Every non-fast arch (`IFNet_rife4*.py`) honoured the flag, so `--dynamic_scale` worked in fp32 and silently no-opped in fp16, while `RifeCuda` still disabled CUDA-graph capture on its behalf — users paid the cost and got none of the effect. The fast arch now rebuilds `scale_list` from the per-pair scale exactly as the reference arches do, and its output matches a statically-configured coarse scale bit for bit. Interpolation without the flag is untouched (171.2 vs 170.2 FPS, 2x 1080p, within run-to-run noise) and still CUDA-graphed.
- `dynamicScale()` cached a single global SSIM module and bound it to the device **and dtype** of the first caller. Its gaussian window is a registered buffer, so any later call with a different dtype died with `RuntimeError: expected scalar type Half but found Float`. This was latent only because the flag never reached the fp16 path (above). The module is now cached per `(device, dtype)`.
- GMFSS ran only the first of RIFE 4.6's four IFNet blocks. `src/gmfss/model/IFNet_HDv3.py` was re-added in October 2024 without the refinement loop's `else:` branch, so `flow` was non-`None` after the first iteration and blocks 1–3 were never reached — the loop still spun four times, recomputing identical warps. Two later cleanups, each correct given the last, then deleted the unreachable blocks and filtered `rife.pkl` down to `block0.*` on load. Because `fusionnet_union.pkl` was trained against the full four-block output, the union GridNet had been fed an off-distribution hint (a coarse scale-8 flow) ever since. All four blocks run again, matching upstream GMFSS-Fortuna. Scored against held-out ground truth on 40 motion-selected 1080p triplets (scene cuts excluded): PSNR 30.19 → 30.62 dB, SSIM 0.94536 → 0.94629, and the RIFE hint itself 27.05 → 27.99 dB. Cost is +2.6 ms per generated frame (RTX 3090, 1080p fp16) — −1.2% end-to-end at 2×, −2.2% at 4×, −3.4% at 8× — because `reuse()` (GMFlow) dominates a pair at ~166 of 212 ms. The 2.4M restored parameters were already shipped in `rife.pkl` and discarded on load.
- A dying encoder deadlocked the whole run instead of failing it. When FFmpeg (or the Nelux encoder) exited during startup or mid-stream — e.g. `--segment` into an `.mp4`, whose container rejects the RGBA `prores_ks` stream — the writer thread returned, nobody consumed the frame queue, and the producer blocked forever on `put()` to a full queue; the process had to be killed by hand. Both write buffers now drain the queue until the producer's close-sentinel on early-exit paths, so such runs finish with a clean non-zero failure instead of hanging. Successful runs are untouched (the drain only arms when the sentinel was never consumed).
- TAS exited `0` on every failure, so no shell, batch script, or CI job could tell a finished render from a dead one. Two causes: `VideoProcessor.start()` stored frame-loop exceptions on `self.processingError` and returned normally, so the batch loop's `except` never fired; and ten validation paths called bare `sys.exit()`, which exits 0 — including "No processing methods specified" and "Invalid JSON format in config file". Error paths now exit `1`, informational exits (`--help`, `--list_methods`, `--list_presets`) stay `0`, and argparse keeps `2`. A failed video is counted and forces a non-zero exit; the batch summary reports `N succeeded, M failed` instead of counting failures as successes. `KeyboardInterrupt` keeps its `os._exit(130)`.
- The After Effects panel was told a failed render had **completed**. `setCompleted` ran after the `processingError` branch in `start()`, so the panel then looked for an output file the starved encoder never wrote — the mechanism behind the recurring "Output file not found after processing" reports (issues #269, #236, #231). Failed or 0-byte runs now emit `setFailed`. Benchmark runs, which write no output by design, are exempt.
- An applied `--preset` silently overwrote flags typed on the command line: `--preset myquality --upscale_method span` ran the preset's method instead. The preset stored `vars(args)` — every flag — and reapplied all of it with an unconditional `setattr`, before the set of explicitly-provided options was even known. Precedence is now explicit CLI flag > preset > default. Saving a new preset is unchanged.
- Silent CPU fallback is now visible. DirectML/OpenVINO fallback notices used `logging.info`, but the root logger has no `StreamHandler` and writes to `TAS-Log.log` only, so the console said nothing while users ate an unexplained ~30× slowdown. Those notices now use `logWarning`. A new `src/infra/providerCheck.py:warnIfProviderMissing()` also catches ONNX Runtime accepting a requested GPU provider and then placing every node on CPU. Observability only — provider lists, device placement, and dtype are unchanged, and the inference-time handlers warn once rather than per frame.
- `--depth_batch N` with `N > 1` hung forever whenever the frame count was not an exact multiple of `N` — i.e. on almost every real video. `BuildBuffer` queues exactly one `None` end-of-stream sentinel; the batch loop consumed it on the short final batch and then blocked on a `read()` that could never return. All four batched depth loops now terminate on a short read instead of an empty one. `N=1` was never affected, which is why 240-frame (`240 % 4 == 0`) validation missed it.
- Startup disables per-user Python site packages before importing runtime dependencies, keeping bundled TAS dependencies ahead of user-installed packages that would otherwise shadow the packaged environment.
- Backend logging writes to a stable `TAS-Log.log` in overwrite mode again instead of creating PID-suffixed files per launch, which let Adobe render sessions accumulate hundreds of stale logs.
- TensorRT upscale engine creation now logs GPU/driver/VRAM diagnostics, retries a failed dynamic build once with a static input profile to reduce build-time VRAM pressure, and raises a clear build failure instead of crashing later with `'NoneType' object has no attribute 'num_io_tensors'`.
- TensorRT builds no longer abort on legacy Windows code pages (e.g. cp1252): the box-draw input-shape log raised `UnicodeEncodeError` mid-build, was caught as an optimization-profile failure, and resurfaced as the same `NoneType` error. Console streams are reconfigured to UTF-8 in `logAndPrint`, and the cosmetic shape print can no longer abort a build.
- Metadata probing validates the configured `ffprobe` binary before startup probing, instead of checking `ffmpeg` and failing later with a less useful subprocess error.

## TAS Adobe Edition
### New
- Media Browser: **folder navigation**. Subfolders now appear as tiles in the grid — folders that contain media lead the grid with a highlighted open-folder icon, empty ones trail — with Back/Forward/Up buttons and Explorer-style shortcuts (Alt+Left / Alt+Right / Backspace). Replaces the old "Include subfolders" recursive-scan checkbox.
- Media Browser: **previews for any codec.** Videos CEP's Chromium can't decode natively (HEVC, AV1, exotic containers/audio) now play through a live ffmpeg fragmented-MP4 pipe with zero temp files — h264/vp9 sources remux without re-encoding, and seeking restarts the stream at the target time.
- Media Browser: **Windows shell thumbnails.** Grid thumbnails now come from the OS shell thumbnail cache (the same thumbnails Explorer shows) via one long-lived hidden PowerShell worker — a cache read takes ~10-30 ms and writes nothing to disk. ffmpeg stays as the fallback (and the only path off Windows).
- Media Browser: the preview is a **lightbox** (click-outside or Escape to close, fade in/out) instead of a modal dialog. The grid thumbnail crossfades into the first video frame, an Import button sits inside the preview, and volume is a hover flyout with a vertical slider.
- **Scene-cut aware interpolation**: a new *Scene-cut Aware* toggle in Interpolate Settings holds the frame at hard cuts instead of letting RIFE morph across them (the output frame count is unchanged). Pick the detector (SSIM/MSE, cheap and model-free, or the MaxxVit classifier) and the sensitivity. Sponsor-gated detectors fall back to the CPU `ssim` detector for free-tier users.
- **The protection mask now applies to interpolation, not only motion blur.** The mask-layer picker is available in Interpolate Settings: opaque pixels on the picked layer — HUDs, hardsubs, watermarks, logos — are restored from the source frame instead of being warped by optical flow.
- **NCNN (Vulkan) interpolation is back**: a new *ANY VULKAN CAPABLE GPU* group in the interpolation model picker exposes the RIFE NCNN models. They run on any Vulkan GPU with no CUDA/TensorRT dependency and are free for everyone. This also fixes the built-in "Instant 4K 60fps AMD/Intel" preset, which selected `rife4.22-ncnn` — a model the picker had no entry for.
- **Depth Anything V3** models (Small, Base, Large, and the metric OG Large on CUDA; Small/Base on TensorRT and DirectML) and the **fp16 fast-path video depth** models (`video_small_v2` / `video_large_v2`, 1.7–1.9× faster end-to-end than the OG video models) are now selectable in Depth Map Settings, along with the TensorRT video-depth backend.
- **Depth and Segmentation batch size**: process several frames per model forward where the GPU is launch-bound, at a proportional VRAM cost. The control is hidden on the backends where the backend forces batching off (DirectML/OpenVINO, and the video depth methods).
- **Depth temporal window**: choose the attention window (32/16/8/4 frames) for the fp16 CUDA video depth models. 16 is meaningfully faster with no added flicker.
- Keyframe Graph Editor: an animated **preview bead** rides the easing curve (X advances linearly in time, Y follows the eased value) so the curve's acceleration/deceleration is visible at a glance. Toggled from the toolbar; loops with a short hold, and never redraws through React (canvas-only).
- Keyframe Graph Editor: **Copy as code** popover exports the current curve as CSS `cubic-bezier()`, CSS `linear()` (sampled, so it also represents overshoot/bounce a single bezier can't), or GSAP `CustomEase` — and a paste field loads a `cubic-bezier(...)` / `a,b,c,d` string back into the editor.
- Keyframe Graph Editor: **Platform** preset pack with real Material, iOS, Fluent 2, and Android platform easing curves.
- Keyframe Graph Editor: **Read** now names the closest matching preset in the toast (e.g. `(≈ Cubic Out)`) and auto-orients the graph to the selected keyframes' direction — descending pairs (e.g. 100 → 0) draw the graph flipped so it visually descends like AE's value graph. Orientation is view-only (the applied bezier is unchanged) and only re-evaluated on Read, never mid-drag.

### Changed
- **Requires the matching backend release.** The backend renamed `--moblur_mask` to `--mask`; the panel now sends the mask under the new key, so an older backend will ignore it and log an unknown-option warning.
- Backend log tracking follows the backend's new per-PID log files (`TAS-Log-<pid>.log`): the panel watches the install folder and binds to the newest matching log instead of a fixed `TAS-Log.log` (which older backends still get for compatibility).
- macOS installs now use the single `macos-mps` dependency profile — the backend has no `macos-lite` — and dependency install runs one `--download_requirements` pass instead of two chained ones.
- The bundled Python interpreter is now resolved per platform (`python.exe` at the runtime root on Windows, `bin/python3` on macOS/Linux) instead of assuming a root-level binary; process cleanup also matches `python3`, and the managed-install cleanup recognizes the unix prefix layout (`bin`/`lib`/`share`, `run.sh`, `requirements.txt`).
- The download-size tile shows per-platform sizes (~45 MB on Windows, ~70 MB on macOS) instead of a stale ~35 MB.
- Media Browser: quick access is a compact chip row (pinned + recent) above the breadcrumbs instead of a separate card, and the type filter is a segmented icon toggle instead of a picker.
- Media Browser: the grid remembers each folder's scroll position and last scan across tab switches, keeps an in-memory LRU thumbnail cache, sizes itself from the measured viewport (no more scrollbar flash on tab switch), and debounces thumbnail batches so scrolling doesn't stutter. The "Generating previews" indicator floats over the grid instead of shifting the layout.
- Run Chain is now an accent-filled button and Generate Preview a secondary button (both were monochrome action buttons), and sponsor-gated picker sections say "(Sponsors only)" instead of a lock emoji.
- Removed the phantom `rife-ncnn` picker entry (the model doesn't exist in the backend); the NCNN auto-reset fallback is `rife4.22-ncnn`.
- Account section badges (sponsor status, owned tiers) use Spectrum Badge components, and the deprecated `cta` button variant migrated to `accent` throughout.
- The bottom progress footer takes generic percent/status/details props, shows a full-width indeterminate sweep when work has started but no progress data exists yet, and animates its expand/collapse.
- The panel body uses an overlay scrollbar so the navbar no longer shifts sideways when switching between scrolling and non-scrolling tabs; the dead pre-rewrite toast CSS is gone.
- Motion Blur and Interpolate now share one mask-layer picker and one stored selection, so a mask picked in either place applies to whichever of the two runs.
- Keyframe Graph Editor: removed the manual **Flip Y** toggle (toolbar button and `Shift+V`) in favor of the automatic Read-driven orientation above; also removed the now-unused toggle-binding customization row from the shortcuts dialog. The bezier text input and Read/Apply are unchanged.
- Panel-written debug logs now consolidate into a `tas-log` folder inside the TAS install directory (next to the backend `TAS-Log.log`) for easier debugging: the crash log (`tas-log/crash.log`) and the ExtendScript dead-frame dedup breadcrumb (`tas-log/dedup_debug.log`) no longer scatter into the OS temp folder. Both fall back to the temp folder when the install directory doesn't exist yet or the CEP Node bridge is unavailable (e.g. Vite browser dev).
- Read and Apply buttons in the Keyframe Graph Editor now share equal width.
- Consolidate duplicated version comparison into shared `versionCompare.ts`.
- Rename `clearCompleted` → `clearFinished` (removes completed + failed + cancelled).
- Performance (no behavior change): queue status counts and per-tick stats now compute in a single pass instead of several throwaway array allocations; the virtualized queue list uses a stable row renderer and `rowData` so react-window stops re-rendering all visible rows on every progress tick.
- Performance (no behavior change): the sponsor-status empty caps array is now module-scoped, restoring `ChainTab`'s `React.memo` (it was defeated by a new array identity every render, cascading through the chain callbacks).
- Performance (no behavior change): Media Browser sorting selects its comparator once instead of re-branching inside every comparison (~28% faster on large recursive listings, measured); Keyframe Graph Editor preset filtering merges its lists and lowercases the search query once per render; `QueueItemRow` is memoized with hoisted static styles.

### Fixed
- Cancelling the current queue item now marks it **cancelled** instead of **failed** — the kill's non-zero exit code was being read as a failure — and the rest of the queue continues.
- Media import failures now show the host's actual complaint: After Effects and Premiere return the first concrete failure reason (missing file, unsupported format, could not insert into the sequence) and the toast displays it instead of a generic "could not import".
- YouTube downloader: the URL field is a controlled input with a proper validation error message instead of shipping a placeholder URL as its default value, and the resolution dialog closes reliably (DialogContainer instead of a hidden-trigger hack).
- Keyframe Graph Editor preset tiles are keyboard-accessible (Enter/Space, focusable), and shortcut capture uses a real toggle button.
- **RIFE Ensemble and Dynamic Flow Scale were silently dropped from queued renders.** Both checkboxes were only wired into the direct chain command, never into the config the queue actually sends, so a queued job ran with neither. They now travel with the job. (The backend also fixed `--dynamic_scale` no-oping on the fp16 CUDA path, so the toggle now does something in both places.)
- Interpolating with a protection mask no longer bypasses the pre-render when "use layer in/out points" is on. The mask PNG is rendered in comp space, so processing source-dimension frames instead would misalign it against the input.
- "Open TAS folder" failures now show a red error toast instead of a green success toast (`generateToast` was passed `Positive` instead of `Negative`).
- "Open TAS folder" no longer throws `existsSync is not a function` when the CEP Node bridge is unavailable — `fs`/`child_process`/`os` members and an empty install path are now guarded, surfacing a clear message instead of the cryptic crash.
- Bit depth dropdown no longer falls back to "Select…" after applying a preset — default presets were saving `'8'` instead of `'8bit'`, which matched no picker key. Added store migrations to fix already-persisted values.
- `formatBytes` returns `"undefined"` for ≥1 TiB or negative values — extended unit array to PB, clamped index, guard negatives.
- `formatModelName` now handles embedded version tokens (`yolov9` → `YoloV9`); removed dead `.replace('V','V')` no-op.
- `extractBezierFromEase` no longer throws on empty ease arrays (returns `null`).
- "Clear Finished" now also removes **cancelled** items — cancelled is a terminal state (it stamps `completedAt`), but `clearFinished` filtered only completed + failed, so cancelled jobs lingered in the queue and had to be removed by hand.
- Invalid trim ranges now fail during runtime validation when `--outpoint` is nonzero and not greater than `--inpoint`; the FFmpeg writer also exits cleanly if no frames reach the output queue.

## [2.7.10] - 2026-06-25
### Changed
- Bumped `nelux` `0.12.7` → `0.12.9`. 0.12.9 rebuilds the Windows wheels against FFmpeg master headers/libs and delay-loads the actual FFmpeg DLL names found at build time, so the nelux import/decode path no longer breaks when TAS downloads a newer shared FFmpeg build (e.g. `avcodec-63`) than the `avcodec-62` ABI the 0.12.7 wheel was built against; the runtime DLL diagnostic helper mirrors the same fallback and no longer reports a missing `avcodec-63.dll` when the compatible `avcodec-62.dll` set is present.

### Fixed
- `--decode_method nvdec` silently hung or crashed on sources NVDEC cannot handle (e.g. After Effects prerender AVIs with `codec=rawvideo, pix_fmt=bgr24`). nelux's NVDEC path only decodes H.264/HEVC/VP9/AV1 with YUV pix_fmts (NV12/P010/P016/YUV444); a raw/RGB source has no cuvid decoder, so `nelux.VideoReader(decode_accelerator="nvdec")` deadlocked/failed opaquely at construction and the CPU fallback in `BuildBuffer.__call__` never fired (constructor hang, not raise). `main.py` now ffprobes the input codec + pix_fmt and, when NVDEC is requested but the source is incompatible, downgrades to CPU decode with a clear `logging.warning`. Also normalized `args.decode_method` to lowercase at the source so the AE-bridge JSON's uppercase `"NVDEC"` matches the cache-invalidation guard in `src/io/ffmpegSettings.py` (`decodeMethod == "nvdec"` → `.lower()`); argparse `choices=["cpu","nvdec"]` enforced lowercase only on the CLI path, not on `--json`.
- Pipeline (`main.py` `process()`) and motion-blur (`src/motionBlur.py` `_processFrames`) deadlocked the `ThreadPoolExecutor` when `processFrame` raised mid-run (CUDA OOM, TRT engine mismatch, corrupt frame, etc.). The `finally` only closed the write buffer, leaving the read-thread blocked on `put()` to a full `decodeBuffer` — so `ThreadPoolExecutor.__exit__` waited forever and only a `KeyboardInterrupt` (`os._exit(130)`) could escape. Both loops now drain `readBuffer.decodeBuffer` in a `finally` block so the decoder's blocking `put()` returns and the reader thread reaches its sentinel-enqueue; motion-blur's loop body is also wrapped in `try/finally` (the success-only `writeBuffer.close()` at the end was insufficient).
- `--interpolate_method rife*-tensorrt` with `--half` corrupted every later tensor in the process. `RifeTensorRT.handleModel` called `torch.set_default_dtype(torch.float16)` and never restored it, so any subsequent `torch.zeros`/`torch.tensor`/`torch.full` (dedup SSIM init, restore model load, depth normalizer, writeBuffer frame conversion, …) silently became fp16. The line was redundant — every tensor creation in the file already passes an explicit `dtype=` — and is now removed.
- Removed the dead `--demo` code path (`main.py` `elif self.demo:` + the `self.demo` attribute). The branch imported `src.neluxDemo`, whose source was deleted (only a stale `cp313` `.pyc` remained, un-loadable on cp314); argparse had no `--demo` flag either, so the branch was unreachable and would have raised `ModuleNotFoundError` if ever hit.
- After a per-frame exception the success-only stats block in `VideoProcessor.start()` still reported a misleading `Total Execution Time / FPS` and `Output Size: 0.0 MB` because `process()` swallowed the exception in its own `try/except` and returned normally. `process()` now records the error on `self.processingError` and `start()` emits a single `Processing FAILED after <s>: <error>` line instead, so failed runs no longer look like they succeeded with a nonsense FPS.
- The FFmpeg-subprocess writer (`src/io/ffmpegSettings.py` `WriteBuffer.__call__`) waited only `3s` for `ffmpeg` to drain + finalize in its `finally` block and logged a noisy `Cleanup error: Command [...] timed out after 3 seconds` warning whenever the encoder was still flushing — especially common when the worker had died early and the pipe was starved. Bumped to `30s`, switched the timeout branch to `kill()` + a DEBUG log, and kept the genuine-error branch at WARNING.
- Concurrent TAS workers (e.g. AE bridge rendering multiple precomps) all opened the same `TAS-Log.log` with `filemode="w"` and interleaved at the line level, making each run's init block + `Processed/Encoded N frames` appear twice in the merged view. The log file is now per-run as `TAS-Log-<pid>.log` (path in the new `cs.LOG_PATH`), so concurrent runs no longer truncate + pollute each other.

## TAS Adobe Edition
### New
- Added an optional **Patreon** entitlement provider alongside GitHub Sponsors — links a Patreon account via an OAuth authorization-code flow (emulating device flow) with KV-backed polling sessions, patron-status caching, and a shared entitlement JWT.

### Changed
- Reworked the sponsor account UI: replaced the GitHub-specific account section with a provider-agnostic `AccountSection`, added `patreonSponsorService`, and made the sponsor store/hooks provider-aware.

## [2.7.9] - 2026-06-20
### Fixed
- Windows startup could fail with Nelux reporting `PyTorch must be imported before Nelux.` even when startup had already prepared the FFmpeg DLL search path. `src/io/ffmpegSettings.py` now imports `torch` before `nelux`, which matches Nelux's required import order and fixes the controlling startup failure; the FFmpeg DLL registration remains centralized in the bootstrap path.

## [2.7.8] - 2026-06-17
### Added
- Progress bar: leading spinner that turns into a `✔` on completion.
- Progress bar: live output filesize + bitrate column on the main pipeline bar; exact final size logged after encode (`Output Size: 29.5 MB`).
- **`--moblur_method`** — pick the motion-blur interpolation model + backend: `rife4.6` / `rife4.25` (CUDA) and their `-tensorrt` / `-directml` variants. Default `rife4.25` (rife4.6 is faster). Previously motion blur reused `--interpolate_method`.
- Added `smosr` 2x upscale model ([umzi2/SMoSR](https://github.com/umzi2/SMoSR), MIT) across CUDA, MPS, TensorRT, DirectML, and OpenVINO backends. Special thanks to UMZI.

### Changed
- Adopted **ruff** as the repo formatter + linter with a blocking CI lint gate (`ruff check` rules `E,F,I,UP,B` + `ruff format --check`); config in `pyproject.toml`, workflow `.github/workflows/lint.yaml`. Vendored trees are excluded to stay diff-clean vs upstream (#355).
- Bumped `barflow` `0.4.0` → `0.4.1`.
- Frame-processing loops (main pipeline, depth, object detection, segment) now terminate on the decoder's end-of-stream sentinel instead of polling queue state every frame; main loop uses a one-frame lookahead instead of queue peeking (#329). Thanks @KRRT7.
- Bumped `nelux` `0.12.4` → `0.12.7`.

### Fixed
- `--interpolate_method rife4.16-lite` crashed at model download (`ValueError: Model rife4.16-lite not found.`) — the method was wired through the CLI, model init and the arch table but had no `modelsMap` weight mapping. Mapping added (`rife416_lite.pth` / NCNN zips); new registry drift-guard tests (`tests/test_registryDrift.py`) now enforce the choices ↔ registry ↔ `modelsMap` sync so this class of gap fails tests instead of crashing users.
- `--encode_method lossless_nvenc` silently produced an FFmpeg command with no `-c:v` (the encoder defaulted per container) — `matchEncoder` only had an arm for the unreachable name `lossless_nvenc_h264`. Both names now resolve to the NVENC lossless flags and count as NVENC for hwupload.
- The final decoded frame of an `--inpoint`/`--outpoint` segment was silently dropped when the metadata frame count rounded down; sentinel-driven loops now emit every decoded frame (#329).
- DirectML/OpenVINO interpolation produced duplicate frames at factors above 2 — the ONNX `timestep` input was bound once and never refreshed per inserted frame. Now rebound each frame (#339).
- CI test job failed at collection: the registry drift-guard tests import `downloadModels`, which pulled in `barflow` (absent from the minimal CI env) at module level via `progressBarLogic`. The progress-bar import is now lazy inside `downloadAndLog`, so registry-only consumers (`modelsList`/`modelsMap`) import clean.

### Performance
- **AnimeSR (`MSRSWVSR`) CUDA inference path ~+7% faster** (RTX 3090, fp16, 360/720/1080p; ~+5–6% fp32) at **bit-identical output**. Removed a model↔input memory-layout mismatch (`channels_last` inputs fed to an NCHW model) that burned ~18% of CUDA time on per-conv layout conversions; dropped the no-op `res_scale == 1` multiply and the 9 `+ 0` multi-scale adds per forward. Peak reserved VRAM unchanged.
- **Motion blur is faster on CUDA** — only the frames inside the shutter window are interpolated. ~1.5× faster at the default shutter 180, up to ~3× at shutter 90. Output is unchanged; TensorRT/DirectML and shutter 360 are unaffected.
- **Upscale cold start ~30% faster** (launch → first frame on the CUDA/PyTorch path, e.g. `shufflecugan`; measured ~3.5s → ~2.5s at 720p on an RTX 3090). Output is byte-identical and all backends are unaffected. Five independent startup wins:
  - Made the `torchvision` imports in the vendored spandrel `LaMa`/`RestoreFormer` arches lazy (moved to call-site). The eager architecture registry imported `torchvision` (which drags in `torch._dynamo`, ~1s) at every startup even though the upscale model in use almost never touches those arches (~−740ms).
  - Removed two dead `from sympy import true` / `from sympy import false` imports (accidental auto-imports, never referenced) in the `SPANPlus`/`sudo_SPANPlus` arches that pulled in `sympy` during the registry build (~−290ms).
  - Reduced the pre-CUDA-graph warmup in `UniversalPytorch` from 5 to 3 iterations — `cudnn.benchmark` is off so the algorithm is fixed and 3 warmups suffice to prepare cudnn kernels/workspace before capture; the captured graph (and thus output) is identical (~−100ms).
  - Made `cv2` lazy in `ffmpegSettings` (only the OpenCV decode fallback and single-image PNG writer use it) (~−13ms), and read the Windows CPU name from `PROCESSOR_IDENTIFIER` instead of `platform.processor()`'s WMI shell-out in `checkSpecs` (~−25ms).
- **RIFE interpolation is faster on CUDA (fp16) and TensorRT.** CUDA: block inputs are downsampled per-component and concatenated at block resolution, image+feature warps sharing a flow are fused into one `grid_sample`, the dead feature warp after the final block is skipped, and the final blend/grid math use fused kernels — +9–15% FPS across the RIFE 4.x family (rife4.25 @1080p: 78→93 fps), output within fp16 noise of before. TensorRT: every `ConvTranspose2d` is repacked at load into a math-identical `Conv2d`+`PixelShuffle` pair, which TRT compiles to much faster tactics — +3% (rife4.6) to +12–18% (rife4.25; @1080p 90→110 fps). Quality verified against fp32 references (PSNR/SSIM/VMAF within measurement floor). Existing `.engine` caches rebuild automatically on first use.

## TAS Adobe Edition
### New
- The TAS chain now runs end-to-end inside **Premiere Pro** (increment 1): select a clip and its source media (with in/out points) is sent to the AI backend, then the processed result is imported onto a new video track above the source, time-aligned. It routes through the normal queue, so you get the same socket progress and queue UI as the After Effects path. After Effects-only UI (such as effect/preset scanning) is hidden when running in Premiere.
- Added an **MPS** entry to the Accelerator Guide — Metal Performance Shaders acceleration for Apple Silicon (M-series) GPUs, Mac only.
- Added two one-time supporter tiers: **Lifetime Supporter** ($99) and **Founder Pass** ($150).

### Changed
- Rewrote the toast notification system as a self-contained, After Effects 2020 / Chromium-74-safe implementation, replacing `@react-spectrum/toast` (now removed as a dependency) while keeping the same behavior. Toasts now appear bottom-center, stack, collapse into a deck of cards when there are several, pause on hover/focus, and animate their collapse/expand.
- Faster downloads: progress updates are now throttled so socket reads are no longer starved by per-chunk UI re-renders, which previously collapsed download throughput. The stall watchdog still tracks every chunk.
- Dependency install progress now refreshes per downloaded package instead of freezing on the last collected one, with more robust package-name parsing.
- The navigation bar now shrinks fluidly with panel width (icons, labels, and separators scale continuously) instead of stepping at fixed breakpoints, and drops separators entirely on very narrow panels.
- Chain pipeline rows no longer show an em-dash placeholder when a row has no status text.
- Shortened the "Edge Detection Enhancement" settings label across all locales.

### Fixed
- Fixed sponsor-status persistence recursing infinitely instead of sealing and caching the verified status.
- Sponsor avatars that fail to load now fall back to the GitHub logo instead of showing a broken image.
- AutoCut startup cleanup no longer errors in non-CEP runtimes (e.g. Vite browser dev) where Node `path`/`os`/`fs` methods are unavailable.


## [2.7.7] - 2026-06-01
## TAS Adobe Edition
### New
- Added AutoCAS to the NVIDIA GPU restore models (Gauge5) — a universal sharpening model. CUDA/sponsor-gated.

### Changed
- Replaced the standalone Sharpen pipeline checkbox with the AutoCAS restore model. The old `sharpen`/`sharpen_sens` options are removed; sharpening is now applied by selecting the AutoCAS restore model.

### Fixed
- Depth/pre-render no longer hangs at "initializing" forever when the project's default After Effects Output Module is set to an audio-only or otherwise invalid template (e.g. a leftover "Untitled 1"). Pre-renders now force a video output module — Lossless, falling back to ProRes/QuickTime then H.264 — so the file always contains a video stream, and fail with a clear error (instead of hanging) if no video template exists or no output file is produced.


## [2.7.6] - 2026-05-31
### Removed
- `--sharpen` / `--sharpen_sens` and any refereces to it.

### Fixed
- `--segment` (and any `prores`/transparent `.mov` output) crashed at encode start when the source had opus/vorbis audio — `WriteBuffer` stream-copied the audio into MOV, which FFmpeg rejects (`opus only supported in MP4`). `.mov` outputs now transcode audio to `aac` and subtitles to `mov_text` (MP4/M4V stay on copy — they accept opus natively).


## [2.7.5] - 2026-05-30

### Added
- ArtCNN luma upscale backend ([Artoriuz/ArtCNN](https://github.com/Artoriuz/ArtCNN)). ArtCNN doublers upscale the luma (Y) channel only, so the RGB frame is split to BT.709 Y'CbCr, the model runs on Y, chroma is bicubic-upscaled, and the planes are recombined. 8 models × 3 backends (`-tensorrt`, `-directml`, `-openvino`): `artcnn_c4f16{,_dn,_ds}`, `artcnn_c4f32{,_dn,_ds}`, `artcnn_r8f64`, `artcnn_r16f96` (DN = denoise/soften, DS = denoise/sharpen; only the C-series ship those variants). Fixed 2x, fp16/fp32.
- `deepdeband-f` restore method ([RaymondLZhou/deepDeband](https://github.com/RaymondLZhou/deepDeband), ICIP 2022).
- `autocas` restore method — AMD FidelityFX Contrast Adaptive Sharpening (PyTorch port, [NevermindNilas/AutoCAS](https://github.com/NevermindNilas/AutoCAS)) with per-frame automatic strength detection. Deterministic filter: no weights, nothing to download. Runs on CUDA or CPU as a frame-tensor restore stage (blur stats computed in fp32, so fp16 input is safe) and is chainable with other `--restore_method` models. Vendored as `src/extraArches/cas.py`, wrapped by `AutoCAS` in `src/unifiedRestore.py`.
- NVIDIA Maxine Video Super Resolution (RTX VSR) upscale backend via `nvidia-vfx` Python binding. New `--upscale_method` values: `maxine-bicubic`, `maxine-low`, `maxine-medium`, `maxine-high`, `maxine-ultra`, plus `maxine-highbitrate_{low,medium,high,ultra}` tuned for clean high-bitrate source. Runs on RTX Tensor cores; bundled TensorRT engines, no model download. Supports `--upscale_factor` 2/3/4.
- NVIDIA Maxine same-size enhancement restore backend via `nvidia-vfx`. New `--restore_method` values: `maxine-denoise_{low,medium,high,ultra}` and `maxine-deblur_{low,medium,high,ultra}`. Chainable with other restore methods.
- Added `nvidia-vfx==0.1.0.1` to `extra-requirements-windows.txt` and `extra-requirements-linux.txt` (lite variants unchanged). First install pulls ~490 MB (bundled model weights).
- Added `THIRD_PARTY_NOTICES.md` covering NVIDIA Video Effects SDK attribution requirement (AI Product-Specific Terms §1.7.1).
- `NeluxWriteBuffer` (the `*_nelux` encode methods) now muxes audio + subtitle streams from the source via `nelux.VideoEncoder.add_passthrough` instead of dropping them — `*_nelux` output was previously silent and subtitle-less because the path never spawned FFmpeg for muxing. Streams are registered before the first `encode_frame` (when the container header is written), gated/rebased to the `--ss`/`--to` (`inpoint`/`outpoint`) window to match the decode-side video trim, and gated on the `cs.AUDIO` global like the FFmpeg `WriteBuffer`. `allow_transcode=True` (nelux ≥ 0.12.0; feature-detected, copy-only fallback on older builds) re-encodes streams the container can't stream-copy (e.g. AAC→WebM → opus/webvtt) instead of skipping them, mirroring the `WriteBuffer` WebM path. Verified end-to-end: mkv(h264+aac+subrip) → mkv carries all three streams, and a 0.5–1.5s trim produces a 1.0s clip with audio/subs packet-gated to the window (`src/utils/ffmpegSettings.py` `NeluxWriteBuffer._setupPassthrough`). No FFmpeg subprocess is spawned on the `*_nelux` path.

- 
### Fixed
- `--segment` (and any `prores`/transparent `.mov` output) crashed at encode start when the source had opus/vorbis audio — `WriteBuffer` stream-copied the audio into MOV, which FFmpeg rejects (`opus only supported in MP4`). `.mov` outputs now transcode audio to `aac` and subtitles to `mov_text` (MP4/M4V stay on copy — they accept opus natively).
- `x264_nelux`/`x265_nelux`/`av1_nelux` were CLI-accepted but silently fell back to `h264_nvenc` (codec map only had the `nvenc_*_nelux` entries); now mapped to software codecs.
- `*_nelux` encoders ignored quality/preset and ran at nelux's ~4 Mbps default; each now maps to a `(codec, preset, cq)` mirroring `matchEncoder` (`av1_nelux` was also mis-routed to the slow `libaom-av1`).
- `NeluxWriteBuffer` crashed on non-CUDA hosts (unconditional `CudaStream.synchronize()`); stream usage now guarded.
- `--preview` + a `*_nelux` encoder crashed (`NeluxWriteBuffer` had no `previewPath`); preview is now skipped on the nelux path.
- Frame-processing errors deadlocked the run — the writer stop sentinel was only sent on the success path; moved into a `finally` block.
- Decode fallback duplicated frames: a mid-stream nelux decode failure re-decoded from frame 0 without draining the buffer; fallback now skipped once any frame is emitted.
- Truncated model downloads are now verified against `content-length` and retried (widened retry exceptions).
- `mse`/`mse-cuda` dedup was broken: `np.resize` mangled the buffer and the comparison was inverted; switched to `F.interpolate` + corrected direction, and added the missing `DedupMSECuda` class.
- FlowNetS dedup never detected duplicates: compared the signed optical-flow mean instead of motion magnitude.
- `--depth_method` no longer offers unwired values (e.g. `large_v3`, `giant_v3`, `og_video_small_v2-tensorrt`) that ran no model; added a raising default arm.
- Motion blur now fails loudly on an unsupported `interpolate_method` instead of producing empty output.
- Bare `--output filename.mp4` (no directory) crashed on `os.makedirs("")`; now resolves to an absolute path.
- DirectML/OpenVINO upscale + restore CPU fallback was dead code (caught only `UnicodeDecodeError`); now catches real provider errors.
- NCNN upscale: hardcoded `\` path separators broke non-Windows, and output was cast to `uint8` without clamping; fixed both.
- DistilDRBA TensorRT timestep race: the fill ran on the default stream while the graph replayed on another; fill now on the replay stream.
- Upscale `--compile_mode max` compiled with the default mode instead of max-autotune.
- Model optimizer no longer silently replaces ReLU with LeakyReLU, which corrupted activations.
- After Effects bridge: a newly-connected client got a stale/empty progress snapshot and the final payload could drop under rate-limiting; now emits the latest relayed payload, and dropped the no-op `cancel` capability.
- AutoClip (PySceneDetect) wrote a spurious final "cut" at EOF; the trailing boundary is now dropped.
- OpenVINO depth models failed to load due to a double-dash folder name.
- Depth (`OGDepthV3Cuda`) enqueued two output frames for near-empty-mask inputs, desyncing output length.
- Encoding crashed when the metadata file was absent (preview / single-image paths).
- Video metadata read `ColorSpace`/`PixelFormat` from swapped ffprobe fields.
- WebM input forced to `vp9` even when an AV1 encoder was selected; `validateEncoder` allowlist now includes the av1 encoders.
- AV1 encoders now set `SVT_LOG` correctly (was an exact-match check).
- RGBA PNG passthrough crashed on write (`COLOR_RGB2BGR` on a 4-channel image).
- Output naming overhaul: collisions get a `-1`/`-2` suffix instead of overwriting, Windows image sequences are no longer double-counted, directory inputs process in sorted order, and URL/sequence inputs pick the correct extension.
- YouTube downloader always showed the title as "Unknown" (typo'd info-dict key).

### Changed
- Upgraded to Python 3.14 (3.14.5 bundled). Dependencies are now cp314-specific — existing installs require a fresh dependency install to stay compatible.
- Encode-side RGB→YUV colorspace conversion (`WriteBuffer._buildFilterList`, BT.709 path) moved from `zscale` (zimg) to swscale `scale`. zimg runs a float pipeline costing ~3x the CPU of swscale's SIMD-integer path; isolated 1280×720 conversion benchmark (1200 frames, no codec) measured zscale `utime+stime` 6.77s vs swscale 2.14s. Because swscale only dithers on a bit-depth reduction, the chain routes through a 16-bit working format (`scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv444p16le,setparams=…`) so the downstream `-pix_fmt`/hwupload reduction still error-diffusion-dithers to the target depth — banding matches zscale exactly (luma flat-run identical). `setparams` now stamps the full color metadata (`colorspace`+`color_primaries`+`color_trc`+`range=tv`); the old `zscale=matrix=709` only tagged the matrix. Verified across all 14 `D:\testVideos` sources (bt601, rgb24, yuv420/422/444 8/10/12-bit, prores422/4444, rawvideo) × both encode input depths × output pixfmts (`yuv420p`, `yuv420p10le`, `yuv444p10le`, `p010le`) × 8 resolutions (4K…66×66): matrix-identical (luma mean Δ ≤0.42 of one 8-bit code), black level bit-exact, no banding regression. Peak white differs by +0.8 code (235→235.8, valid limited-range super-white, not clipping) — intrinsic to swscale's full→limited endpoint scaling, not flag-tunable. **BT.2020 stays on `zscale`** (`norm=bt2020` transfer handling and the `bt2020nc` matrix have no swscale equivalent). No behavior change for SD/601 sources (still default to BT.709 as before), grayscale, or transparent paths (colorspace filter skipped for the latter two).
- After a CUDA-profile dependency install, trim the ~470 MB of TensorRT runtime libs (`nvinfer_10`, `nvinfer_plugin_10`, `nvonnxparser_10`) bundled in the `nvidia-vfx` wheel that the Maxine VideoSuperRes path never loads — VSR runs entirely on NGX (`nvVFXVideoSuperRes → nvngxruntime → nvcuda`), verified at runtime (upscale/denoise/deblur all succeed without them). Trims the locally installed package only (no modified artifact redistributed). `src/utils/dependencyHandler.py` `pruneMaxineUnusedLibs()`.
- Bumped PyTorch and TorchVision to 2.12.0+cu132 and 0.27.0+cu132.
- Bumped Nelux to '0.12.2' (adds `VideoEncoder.add_passthrough` audio/subtitle muxing used by `NeluxWriteBuffer`; 0.12.2 fixes the cu132 wheel — 0.12.0 was built against torch 2.11/cu130 and 0.12.1 vendored a conflicting `c10_cuda`, both failing to import on a torch 2.12+cu132 box).
- Startup: GPU detection (`isCudaInit.py`) now runs `nvidia-smi` at most once per process. `detectNVidiaGPU` and `detectGPUArchitecture` were each spawning their own `nvidia-smi` (`-L` and `--query-gpu` respectively), and both are called from multiple `createParser` phases — up to 3–4 spawns per startup. Both now share one `@lru_cache`'d `--query-gpu=name,compute_cap` query (presence + arch from a single call); WMI/PCI fallbacks for driverless NVIDIA cards are unchanged. Dropped the now-dead `runNvsmicheck` and the brittle `-L` name-substring heuristic. When `compute_cap` is unavailable (driver too old to report it, or `nvidia-smi` absent while WMI/PCI still detect the card), `detectGPUArchitecture` now assumes a modern (Turing+) arch instead of returning `unknown` and downgrading the install to the lite/DirectML dependency profile (`src/utils/isCudaInit.py`).
- Startup: removed the `ffmpeg -version` subprocess (`logFfmpegVersion`) that ran on every launch purely to log the version string — informational only, never consumed. Deleted the function and both call sites (`argumentsChecker._handleDependencies`, `getFFMPEG`), plus the now-unused `subprocess` import in `getFFMPEG.py`.
- RIFE CUDA interpolation (`RifeCuda`) now captures the per-frame model forward in a CUDA graph and replays it, removing eager per-kernel launch overhead. The forward read fixed buffers (`I0`/`I1`/`_timestep_buffer`) already, so only the forward is captured; it is replayed on `normStream` in the exact spot the eager call ran, leaving every existing stream synchronize / cross-op race guard (decode-buffer + upscale interaction) untouched. RTX 3090, rife4.6 fp16, isolated min-frame latency: 720p 5.12→4.61 ms (**+11%**, ~196→216 fps), 1080p 9.70→9.16 ms (**+6%**), no VRAM change. Output is bit-identical to the eager path — verified by allclose (max Δ 0.0) on 2x/4x/timestep configs at 720p+1080p, and by hash-identical end-to-end output across {cpu, nvdec} decode × {interp-only, interp+upscale} (nvdec+upscale deterministic over 3 runs). Capture is gated to non-`staticStep` & non-`dynamicScale`, with an init self-check (graph replay vs eager forward) and try/except → eager fallback for any arch where capture can't be verified (`src/unifiedInterpolate.py` `RifeCuda._setupCudaGraph`). Other backends/classes unchanged.
- Stabilizer ORB transform estimation (`VideoStabilize._estimateTransformORB`, the SuperPoint fallback path) now extracts matched keypoint coordinates via a single `cv2.KeyPoint_convert` + numpy fancy-index instead of per-match Python `.pt` list-comprehensions, and does the Lowe ratio test in one pass that also collects match distances (dropping two extra iterations over the match list). Bit-identical to the previous extraction — same points in the same order feed `cv2.estimateAffinePartial2D`, so RANSAC behavior is unchanged (verified: 0 mismatches over 39 real frame pairs). ~2.3x faster on the extraction itself; cProfile self-time of `_estimateTransformORB` dropped ~17% (0.215→0.178 s over 238 calls on a 720p 10s clip). This is the only host-side hot Python loop the per-frame profile surfaced — the standard upscale/interpolate/restore/motion-blur paths are GPU-bound (negligible Python self-time), so this only affects ORB-fallback stabilization (`src/stabilize/stabilize.py`).
- DepthAnythingV2 CUDA fp16 fast path: SDPA (gated to fp16/bf16, fp32 stays bit-exact), positional-embedding cache keyed by `(W, H, dtype)`, `nn.quantized.FloatFunctional` skip-add wrappers dropped from DPT fusion blocks (also applied to Depth Anything V3 DPT), LayerScale gamma folded into preceding `attn.proj` / `mlp.fc2|w3` weights at `load_state_dict` time, and decoder-side resize via `BuildBuffer(resize=True, …)` to skip post-decode `F.interpolate`. End-to-end TAS workflow on RTX 3090, 720p input (1268×714, `--depth_quality high`), 5s clip:

  | model | base FPS | fast FPS | gain | base VRAM (alloc/resv) | fast VRAM (alloc/resv) | PSNR Y | SSIM Y |
  |---|---|---|---|---|---|---|---|
  | small_v2 | 24.78 | 45.31 | +83% | 768/1122 MB | 559/782 MB | 45.97 dB | 0.9961 |
  | base_v2 | 11.92 | 22.25 | +87% | 1438/2032 MB | 904/1280 MB | 42.99 dB | 0.9962 |
  | large_v2 | 4.63 | 8.36 | +81% | 2237/3002 MB | 1749/2428 MB | 44.49 dB | 0.9966 |

- RIFE CUDA fp16 fast path: load-time weight repack (ResConv beta fold, ConvTranspose→Conv2d+PixelShuffle) + cached backwarp grid. Same `.pth`, fp32 untouched, output within fp16 noise (PSNR ≥74 dB). RTX 3090 1080p fp16 FPS:

  | method | base FPS | fast FPS | gain | base VRAM | fast VRAM |
  |---|---|---|---|---|---|
  | rife4.6 | 99.0 | 109.2 | +10.3% | 2.7 GB | 2.4 GB |
  | rife4.15-lite | 88.8 | 98.8 | +11.3% | 2.9 GB | 2.6 GB |
  | rife4.17 | 66.0 | 71.0 | +7.6% | 2.8 GB | 2.7 GB |
  | rife4.18 | 66.1 | 71.2 | +7.7% | 3.2 GB | 2.7 GB |
  | rife4.20 | 64.5 | 69.1 | +7.2% | 3.2 GB | 2.8 GB |
  | rife4.21 | 52.7 | 54.9 | +4.3% | 3.1 GB | 3.0 GB |
  | rife4.22 | 53.5 | 55.5 | +3.8% | 3.1 GB | 3.0 GB |
  | rife4.22-lite | 79.5 | 89.3 | +12.4% | 2.9 GB | 2.7 GB |
  | rife4.25 | 73.5 | 78.1 | +6.2% | 3.0 GB | 2.8 GB |
  | rife4.25-lite | 75.4 | 80.7 | +7.1% | 3.1 GB | 2.9 GB |
  | rife4.25-heavy | 53.3 | 56.1 | +5.3% | 3.4 GB | 3.1 GB |

- GMFSS CUDA fast path: dead IFBlocks dropped, scale-0 transformer hoisted bidir, splat/interp/backwarp batched, nn.PReLU swap, ResConv beta-fold, fp16 warp, + prebuilt native CUDA softsplat kernel (`_gmfss_softsplat_ext.pyd`, Turing→Blackwell+PTX). No end-user nvcc/toolkit required. RTX 3090, 1080p fp16, 2x, 3s clip:

  | metric | baseline | torch-only opts | + native kernel |
  |---|---|---|---|
  | FPS | 4.02 | 4.92 (+22.4%) | 5.12 (+27.3%) |
  | Peak VRAM | 4058 MB | 4402 MB | 4169 MB |

  Quality vs baseline: PSNR 51.4 dB avg / SSIM 0.9989 / VMAF 96.3 (fp16-noise tier).

### Removed
- Dead-code sweep (no behavior change). Removed orphaned depth-arch modules `dpt_v1.py`, `blocks_v1.py`, `dinov2_v3.py`, and the stray top-level `dpt_temporal.py` / `blocks.py` / `transform.py` (superseded by the `dpt_v2` / `og_dpt_v2` / `video_depth_anything` lineages). Removed unreferenced symbols: the never-dispatched `DedupMSSSIMCuda` class (and the now-orphaned `MS_SSIM` / `ms_ssim` in `dedup/ssim.py`) and `ATRCuda`; all unused `frameReset()` methods across upscale/restore; `objectDetection.drawBoxesTorch`; `stabilize._processStreamingFrames`; `downloadModels.downloadTensorRTRTX`; the unused `logAndPrint` helpers (`setVerbose`/`setQuiet`/`logDebug`/`blue`/`magenta`/`lightBlue`/`rainbow`/`bold`); dead `CudaChecker` members (`mpsAvailable`/`acceleratorAvailable`/`disableCudaOptimizations`/`deviceName`/`allDeviceNames`); and several write-only attrs / unused params (`useOpenCV`, `batchSize`, `channels_first`, `optimizationLevel`, `args.isNvidiaGPU`, `args.requirements_file`).

## TAS Adobe Edition
### New
- Added NVIDIA Maxine RTX VSR upscaling and Maxine denoise/deblur restore models.
- Added deepDeband F (CUDA) and Intel OpenVINO restore models.
- Added a "Show Legacy Models" setting to hide deprecated upscale models.
- Remove Dead Frames now runs natively in After Effects, with resolution divisor and preserve-length options.
- Added a feedback form link in the Socials section.
- Added x264 (NeLux) and x265 (NeLux) CPU encoders — up to 50% faster with lower CPU usage (Beta).
- Added a Lock View toggle to the Graph Editor — freezes pan/zoom (and reset-on-double-click) so the mouse wheel scrolls the panel instead.

### Changed
- Faster UI: memoized hot components to cut unnecessary re-renders.
- Removed the compact model family from the upscale picker; defaults now use `shufflecugan-directml`.
- Background Removal now defaults to the free Anime DirectML model (works on all GPUs) instead of the sponsor-only Anime Cuda.
- Graph Editor canvas now caps its height and stretches horizontally (After Effects-style), with sharper high-DPI rendering.
- Merged the Graph Editor's separate shortcuts and settings popovers into one dialog with Reference and Customize tabs.

### Fixed
- Discord Rich Presence toggle now actually disables Rich Presence.
- Fixed a WebSocket and heartbeat leak when a run was cancelled or errored without emitting a completion event.
- Fixed a log-watcher retry timer leak on process exit, error, or cancellation.
- Fixed ExtendScript calls breaking when an argument was `undefined`.
- Fixed Precompose placing layers at the wrong start time.
- Auto-clip (Premiere) now validates the clip and results file before running and always releases the file handle.
- Hardened the sponsor-login worker against open-redirect and token leakage (opaque-origin allowlist matching, https/cep-only redirects) and stopped internal error details from leaking in responses.

## [2.7.0] - 2026-05-10
### Fixed
- DirectML black frames due to IOBinding issues.

## [2.7.0] - 2026-05-10
### Added
- New encoding options, x264_nelux, x265_nelux and av1_nelux, which utilize the Nelux encoder for improved performance.
- `--moblur_shutter_angle` (degrees, default `180`): cinema-style shutter window. `360` = full smear, `90` = crisp, `0` = passthrough.
- `--moblur_no_linear_blend`: opt-out of gamma-correct blending (default on).
- `--moblur_mask`: transparent PNG to protect regions from motion blur. Paint opaque dark pixels on a transparent background — those areas stay sharp (HUD/text), transparent areas blur.
- `--autoclip_method` with selectable scene-cut backends: `pyscenedetect`, `maxxvit-directml`, `maxxvit-tensorrt`, and `transnetv2`.
- Added MaxxVit- and TransNetV2-based autoclip support.
- Added A VERY! experimental WIP MacOS build.

### Changed
- Up to `300ms` start up times improvements by optimizing imports and lazy loading certain modules.
- Up to `2x` performance improvements to `--resize`.
- Major motion blur quality overhaul: gamma-correct (linear-light) blending plus symmetric shutter window centered on each source frame. Trails no longer lag motion, highlights retain punch, shadows stay clean.
- `--moblur_factor` default `2` → `8`, `--moblur_strength` default `equal` → `gaussian_sym`.
- Reduced peak VRAM during model initialization by ~`22%` (measured on `--depth_method base_v2`: 1004 MiB → 788 MiB peak reserved).
- Reduced FFmpeg decode/encode buffer queues from `64` to `32` frames, halving frame queue VRAM (e.g. ~3 GB saved at 4K fp16) without throughput impact.
- Autoclip dispatch now routes to backend-specific implementations, and `--autoclip_sens` is remapped per backend so higher values consistently mean more aggressive cut detection.
- Nelux `VideoReader` reuse now accounts for resize targets and can perform decoder-side resize directly, avoiding redundant post-decode interpolation when `--resize` is enabled.
- Bumped nelux to `0.10.1` for improved stability and performance. Decoding is now significantly faster and more efficient, especially for H264, HEVC and AV1 content of any pixel format. Nearly all pixel formats are now supported with no fallback to OpenCV.
- Bumped openvino and onnxruntime-openvino to the latest release.
- Removed the Linux `torchcodec` runtime dependency from requirements and project metadata.
- Collapsed duplicate `*-directml` / `*-openvino` match arms in depth dispatch (`small_v2`, `og_*_v2`, `*_v3`).
- Extracted PNG passthrough flow in `main.py` into `_runPngPassthrough` to keep the batch loop readable.
- Added `*.log` to `.gitignore` to stop tracking transient log artifacts.
- Replaced ~25 hand-rolled `if-not-exists → downloadModels else cached-path` blocks across upscale/interpolate/restore/depth/segment/dedup with a single `resolveWeightPath` helper in `src/utils/downloadModels.py`.
- Removed unused `pyproject.toml` (build/runtime are driven by `requirements*.txt`; the file was stale metadata only). Updated `build.py`, `install.ps1`, `BUILD.md`, and `Build-macOS.yaml` accordingly.
- Narrowed macOS CI trigger paths to `build.py`, `requirements.txt`, and `extra-requirements-macos.txt` so unrelated source/doc commits no longer rebuild.
- Added `build_macos` job to `Build-All-Platforms.yaml` so release builds now publish a `TAS-<ver>-macOS-arm64.zip` asset alongside the Windows zip.

### Fixed
- Fixed openvino related issues.
- Fixed broken DirectML/OpenVINO provider check in `UnifiedRestoreDirectML` (operator-precedence bug made the CPU fallback unreachable).
- Fixed wrong attribute reference in `DepthCuda` compile error path (`self.interpolateMethod` → `self.depth_method`).
- Fixed double-dash folder names for ONNX restore weight resolution (`-directml`/`-openvino` suffixes are now replaced as a unit).
- Fixed mirrored `replace("directml"/"openvino", "-onnx")` folder-name bug in `UniversalDirectML` and `AnimeSRDirectML` (same root cause as the restore fix).

## TAS Adobe Edition
### Added
- A FULLY redesigned auto clip workflow with its own separate interface, clip selection support, fast and accurate selection, multiple new backends and more. ( UX inspiration from https://github.com/crptk/AMVerge )
- Added mask option, linear blend, and shutter angle options to the motion blur settings.
- Added new autoclip methods, MaxxVit- and TransNetV2-based.
- Read button to the graph editor to read the current graph from the backend and display it in the UI.
- Import / Export buttons to the graph editor to export and share your presets.
- Added a flip x/y axis toggle to the graph editor.
- A major redesign to the chain tab with checkboxes, clear indication of what models are being used and a more intuitive layout.
- Added a real time import to AE option to the graph editor, this allows you to apply the changes in real time.
  
### Changed
- The keyframe graph editor is now bound by the X axis of the canvas.
- Updated dependencies.
- Reworked the Youtube download workflow, it will now try its best to comply with after effects innate codec and container limitations.
- Shaved up to 3s on the yt-dlp fetch and download process by optimizing the logic and parallelizing certain operations.
- Major performance improvements in start-up times.
- Further security improvements to the GitHub Sponsors workflow.

### Fixed
- Fixed an issue where the graph editor would not properly read the current graph from the backend.
- Fixed an issue with av1 / vp9 and webm containers when downloading from youtube.
- Changed some delinking related parameters in the Github Sponsors workflow to be less strict and more effective. Less false positives and less deconnection issues. 
 
## [2.6.0] - 2026-04-13
### Added
- Added `adore` 2x upscaler (shufflecugan architecture). Available across CUDA and TensorRT.
- Added motion blur support (`--moblur`). Supports `equal`, `gaussian_sym`, `pyramid`, `ascending`, and `descending` weighting using `--moblur_strength`, plus `--moblur_factor`. Works with all RIFE/GMFSS interpolation backends and includes automatic scene cut detection.
- Terminal window/tab title now updates during processing to `★ Processing - <video name> [current/total]`, making batch progress visible at a glance from the taskbar.
- Added new upscaling methods: `adore` (shufflecugan architecture) with TensorRT and Cuda support.
- Major reworks for the dependency handler including --download_requirements which now allows for 2 variables `--windows-cuda` and `--windows-lite` to further specify the dependencies to be downloaded for windows users.
- Added a brand new progress bar with better performance and better visuals. Named `barflow`, this is a custom progress bar library that I've developed for TAS and will be open sourced in the future.

### Changed
- Reverted dependency handling back to pip-based requirements files for runtime installs, the portable build, and the Windows installer.
- Upgraded Pytorch to 2.11.0.
- Upgraded Torchvision to 0.26.0.
- Upgraded TensorRT to 10.16.0
- Upgraded Nelux to 0.8.10
- Improved `--help` / `--version` startup performance by ~57% (326ms → 141ms avg)
- Replaced the `colored` library with native ANSI escape codes for further improvements to startup time and reduced dependencies.
- Completely removed rich from the codebase.

### Fixed
- Color formatting related issues when encoding BT709 + RGB24.
- Fixed Error [22] - FFMPEG errors caused by certain memory allocations + mem cuda pinned issues.
- Fixed Error [32] - FFMPEG can't write to output file due to permission issues or non existing folder. ( in some cases, TAS-AdobeEdition fails to create the folder/s )
- Fixed `og_small_base_v2`.
  
## Adobe Edition
### Added
- Graph Editor is now out of BETA.
- Added Adore Cuda and Adore TensorRT
- Added a Legacy models toggle in the settings tab to show or hide superseeded models.
- Remove dead frames now properly supports multiple layers at once.

### Changed
- Rewrote the Graph Editor from the ground up for better performance, stability and usability.
- Rewrote the About Page to be more informative and better looking.
- Rewrote the Queue Tab to be more informative and better looking.
- Minor UI adjustments.
- Up to 37% performance improvements for Remove Dead Frames.
- Updated all the dependencies.
- Further improvements to the GitHub Sponsors workflow and Security.

### Fixed
- Fixed many translations and broken UI elements.
- Fixed many contextual helpers looking weird due to the the new language system implemented.

## [2.5.10] - 2026-03-16
### Added
- Added a Windows PowerShell one-line installer (`iwr -useb https://raw.githubusercontent.com/NevermindNilas/TheAnimeScripter/main/install.ps1 | iex`) that installs in the current directory and supports optional PATH registration.
- Added `tas` and `theanimescripter` command aliases for CLI usage (`--help`, etc.) after install.
- Reworked dependency management and the build process, expect some issues here and there but it should be mostly smooth sailing.
- Added "Depth Anything V3" support with commands `og_large_v3` ( WIP ).

### Changed
- PNG output support will now be handled by pillow / opencv instead of ffmpeg, this should result in better performance and better output quality at a significantly faster speed. ( from 7s execution time down to 3s )

### Fixed
- Fixed an issue where the dependency handler would not properly handle certain edge cases when installing or uninstalling dependencies.
- Fixed an issue where the dependency handler would faulty trigger a dependency installation / check due to a false positive.
- (NELUX FIX) Fixed an issue where NVDEC caused Cuda Race conditions when the consumer was also utilizing the frames/tensors for pre-processing the frames.
- (NELUX FIX) Fixed an issue where OpenCV returned frames caused stuttering / freezing of the first X initial frames due to frame queing issues.

### Known issues
- NVENC Nelux encoders can have some stuttering / freezing in the first few frames due to the way the frames are queued and processed, this is a known issue that I'm actively working on fixing. ( Cuda Race condition, nelux needs to bep patched )
- The new dependency handler is still a work in progress and may have some edge cases that are not properly handled, if you encounter any issues with dependencies, please report them to me so I can fix them.

## Adobe Edition
### Added
- New depth Method, "OG DA3 V3 Large Cuda".

### Changed
- Minor UI adjustments.
- Minor Performance improvements.
- Tweaks to a few translations.

### Fixed
- Fixed an issue where the UI would faulty display a red box around Video Stabilization.
- Fixed a regression in the queue handler, mostly related to the progress bar not updating properly.

## [2.5.9] - 2026-02-22
### Added
- A progress status for tensorrt engine generation.
- PNG input support.
- Added Video Stabilization support with command "--stabilize". ( WIP )
- Added CUDA upscaling support for `figsr`. ( special thanks to UMZI for this model )

### Changed
- Replaced Torchcodec with OpenCV as a fallback decoder.
- Replaced Video Depth Anything OpenCV decoding with Celux for better performance and better output quality.
- Replaced cv2 based decoding to nelux based for yolov9-directml and yolov9-tensorrt for better performance for the same output quality.
- Bumped python to 3.13.12
- Improved the AEComms bridge between TAS and Adobe for better performance.

### Fixed
- Fixed unintended removal of spandrel.

## TAS Adobe Edition
### Added
- A new PREVIEW system to the chain tab which allows you to preview the output(s) before committing to the render.

### Changed
- Minor UI tweaks.

### Fixed
- About 250% less API calls to GitHub and Cloudflare to check for updates and sponsors status.
- Fixed frequent expiration of GitHub Sponsors status due to rate limits and other issues.  

## [2.5.8] - 2026-02-15
### New
- Added support for Video Depth Anything V2 models with commands: "og_video_small_v2", "og_video_base_v2" and "og_video_large_v2".
- Added support for Dehalo with commands: "dehalo", "dehalo-tensorrt", "dehalo-directml", "dehalo-openvino".
- Added DirectML and OpenVino support for ShuffleCugan, Fallin Soft and Fallin Strong.
- Added experimental nvenc support for encoding through nelux ( rebranded celux ), use commands: "nvenc_h264_nelux", "nvenc_hevc_nelux" & "nvenc_av1_nelux" ( WIP ).
- Added support for "yolov9_large-tensorrt" ( WIP )
- A new argument interpreter with better error handling and more flexibility.
- The github workflow will now auto add the changelogs to the release description when a new release is created.
  
### Changed
- Reverted to Pytorch 2.9.1 to fix some stability issues with certain systems.
- Updated some dependencies to their latest versions.
- Turned TAS into a fully portable aplication, all dependnecies are now included in the TAS-Portable folder and there is no more need for scaterring dependencies around the system.

### Fixed
- Certain users experienced instant crashes with Pytorch 2.10, for now I have reverted back to torch 2.9.1.

### Removed
- N/A

### Adobe Edition
#### New
- Added DeHalo -CUDA / -TensorRT / -DirectML / -OpenVino support
- Added ShuffleCugan, Fallin Soft and Fallin Strong -DirectML / -OpenVino support
- Added preview image support into the queue tab.
- Added Dark and Light mode support to the UI ( the light mode is take it or leave it :D )
- Added support for turning off discord rich presence.
- Added support for dynamic download and storage of the backend, the user can now choose where to store the backend.
- In the quick presets section, added a export and import feature to share presets with other users and or store them for later use.

#### Changed
- Major performance improvements.
- Few UI Tweaks to clean up space and improve organization.
- Minute changes to graph editor
- Increased security and privacy of the GitHub Sponsors workflow.
- Further security improvements.
- Updated some dependencies to their latest versions.
- UI improvements for the about page.
- Added a "New" tag for newly added models.
- Added a "Experimetntal" tag for experimental models / features.
- 
#### Fixed
- Fixed --sharpen not being parsed to the backend.
- Fixed --slow-mo not being parsed to the backend.
- Fixed a memory leak in the graph editor.
  
#### Removed
- Bloat from the graph editor UI.
- NCNN mentions from the UI.

## [2.5.7] - 2026-01-22
### New
- Added Torchcodec as a fallback decoder in case if celux fails to decode certain formats.
- Added DirectML and OpenVino support for Rife.
### Changed
- More progress updates will be present in the Adobe Edition progress bar.
- Surpressed many of the unnecessary logs.
- Bumped Pytorch to 2.10.0
- Bumped Celux to 0.8.5

### Fixed
- https://github.com/NevermindNilas/TheAnimeScripter/issues/238

### Removed
- Deprecated NCNN backends. 

### Adobe Edition
#### New
- Added AUTO updating capabilities to TAS-AdobeEdition ( so long as it has access to the preset folder )
- Added DirectML and OpenVino support for Rife.
- Added tab switch transitions.

#### Changed
- More info in the queue tab.
- Added more async and promise operations over the place for better performance and less UI blocking.

#### Fixed
- Potential fix for: https://github.com/NevermindNilas/TheAnimeScripter/issues/242

#### Removed
- All NCNN related code.
- Small or Large UI modes, the default will remain as is.
- Lossless or Quicktime Presets, Quicktime is now the default.

## [2.5.6] - 2026-01-17
### New
- Increased ENCODING performance by up to 10% for most CPU workloads and by UP to 20% for NVIDIA NVENC workloads.

SUC-TensorRT, 1080p, 3090

Before optimizations: ~70 FPS with NVENC
After memoryview: ~86 FPS
After hwupload_cuda: ~97 FPS

- Added new upscale methods, "gauss", "gauss-tensorrt", "gauss-directml", "gauss-openvino".
- Added new flag, `--decode_method` with options "CPU" and "NVDEC", this is a work in progress for the Celux project that I've taken over recently but performances are already better than the default. This is a WIP and quality and performance are still being actively improved.

Rife 4.6-TensorRT, 1080p, 3090, default encoding ( x264 vfast ).

Benchmark / Baseline: ~320 FPS
CPU Decode: ~250 FPS
NVENC Decode: ~315 FPS

### Changed
- Slight tweaks to the decoding and encoding pipelines.
- Improved the performance of .peek() and .get() methods
- Major improvements to AnimeSR performance.
- Bumped onnx to 1.20.1
- Up to 33% improvements to start-up times.
- Fixed PNG output related code.
- Better logging.
- Switched from using fully enclosed ffmpeg to shared ffmpeg binaries to work with Celux.

### Fixed
- Fixed a bug where if the default `_method` was used, it will not be picked up as an active option.

### Removed
- SceneChange detection from the main codebase, it will be reintroduced in the future with better performance and accuracy, stay tuned!

---

### Adobe Edition
#### New
- Added a very requested feature, PNG output support!
- Added tweaking opportunities to remove dead frames.
- A brand new navbar with smaller footprint, better animations and a more modern look, compatible with AE2020+. 
- Account information will now use your own GITHUB profile picture.
- Added NVDec based decoding methods ( WIP )

#### Changed
- Minor performance improvements to remove dead frames.
- Resize Input will now happen inside After Effects to lower overall processing time.
- Removed the control points from the keyframe graph editor.
- Removed Deduplication from the chain tab and replaced it with remove dead frames.

#### Fixed
- Potential fix for Global shortcuts not working on some systems.
- Fixed duplicated upscale text description in quick presets.
- Fixed an issue where the keyframes graph editor would go blank when resizing
- Partially fixed an issue where the UI froze when switchign to the keyframe graph editor.

## [2.5.5] - 2026-01-07
### New
- Added `socket-io` comms to the backend facilitating the development of the Adobe Edition.
- Added a `CPU` fallback for all DirectML / OpenVino accelerators.
- Added new Segment ( Background removal ) options, namely `anime-directml` and `anime-openvino`.

### Changed
- Changed the way the commands get parsed to the backend, you are no longer required to use `--upscale --upscale_method`, you can simply use `--upscale_method` ( the same applies to other options, like --interpolate or --depth )

### Fixed
- N/A

### Removed
- Flask

---

## Adobe Edition
### New
- Added a full `socket-io` comms system to the frontend, lowering overhead and improving performance.
- Added a new Sponsor Tab to the UI.
- Added support for DirectML and OpenVino accelerated Segmentation.
- Merged logs tab into a queue element log for each time you run a job.

### Changed
- Json related logic has been heavily reworked.
- Improved security and UX of the GitHub Sponsors workflow.

### Fixed
- Fixed an issue where Github Sponsors would run into a bad credentials error.
- Fixed an issue where YT-DLP was not working.
- Fixed some spacing related issues.
- Fixed some inconsistencies in the Picker sections where certain elements would not be displayed.

### Removed
- The Logs tab.

## [2.5.4] - 2026-01-03
### New
- Added `OpenVino` accelerator to the backend through onnxruntime ( highly experimental and only tested so far on my iGPU )
- Added `distildrba-tensorrt` interpolate method.

### Changed
- Bumped numpy 2.2.4 -> 2.2.6 and moved it to one of the default requirements.
- Slight rework to the directml backend

### Fixed
- N/A

---

## Adobe Edition
### New
- Added Discord Rich Presence support.
- Added new OpenVino Accelerators ( free for now )
- Added DistillDrba-Tensorrt interpolation method
- A brand new Youtube DL handler using ytdlp-nodejs, with both Video and Audio download support.

### Changed
- Better OAuth workflow handling incl. improved security.

### Fixed
- Fixed issues related to Youtube Downloading.


## [2.5.3] - 2025-12-26
### New
- Added new restore methods, based on anime4k, `linethinner-lite-cuda`, `linethinner-medium-cuda`, `linethinner-heavy-cuda`

### Changed
- Added a check for when `--upscale_factor` is below 2 or a non-integer.

---

## Adobe Edition
### New
- Added a copy button for the one time code that's being generated when loging into GitHub.
- Added restore methods, LineThinner Lite Cuda, LineThinner Medium Cuda, LineThinner Heavy Cuda.
- Added " Github Sponsors Only " option to all CUDA and TensorRT relevant features.

### Changed
- Changed the deactivation of the GitHub sponsors priviledges from 30min to 7days.
- Removed BuyMeACoffee from the Sponsors Tab.
- Removed Offline Mode from the UI

### Fixed
- Fixed an issue where some sponsors couldn't receive their rewards.
- Fixed an issue where --upscale_factor 1 was being parsed to the backend.
- Fixed an issue where --half was set to False despite fp16 being set to true.
- Fixed Saryn related names.

## [2.5.2] - 2025-12-24
### Hotfix
- Fixed wrong wheel for VMAF-Torch

## Adobe Edition
- Improved security for GitHub sponsors communication.


## [2.5.1] - 2025-12-24
### Hotfix
- Fixed broken links

## [2.5.0] - 2025-12-24
### IMPORTANT NOTES:
- N/A

### Added
- Added `distilldrba`, `distilldrba-lite`, `distilldrba-lite-tensorrt` interpolate methods.
- Added `vmaf` & `vmaf-cuda` dedup method.
- Added my very first AI Model, Saryn with options: `saryn`, `saryn-tensorrt` & `saryn-directml`.

### Changed
- Improved output handling and name generation.
- Removed `pytorch-lightning` from the requirements.
- All Depth OG models will now use CELUX for decoding for better performance and better output quality.

### Fixed
- Fixed an issue where if the progress bar contained non UTF-8 compliant text, it would result in a crash.
- Better text handling in the terminal.

## Adobe Edition
### New
- Added a brand new Queue System to Adobe Edition
- Added all the new upscale, interpolate and dedup methods.
- Added Alpha support for Layer inpoint and outpoint effectively bypassing the pre-render step.

### Changed
- Rewrote a significat amount of the code.
- Improved many elements of the UI.
  
### Fixed
- Errors with access violation 3221225477.

## [2.4.9] - 2025-12-01
### IMPORTANT NOTES:
- I have taken over the development of [Celux](https://github.com/NevermindNilas/CeLux), the primary decoding backend for TAS. In order to improve output quality I have had to migrate many of its core color conversion logic from `swscale` to `libyuv` as well as rework some of its internal pipinelines. This change was non-trivial and performance may be affected in most of the workflows for a significantly better I/O handling and quality. All notable changes will be in that repo. Production of TAS will see a major slowdown now that I have single handedly maintain 3 repositories ( TAS, TAS-AdobeEdition & Celux ) so please be patient with updates.

## The Anime Scripter
### Added
- Added `av1` decoding support through `libdav1d` in Celux.

### Changed
- A significant rework of the Dependency Handler.

### Fixed
- An issue where certain dependencies would not be properly uninstalled when using `--download_requirements`.

## Adobe Edition
### Added
- Graph Editor is now out of Early Alpha, with improved stability, responsiveness and usability.
- Graph Editor now has a `.flow` import option in order to easily migrate from other plugins.
- Added a way in which the nodes can stick to the walls while holding shift in the Graph Editor.
- Double clicking the nodes will reset them to their default position in the Graph Editor.
- Added a final fallback to the pre-render file seeking logic which will now look for the latest file in the TAS Pre-Renders folder if all else fails.
- Added a settings tab and moved all advanced settings there.
- Added a "What's New" disclosure to the About Tab which will show the latest changes in each version.

### Changed
- Minor UI tweaks.
- Merged the extra tab with the layers tab.

## [2.4.8] - 2025-11-15
### Added
- Added an auto-refresh feature to the `--preview` functionality.
- 3 new restore models: `hurrdeblur`, `hurrdeblur-tensorrt`, `hurrdeblur-directml` by Zarxrax
- Added restore methods chaining through `--restore_method model model` option.
- Added command `--json` to pass arguments through a .json file, this is primarily used for the Adobe Edition but can be used in CLI as well.

### Changed
- Added back flask and related dependencies.

### Fixed
- Issues with rife onnx exports.
- Possible cuda race condition when peeking future frames.
- Fixed an issue with fastlinedarken + fastlinedarken-tensorrt.

## Adobe Edition
### Added
- AnimeSR support.
- Hurrdeblur support.
- Default presets to the chain tab to ease the first time user experience.
- Added support for restore methods chaining through the UI.

### Changed
- Improved the Graph Tab performance and responsiveness.
- Removed some hardly used features from the graph editor.
- Added a search for preset option in the Graph Editor.
- Migrated to a --json approach for passing arguments from the Adobe Edition to TAS backend for better path safety.


## [2.4.7] - 2025-11-02
### Added
- Added `AnimeSR` support with `animesr` & `animesr-tensorrt` commands ( DirectML support may be added in the future altho' performance may be subpar )

### Changed
- UX improvements to the YTDLP logic.
- Completely rewrote the `--preview` functionality for better performance and lower overhead, it should now use up at most `0.5-1%` of the CPU rather than up to 5-10% previously.

### Fixed
- Issues with `--preview` not showing the actual output frame but instead the input frame.
- Temporarily reverted the `tensorrt` version in order to fix cuda-runtime issues.

### Removed
- Flask and related dependencies.



## Adobe Edition
### Added
- Added a `Reinstall TAS` button to the extra TAB.

### Changed
- Updated dependencies to their latest versions.

### Fixed
- N/A

## [2.4.6] - 2025-10-24
### Added
- As per community request, I've `Depth Anything V2 Giant` model support with commands:
- `giant_v2` & `og_giant_v2`, TRT and DirectML support may be added in the future depending on demand.

### Changed
- Removed some unused warnings.

### Fixed
- Missing dependency `onnxscript`.

## Adobe Edition
### Added
- `Depth Anything V2 Giant` model support in the UI.
- Quick presets options to the `Chain Tab` which also includes self made presets. 

### Changed
- Defaulted / Reverted back to `PreRender_XXXXXX` format for pre-renders.
- Some small UI tweaks.

## [2.4.5] - 2025-10-18
### Added
- FFMPEG build logging.
- A more robust dependency handler which should allow for a safe fallback for older NVIDIA GPUs ( GTX 1000 series and older )
- Added 6 new restore methods:
  - `deh264_real`, `deh264_real-tensorrt`, `deh264_real-directml` by @Phhofm
  - `deh264_span`, `deh264_span-tensorrt`, `deh264_span-directml` by @tntwise

### Changed
- Improved the robustness of the GPU detection logic.
- The arguments sections should only show the actually used arguments now.
- Bumped python to `v3.13.9`
- Bumped `torch` to `2.9.0`
- Migrated back from `.7z` to `.zip` for packaging in order to simplify the build process.

### Fixed
- Fixed a bug where certain unlucky users ( Non-NVidia ) would download the wrong dependencies.

## Adobe Edition

### Added
- Added `deh264_real` and `deh264_span` restore methods.
- Added a " Github Sponsors " button.
- Shortcuts options for the whole UI including settings in the `About` Tab.

### Changed
- Updated some descriptions in the UI for better clarity.
- Updated all of the dependencies to their latest versions.

### Fixed
- Potential fix for `.mov` files missing.

## [2.4.4] - 2025-09-18
### Added
- New upscaling methods: `fallin_soft`, `fallin_strong` with TensorRT and DirectML support by @renarchi

### Changed
- Bumped Python to `3.13.7`

## Adobe Edition

### New
- Added `Fallin Soft` and `Fallin Strong` to the Upscale Methods dropdown.
- Added `Trim to Work Area` button which automatically trims all selected layers ( incl comps ) to the duration of the work area.
- Added `Freeze on Current Frame` button which automatically freezes the layers ( incl comps ) to the desired frame.

### Changed
- Updated all dependencies to their latest versions.
- Made `Fallin Soft` as the default upscaling model.
- Minor UI tweaks.
- Removed Span from the upscale drodown.
- Removed the "NO" button from the Dependency Downloader of TAS as well as changing some logic where it will interchangeably use "Update" or "Download" based on the current state of the dependencies.

## [2.4.3.] - 2025-09-02
### Changed
- Reverted back to the old progress bar logic due to some issues with the new one.

## [2.4.2] - 2025-09-02
### Fixed
- Fixed an issue where ffmpeg would fail to download due to Charmap issues in Adobe Edition
- Theoretically fixed an issue for AMD Users where certain variables would not be defined.


## [2.4.1] - 2025-08-31
### Fixed
- An issue with appdata path seeking.

## [2.4.0] - 2025-08-31
### WARNING
- TAS is now using pytorch 2.8.0 + cuda 12.9, this means that older GPUs ( Maxwell, Pascal, and Volta ) with capabilities <= sm 70 have been fully deprecated and will no longer be supported. This means that TAS will no longer work on these GPUs, if you are using a GPU with sm 70 or lower, please stick to TAS 2.3.8 or earlier.
- With the migration to Celux, I strongly recommend deleting previous installations of TAS and reinstalling the latest version to avoid any potential issues with the new decoding backend.

### New
- Migrated, yet again, from Vapoursynth to `celux` for decoding, this should result in better performance and lower CPU usage.
- Added `--output_scale` parameter for custom output resolution scaling (e.g., `--output_scale 2560x1440`)
  - Supports any resolution in WIDTHxHEIGHT format (e.g., 2560x1440, 3840x2160, 1920x1080)
  - Uses bilinear scaling for minimal artifacts
  - Applied during FFmpeg encoding for optimal performance
  - Works with all processing methods (upscaling, interpolation, etc.)
- Added a lightweight dependency check that doesn’t import heavy libraries
  - Uses `importlib.metadata.version` to see if a package is installed
  - Uses `importlib.util.find_spec` to see if the module is discoverable
  - Prints a simple list like `Missing distributions detected: ['tensorrt']` before installing
- Added a small map for common package→module name differences
  - Example: `opencv-python` → `cv2`, `onnxruntime-gpu` → `onnxruntime`
- Added report of download speed to the progress bar.

#### Changed
- Improvements of up to `25%` in encoding bottlenecked workflows.
- Improvements of up to `10%` in Cuda/TensorRT workflows, partly due to the new torch/tensorrt updates.
- Dependency check flow is faster and simpler
  - Instead of importing `torch` just to “test it”, we now check presence via metadata
  - Only runs `pip install` when something is actually missing or mismatched
- Speed up `pip` calls
  - Added `--disable-pip-version-check` to `pip install`/`pip uninstall` to shave startup time
- Made the forced download helper more robust
  - Avoids referencing `isNvidia` when a specific requirements file is provided
- Slight modifications to imports to further tune start-up times.
- Upgraded to python `3.13.6`
- Up to `10%` faster GMFSS performance.
- Redesigned the progress bar.
- Added supression of the flask banner.

#### Fixed
- Fixed an issue with distill-directml depth methods where the output was not being properly handled.
- Fixed an issue with distill-directml depth methods where fp32 would crash.

## Adobe Edition
### New
- Added `Xpress 8k` compression method to the TAS-Portable folder resulting in up to a 50% reduction in final binary size, highly experimental and not recommended for everyone.
- An attempt to solve an issue where Pre-Renders would not work properly in the Adobe Edition due to different UI language.
- Added Resize Output option to the Adobe Edition, this will resize the output to the specified resolution, this is primarily used for upscaling workflows.
- Added back `ProRes` Encoding.
- Added breadcrumbs to the `Chain` tab to showcase each step the Input takes.

### Changed
- Improved the design of the `LogTab` and `AboutTab`

### Fixed
- Fixed an issue where the screenshot functionality would not parse 3rd party plugins properly.
- Fixed an issue where the ProRes necessary extension ( .mov ) wasn't properly added to the output file.

## [2.3.8] - 2025-08-03
#### Changed
- Updated some of the imports in the depth methods to be more efficient 

#### Fixed
- Missing `einops` dependency.

### Adobe Edition

#### Changed
- Update the UI, making it more responsive, compact and easier to use.
- Added UTF-8 encoding to the Adobe Edition to prevent issues with non-ASCII characters in paths ( WIP fix, not 100% yet ).
- Added an Error Toast when the composition width or height is non divisible by 2.

#### Fixed
- Fixed an issue where the progress bar would not update properly when using the Adobe Edition.

## [2.3.7] - 2025-07-30
#### Added
- Download update to the AdobeEdition progress bar.
  
#### Changed
- N/A

### Adobe Edition

#### Fixed
- Fixed an issue where the copy logs button would not work properly in the Adobe Edition.


## [2.3.6] - 2025-07-28
### AdobeEdition
#### Fixed
- String handling for output generation.
- Graph tab would crash the UI ( WIP fix, not 100%

## [2.3.5] - 2025-07-28
#### New
- Added the following depth methods:
  - `distill_small_v2-tensorrt`
  - `distill_base_v2-tensorrt`
  - `distill_large_v2-tensorrt`
  - `distill_small_v2-directml`
  - `distill_base_v2-directml`
  - `distill_large_v2-directml`
  - `og_small_v2-tensorrt`
  - `og_base_v2-tensorrt`
  - `og_large_v2-tensorrt`
  - `og_distill_small_v2-tensorrt`
  - `og_distill_base_v2-tensorrt`
  - Benchmark: Encoding + Decoding with `og_small_v2-tensorrt`, fp16, 1080p video, 13700k + 3090:
  Elapsed Time: 0:00:12 • ETA: 0:00:00 • FPS: 119.36 • Mem: 954.6MB • Frames: 1495/1495

#### Changed
- Fully rewrote `parameters.md` to reflect the new changes and to better explain the usage of TAS.
- Better lazy importing of the `ProgressBarLogic` in `main.py` have improved the startup time of TAS by ~100ms.

#### Fixed
- Issues with yt-dlp where it would add extra container extensions to the output file, causing a discrepancy between the expected and actual output file format.

## TAS Adobe Edition
### New
- Added resolution preview in upscale settings dialog - now you can see input dimensions (like 1920×1080) and output dimensions (3840×2160) before processing
- Added FPS preview in interpolation settings dialog - shows current composition FPS and what FPS you will get after interpolation (example: 24.000 FPS → 48.000 FPS for 2x)
- New functions getCompDimensions() and getCompFPS() in After Effects script to get composition information
Viewport zoom slider was added to `ToolBox`
- Added a brand new Graph Editor ( Alpha )
- Added a function to dynamically fetch the available space in C drive and display it in the download tas dependencies dialog.
- Migrated from `yarn/npm` to `bun` for package management, improving build performance and dependency management.

### Changed
- Made big performance improvements to main interface - now it renders much faster and uses less memory
- Converted many functions to use useCallback and useMemo for better React performance
- Moved progress bar display to separate component file for cleaner code organization
- Resolution and FPS previews automatically fetch data when you open the settings dialogs
- Slight refactor to the dependencies dialog to improve readability.
- Removed Motion and fade in/out effects in order to retain snappiness. 
- Migrated from using `exec` to `spawn` for process execution, improving performance and reliability.
- A complete overhaul to `logTab` to make it more performant and user-friendly.
- Updated the `executeProcess` function to handle errors more gracefully and provide better user feedback.

### Fixed
- Fixed issue where executeProcess function was used before it was declared (TypeScript error)
- Loading states now show properly when fetching composition information


## [2.3.2] - 2025-07-19
#### Fixed
- Fixed a misshap in the `requirements.txt` file where `Flask-Cors` was not included, causing issues with CORS handling in the Adobe Edition.

## [2.3.1] - 2025-07-18
#### Added
- Added support for more color formats / pix formats.

#### Changed
- Updated the `aeComms.py` to use a more efficient event stream logic.
- Deprecated 'socketio' in favor of a less headachey approach.

#### Fixed
- Issues such as: `Decoding error: Resize error: Resize error 3074: no path between colorspaces (2/2/2 => 0/2/2). May need to specify additional colorspace parameters` with https://github.com/NevermindNilas/TheAnimeScripter/issues/128

## TAS Adobe Edition
### Changed
- Better I/O handling if the pre-render input file is a video file.
- Removed `socket.io-client` dependency and replaced with flask.
- Massive refactor to the code and better usage of helpers.
- Improved error handling and logging throughout the application.
- Slightly improved logging throughout to `LogTab`.

### Fixed
- Fixed an issue where the naming scheme for pre-rendered files was not consistent.
- Fixed an issue wehre the progress bar was not updating correctly during processing.


## [2.3.0] - 2025-07-16
#### Added
- N/A

#### Changed
- Minor tweaks to TensorRT Handler.
- Minor tweaks to the progress bar logic.
- Turned `--ae` into a string argument rather than a boolean and it will now require a url to be parsed for more flexibility.
- Added some more logging to `aecomms.py` for better debugging.
- Removed `--realtime` argument and related logic.

#### Fixed
- Fixed a typo when using compile mode and upscale.
- Potential fix for deadlocks when installing dependencies.

## TAS Adobe Edition
### New
- Introduced `addPortToCommand` function to dynamically add the AE comms server URL to commands.
- Improved error handling and reconnection logic in the socket connection.
- Added a new `startExtraTabLogic` function to handle logic for extra tabs like depth map extraction and background removal.
- Added a new supporters pannel.

### Changed
- Updated WebSocket to dynamically adjust the port based on if a port is already in use or not.
- Updated the `main.tsx` file to include more detailed descriptions for depth map quality settings.
- Removed unused functions and imports to clean up the codebase.

## [2.2.9] - 2025-07-07
### Adobe Edition

#### Added 
- Autoscroll to the bottom for the log tab.
- Memoization and caching to the logging logic making it faster and less resource heavy ( probably min maxing but it should be significantly better now ).
- Added Report Issue Button to the Log Tab which copies the logs and opens the Github Issues page.
- Added support for shortened youtube links ( youtu.be )

#### Changed
- Better copy feature for the logs with proper newline handling.
- Added smooth autoscrolling in the logTab.
- Renamed application settings to advanced settings
- Renamed GTX (CUDA) to CUDA models

#### Fixed
- FFMPEG Encoding command becoming red.


## [2.2.9] - 2025-07-04
#### New
- Added new SocketIO based approach to the progress bar, this should result in a more responsive and faster parsing between TAS and AE.
- Switched to @TNTWise's spandrel fork and removed spandrel from the dependencies.
- Added a new option to `build.py` through argparse, `--develop` this is primarily used for development purposes and will not be documented.

#### Changed
- Up to `50%` faster inference speeds with `og_small_v2`, `og_base_v2`, `og_large_v2`, `og_distill_small_v2`, and `og_distill_base_v2` depth models with absolutely 0 quality loss.

### Adobe Edition

#### New
- Added a new `Progress Bar` which is now based on SocketIO and should be more responsive and faster.
- The status bar will now show the current status of TensorRT workflows, this is primarily used for the `engine generation` step for now but will be further expanded in the future.

#### Changed
- Switch animations from a sliding animation to a fade-in animation, also decreased the animation duration to 0.2s.
- Small tweaks to the Progress Bar.

#### Fixed
- Layer sorting was using the workarea start and end points rather than the actual layer start and end points.

#### Known Issues
- ProRes encoding is not currently working.
- AutoCutClip is not currently working.
- DPIR is not currently working.

## [2.2.8] - 2025-06-23
#### Added
- Added `triton-windows` as well as support for `torch.compile()` using command `--compile_mode` with options `["default", "max", "max-graphs"]`. Initial benchmarks show impressive gains for CUDA specific workflows. Tested with a 1080p video on a 13700k with a 3090 and `--benchmark` mode on and a 1 frame warm-up period. Results:
  - **SuperUltraCompact:** 80.80fps → 92.07fps - Mode: Max-Graphs
  - **Rife 4.6:** 140.48fps → 165.51fps - Mode: Max-Graphs
  - **Small Depth Anything V2:** 108.74fps → 131.19fps - Mode: Max-Graphs
  - **GMFSS:** 6.05fps → 9.51fps - Mode: Max
  - **OG Small Depth Anything V2:** 15.72fps → 16.02fps (likely OpenCV bottlenecked) - Mode: Max-Graphs
  - DO NOTE THAT THIS IS STILL UNDER DEVELOPMENT AND IT ONLY WORKS ON RTX GPUs.

#### Changed
- Added precision to the printed tensor shapes when building an engine.
- Updated the bugreport.md

#### Fixed
- Fixed an issue where Adobe Edition would not work due to missmatch in input pix formats.

## [2.2.7] - 2025-06-21
#### Added
- N/A

#### Changed
- Removed some unused debugging code from progressbarLogic.py

#### Fixed
- A mishap on my side when dependencies were being downloaded resulting in unnecessary checks, upgrades and caches. Please run a `.\python.exe -m pip cache purge` if you are upgrading from a previous version.

### Adobe Edition
#### New
- Thanks to the community behind Motion, I was able to add a fully custom animation styling to TAS. Tabs will now `swipe` from the left to right, the progress bar will have a cool little animation both when appearing and disappearing ( and more in the future )
- Added a selective `fp16` or `fp32` precision to the `Extra Tab`, primarily focused on helping users with lower end systems who were running into black frame outputs.

#### Changed
- Removed the preview image primarily because it wasn't really useful for much and it only added extra logic to worry about.
- Small tweaks around `useEffects`.
- Updated some vite-cep dependencies.

#### Fixed
- A potential deadlock when streaming the logs to the logsTab.


## [2.2.5] - 2025-06-20
#### Added
- A whole decoding backend migration to `Vapoursynth` including better I/O Support (WIP!!!)
- Added support for automatic deprecated dependencies removal, see more in `deprecated-requirements.txt` & `src.utils.DependencyHandler`
- Added `VideoTimeStamps` library by @moi15moi for accurate `--inpoint` and `--outpoint` handling.
- New depth methods, `distill_large_v2` and `og_distill_large_v2`

#### Changed
- Switched from yuv420p encoding to rgb24 in order to further minimize CPU usage across the board. This change should imply about a 5% lower CPU usage with minal loss to performance.
- Upgraded TensorRT to `10.12` , this brings a series of goodies with it, I am seeing an up to 10% performance lift in non encode / decode bottlenecked workflows as well as significantly faster engine generation times ( 30s -> 8s for SUC-TensorRT, 30s -> 20s for Rife4.6-TensorRT )
- Upgraded Pytorch to `2.7.1`
- Upgraded Torchvision to `0.22.1`
- More error handling around handle dependencies
- Migrated from `Basswood-AV` -> `Vapoursynth`, this should bring with it faster performance and better I/O handling. I am entertaining the idea of using a full Vapoursynth workflow ( through `vspipe` ) although personal benchmarks show up to `2x` lower performance in upscaling - cuda.
- Removed `explicit batch` from TRT and added `strongly typed`. 
- Upgraded the packaged python from `3.13.3` to `3.13.5`.
- Up to `50%` faster inference speeds with `rife-ncnn`.
- Updated build instructions.
- Updated the `slow_av1` encode-method.
- Optimized the logic behind the progress bar. Adobe updates should now be nearly instantaneous. 
- The progress bar will now also log `fps` and `eta` for AdobeEdition.

#### Fixed
- Fixed issues with GMFSS.
- Fixed issues with Scunet-TensorRT
- Fixed a bug where AMD / Intel GPU users would default to full dependencies esentially downloading more than they actually needed.
- Fixed issues with `--inpoint` and `--outpoint`
- Fixed issues regarding `bt709` & `yuv420p` formats, this further extends to anything compatible with `yuv420p` such as `rgb24` and `bgr24`. Special thanks to [@JET](https://github.com/Jaded-Encoding-Thaumaturgy) community for the help in debugging.

#### Known issues
- `--resize_method` is currently not implemented, due to the new decoding approach.
- I/O support is wonky until I will be able to test more color ranges and inputs, please report any issues.

### Adobe Edition
#### New
- Added dynamic output examples to the `Upscale` and `Depth` Settings.
- Added `distill large` to the depth extraction methods.
- Added a dynamic ETA and FPS to the progress bar.

#### Changed
- Renamed `NVIDIA GTX GPUs` sections to simply `NVIDIA GPUs`
- Added `CUDA` extension wherever approapiate.
- Simplified and memoized some logic.
- The progress bar will now properly update once every 1s cycle ( assuming an update did happen on the backend side )
- Better text formatting for the progress bar.
- TAS will now use `Chain` & `Depth` and `RmvBackground` as the generic keyword for each process output.
- Added logic to use the layer name when pre-rendering if only 1 layer is selected. 

#### Notes: 
- INTERNALIZATION HAS YET TO BE ADDED, non English characters may or may not break TAS' workflow.

#### Fixed
- Potentially fixed issues for AMD/Intel users when downloading the backend.

## [2.2.2] - 2025-05-30
### Adobe Edition
#### Fixed
- Double render issues with precomps
- WorkArea wasn't properly set if the work area was out of boundaries
- No warning if no layer is selected with ' Extract Depth Map ' and ' Remove Background '


## [2.2.1] - 2025-05-28
#### Added
- Restore method `gater3` | `gater3-directml`, special thanks to @umzi2 ( tensorrt and cuda under investigation )
- Added experimental `scunet-tensorrt` backend ( VERY VRAM HUNGRY! )

#### Changed
- Small tweaks to the upscale cuda pipeline and cuda model optimizer.
- Improvements to the restore cuda and trt pipelines.
- Changed the dependencyChecker logic simplifying it.

#### Fixed
- A regression to start-up times caused by overengineering the dependencyHandler.py

### Adobe Edition
#### New
- Added `Gater3 | Gater3DirectML | SCUNet-TensorRT` to the main UI
- Added `Remove Dead Frames` option to ToolBox, this works all on the AE side and is based on SSIM.

#### Changes
- Added a `debouncer` to the settings savings logic. 
- Created a helper function for the `contextualHelper(s)` in order to make the UI more consistent.
- Defaulted to a `8px` gap size basically everywhere. ( more work needed )
- Improved the robustness of the Automated backend download handler as well as improved its logging efficiency.

#### Fixed
- Fixed an issue where the automated download functionality would freeze upon completion locking the user out of TAS ( whoopsies )

## [2.2.0] - 2025-05-26
#### Added
- A fully redesigned and naive build method.
- Added `--download_requirements` file to download the requirements as a helper functionality for Adobe After Effects.
- Added `--cleanup` to uninstall unused dependencies or migrated ones ( e.g. PyAV -> BassWood-AV )
- Added `png` output support with `--encode_method png`

#### Changed
- With the recent changes to Pytorch and TensorRT and the ever increasing wheel sizes, I was forced to adapt a more dynamic approach to dependency handling, TAS will now dynamically download most of the libraries and only ship core needed libraries or very small ones, this lowers initial download sizes from 2.5GB ( compressed ) all the way to +-30MB ( compressed ), obviously this implies a major rework but down the line it will be easier to update TAS since dependencies don't change as often as the underlying code of TAS.
- Reworked `argumentsChecker.py` for better maintainabillity
- Upgraded pytorch to 2.7.0 adding BlackWell support.
- New usage method in the CLI will be `.\python main.py` based.
- Changed the detection method for `autoclip` to `AdaptiveDetector` for the higher performance and accuracy.
- Added a forced break even if `frame` is `None`.
- Switched from `pyav` to `basswood-av`
- Upgraded to TensorRT v10.10
- Logging all currently available torch.cuda devices.

#### Deprecations
- Fully removed `anipy-cli` from TAS.
- Temporarely removed `gputil` until I find a better solution.

#### Fixed
- `shufflecugan-ncnn` defaulting to non-existent `directml` backend when not available.
- Fixed an inversion issue regarding `--autoclip_sens`
- Fixed a cuda race condition when chaining upscale trt models with other cuda / trt workflows.
- Fixed a bug in gmfss
- Fixed an issue where Rife TensorRT would use double the necessary VRAM to generate an engine.
- Fixed an issue where Rife CUDA's timestep generation would overshoot and create artifacts.
- Fixed an issue where Fractional Interpolation wouldn't evenly distribute across the video, special thanks to @HolyWU for the base implementation idea. ( Hopefully I was able to translate it well enough )
- Fixed an issue with yt-dlp where it would not be able to find .mp4 queries.

### Adobe Edition
#### New
- The UI comes in 1 more new flavor with larger scale, specifically for 4k/5k monitors.

#### Changed
- Moved encoder / outputs related settings to `Application Settings` in the `Extra` Tab.
- Simplified the about tab
- Added a visual warning if the Youtube URL is not in the correct format.
- Disclosure panels have been changed to `Accordion` for better spacing and the autoclosing feature.
- Precompose will no longer create alerts and will instead use `Toasts`
- Simplified Toast generation in order to not stack the UI with toasts.
- Updated all react-spectrum dependencies.
- `Enhanced Error Handling:`
  - Added comprehensive try/catch blocks around critical file operations
  - Ensured all errors are properly logged and presented to the user
- `Improved Folder Management:`
  - Added proper parent directory validation and creation
  - More reliable cleanup of legacy TAS folders
  - Better handling of empty installation folders
- `Robust Version Checking:`
  - Better error handling for version detection failures
  - Improved version comparison logic
  - Added specific error messages for version check failures
- `Code Structure Improvements:`
  - Reorganized logical flow for better readability
  - Added more descriptive variable names
  - Used finally block to ensure initialization state is always updated
- `Enhanced Debugging Support:`
  - Added more detailed console logging
  - Better status reporting during dependency checks

#### Fixed
- Few minor bugfixes.

## [2.1.5] - 2025-04-14
### The Anime Scripter
#### Added
- Improved model download progress tracking with percentage-based milestones (20%, 40%, 60%, 80%, 100%) and file size reporting in logs

#### Changed
- Removed `torchmetrics` & replaced all SSIM relevant functions with a custom SSIM.
- A major redesign of the video decoding/encoding pipeline resulting in lower CPU usage, lower memory consumption and better encoding performance across the board.

#### Fixed
- Potential import errors caused by `signal.windows` missing in the bootstrapper of pyinstaller(?).
- fixed `--outpoint`.

#### Known issues
- `--inpoint` doesn't currently work.

### Adobe Edition
#### Added
- N/A

#### Changed
- Largely insignificant tweaks to some margins.
- Removed log overflow generated by CEP on runtime.

#### Fixed
- N/A

## [2.1.3] - 2025-04-08
#### Added
- Test(s)
- Slowmotion support through `--slowmo`
- `constants.py` to more easily maintain the code and to avoid excessive imports and declarations.
- Experimental fractional interpolation support.
- Added `memory usage` to the progress bar for more info.
- Added `"og_small_v2"` / `"og_base_v2"` / `"og_large_v2"` / `"og_distill_small_v2"` /  `"og_distill_base_v2"` which as the name implies are a near original paper implementation of Depth Anything V2 and Distill Depth Anything V2. These are roughly 10-20% faster than the original paper whilst retaining, visually, the same quality.
- Added `anime1080fixer-directml` restore method.

#### Changed
- Upgraded to `python 3.13` including most dependencies.
- Added an automated memdealloc in `buildbuffer`
- Migrated to `onnx-weekly` until `onnx v18.0` gets released.
- Linux support will be indefinitely postponed and will no longer be in any shape or form a priority of TAS.
- Disabled audio when running `--depth`
- Removed `h266`
- Cleaned up the code.
- Some small adjustments to `main.py`
- Increased the performance and accuracy of all dedup methods.
- Lowered CPU usage by `~5%` on my system, this should be more significant for lower end cpus.
- Significant improvements to `--preview` with better performance and lower overhead than before.
- Switched from `celux` to `pyav` due to lack of development.
- Bumped Pytorch to `2.6.0`
- Deprecated: `--resize_method` and `--decode_threads`, in the future these well be readed with a better design, for now use `--custom_encoder`.

#### Known Issues:
- `--inpoint` and `--outpoint` are not functional due to the migration from `celux` to `pyav`, I will need to see how to set interest points based on them.

#### Fixed
- Fixed more issues with non `utf-8` compliant paths. [Thanks Sergio]
- Fixed an issue with `slow_nvenc_av1` [Thanks Sergio]

### Adobe Edition
#### Added
- Added a `copy to clipboard` button to the `logs` tab.
- Added `slowmo` button to the interpolation tab.
- Added `Force destroy all TAS processes` button which kills any lingering tasks in the background, just in case.

#### Changed
- Significant UI refresh across the board.
- "Path Errors" will now result in toasts rather than annoying alerts.
- Removed a couple of unnecessary alerts, there should only now be one or two left for critical pieces. Down the line these will also be Toasts.
- Added a `latest version` indicator the update toast generator.
- Changed the `Interpolation Factor` dropdown to an editable area + dropdown with support for custom values and fractional factors.
- Updated some descriptions and icons.
- Added a `twitter` button to the socials.
- Removed some unnecessary logs

#### Fixed
- N/A 

## [2.1.2] - 2025-03-14
#### Added
- N/A

#### Changed
- More error handlers for easier debugging

#### Fixed
- An issue where utf-8 decoding would break Adobe Edition.



## [2.1.1] - 2025-03-13
#### Added
- 2 New Depth Models, `distill_small_v2` and `distill_base_v2` which provide better quality with better performance.
- `medium` depth quality for better output results for marginal performance loss.

#### Changed
- Small tweaks to depth maps which should generate better outputs overall.

### Fixed
- A bug within the download models importing
- 

## [2.1.0] - 2025-03-12
#### Added
- An automated error handler for when the user wants to use a model which does not work on their system ( WIP ).

### Changed
- Removed unnecessary clamping functionality on decode
- Updated the mpv configs.
- Lowered the base strenght of `fastlinedarken`.
- `psutil` and `gputil` as an temporary alternative to `wmi`.
- Upgraded TensorRT to `10.9.0` adding Nvidia Blackwell ( RTX 5000 ) support.
- Slightly simplified `main.py`
- Added more logging for when the user processes a directory rather than a simple file.
- Slight adjustments to the code to be more resource efficient.
- Minor improvements to initial launch time ( ~150ms )

### Fixed
- Performance regression when encoding
- Fixed some padding issues with `rife4.25-lite`

### Adobe Edition
#### Added
- Added a progress bar during inference.
- Added a `Logs` panel for easier debugging.
- Added a progress circle when TAS is processing.

#### Changed
- Huge chunks of UI generations are now dynamically imported and loaded to make maintaining easier and potentially improve performance.
- Fully rewrote the Toast generation from the ground up to be more maintainable.
- The command prompt will no longer show up when processing.
- Fully redesigned the `About` Tab.
- Many minor UI Tweaks.
- Added an example for segmentation.
- Changed the run button from only having a logo to an actual text `Run Chain` which is also slightly separated from the rest of the UI elements.
- Run Chain will now be disabled during processing.

#### Fixed
- N/a
---

## [2.0.5] - 2025-02-17

### The Anime Scripter
#### Added
- N/A

#### Changed
- Bumped numpy version

#### Fixed
- Fixed a bug in TensorRT shape parsing when resolution is above 1920x1080

### Adobe Edition
#### Added
- N/A

#### Changed
- Added a fallback to lossless when QuickTime isn’t available

#### Fixed
- N/A

---

## [2.0.4] - 2025-02-16

### The Anime Scripter
#### Added
- Updated `rtmosr` models to @umzi2’s "v2" models

#### Changed
- Bumped Python to `3.12.9`
- Improved compression logic for better results:
  - TAS FULL reduced to 1.7GB (from 1.82GB)
  - TAS LITE reduced to 155MB (from 186MB)
  - Overall extracted filesize decreased by ~100MB
- Improved subprocess performance in Python 3.12.9 (approx. 0.25s faster)

#### Removed
- Removed unneeded files and libraries from TAS

#### Fixed
- N/A

### Adobe Edition
#### Added
- Added `lossless` encode method
- Added tip(s)
- Enforced a Pre-Render step to avoid potential bugs
- Render Queue panel now auto-closes after rendering
- Added `Add Null Layer` button
- Added a visual indicator for inference speed
- Added dropdowns in the About Tab for System Requirements and GPU Compatibility

#### Changed
- Moved all Pre-Render options to the Encode Settings dialog
- Simplified backend logic around pre-render
- Renamed `rtmosr` to `rtmosr v2`
- Added an example to Depth Maps (more options coming)

#### Fixed
- Fixed visual anomalies with tooltips

#### Removed
- Removed Pre-Render button(s)

---

## [2.0.3] - 2025-02-03

### The Anime Scripter
#### Added
- N/A

#### Changed
- N/A

#### Fixed
- Fixed an issue where a static step was still parsed even if the current interpolation method didn’t support it

### Adobe Edition
#### Added
- N/A

#### Changed
- N/A

#### Fixed
- N/A

---

## [2.0.2] - 2025-02-02

### The Anime Scripter
#### Added
- Added `ffprobe` for more accurate metadata seeking
- Introduced experimental `--static_step` command to improve inference speed for Rife CUDA (available for models `rife4.6` and `rife4.15-lite`)

#### Changed
- Increased bitrate for `slow_nvenc_h265`
- Bumped celux from `0.5.4` to `0.6.0`
- Refactored parts of the ffmpeg code
- Improved error handling for yt-dlp
- Added a warning when using anipycli

#### Fixed
- Fixed a bug in `TRT Handler.py`
- Fixed issue with SVT AV1 generating unneeded login
- Fixed subtitle issues
- Fixed padding issues with `rife4.25`

#### Removed
- Removed `PyMediaInfo` for accuracy reasons
- Removed the mbps meter from the download progress bar
- Removed the `upscale_skip` and `interpolate_skip` commands

### Adobe Edition
#### Added
- Added `TensorRT Static Engine Generation` button in the upscaling settings

#### Changed
- Improved error handling
- Renamed some UI elements

#### Fixed
- N/A

#### Removed
- Removed `Check For updates` button

---

## [2.0.1] - 2025-01-12

### The Anime Scripter
#### Added
- Introduced `rtmosr-directml` and `rtmosr-tensorrt` upscaling methods by @umzi
- Added `slow_nvenc_av1` encoding preset

#### Changed
- Enhanced depth maps for TensorRT and DirectML
- Renamed log files (`TAS.log` → `TAS-Log.log`; `ffmpeg.log` → `FFmpeg-Log.log`)
- Generalized logging and reduced unnecessary terminal prints from ffmpeg (when using x265)
- Improved realtime playback with MPV preview and switched playback from FFmpeg to MPV for `--realtime`
- Skipped encoding during `--realtime` to save system resources
- Enhanced TRT shape printing and improved ffmpeg command handling
- Added forced exit (`sys.exit()`) if FFMPEG crashes
- Changed subtitle handling from `srt` to `copy` to retain metadata

#### Removed
- Deprecated `--depth_quality` option (models now run internally at 518x518)

#### Fixed
- Fixed shape issues with Segment Anime TensorRT
- Fixed issues with `rawvideo` and `celux`
- Fixed problems in the 16bit workflow with `nvenc_h264`

### Adobe Edition
#### Added
- Added a “Take a Screenshot” feature in the Toolbox
- Introduced a revamped About Panel with additional TAS info
- Added System Requirements in the About panel

#### Changed
- Improved the “Extracting TAS…” indicator
- Made minor backend adjustments for better reusability
- Defaulted depth quality to `low`
- Added error handling for image inputs (TAS works only with video)
- Updated UI elements and descriptions
- Refactored code for clarity

#### Fixed
- Fixed issues with the Remove Background segment not updating correctly
- Fixed repeated unnecessary tasks on UI mount

---

## [2.0.0] - 2024-12-29

### The Anime Scripter
#### Added
- Partially ported TAS to Adobe Premiere (core functionality now supported)
- Added Full CUDA Graph Acceleration for TensorRT and CUDA workflows (up to 25% performance boost)
- Introduced variable `--decode_threads` for more granularity
- Added `anime1080fixer-directml` support for restoration
- Added `slow_nvenc_h264` & `slow_nvenc_h265`
- Introduced new features: `--restore_method`, `fastlinedarken`, and `fastlinedarken-tensorrt`
- Added support for dynamic `upscale_factor` (for CUDA workflows)
- Introduced experimental `--realtime` mode for real-time output preview
- Reintroduced GMFSS support
- Added Dynamic Flow Scale via `--dynamic_scale` (experimental)
- Temporarily added video input metadata collection
- Added Flow-based deduplication with FlownetS (experimental)

#### Changed
- Replaced the existing progress bar with Rich Progress for faster startup and improved FPS accuracy
- Improved inference speed for 16bit workloads (up to 50% faster)
- Enhanced error handling around ffmpeg calls
- Upgraded TensorRT to version 10.7.0
- Refactored the TRT Handler backend for better logging and granularity
- Optimized normalization by removing redundant operations
- Simplified CUDA logs and calls
- Converted the `--half` argument from boolean to string (default: True; options: [True, False])
- Improved segmentation efficiency using CUDA
- Bumped Pytorch from `2.5.0` to `2.5.1`
- Added a torch.fx model optimization backend (up to 20% CUDA inference speed boost)
- Upgraded numpy to version 2.2.1

#### Notes
- Due to the TensorRT upgrade, all engines must be regenerated

#### Removed
- Removed Polygraphy in favor of the built-in TensorRT API
- Removed the `--sample_size` command and pre-compilation of TAS’ bytecode
- Removed image support and Alive-Progress (now using Rich-Progress)

#### Fixed
- Fixed issues with Rife NCNN
- Fixed CUDA race conditions at interpolation factors above 2x
- Fixed audio copying for .webm inputs
- Fixed depth TensorRT flickering in low quality mode
- Fixed black output issues with Upscale NCNN
- Fixed a bug causing the first frame to be black in DirectML workflows
- Fixed Rife Elexor and related import issues
- Fixed misuse of `--encode_method` with .webm containers
- Fixed a bug where TAS would output only a temp file if `--output` was declared without other processing

### Adobe Edition
#### Notes
- This version is built against AE 2025. Some functionalities may not work with older versions.
- Update checking remains manual for now.

#### Added
- Introduced an auto Update Checking system
- Added proper Pre-Comp support to avoid user errors
- Added new interpolation and encoding methods
- Added quick action buttons for “Add Adjustment Layer” and “Add Solid Layer”
- Introduced an “Arrange Layers” function for easier sorting
- Added tooltips for enhanced user guidance
- Added full-path indicators for backend download locations
- Introduced Toast notifications as an alternative to alerts
- Added an “Open Changelogs” button

#### Changed
- Renamed certain UI elements and improved error handling
- Enhanced preview window responsiveness and backend reusability

#### Fixed
- Fixed Remove Background update issues
- Fixed repeated tasks on UI mount

---

## [1.9.11] - 2024-10-26

### The Anime Scripter
#### Added
- Added H266 encoding support via `--encode_method h266`
- Added `slow_x264`, `slow_x265`, and `slow_av1` encoding methods
- Introduced `rife_elexor` and `rife_elexor-tensorrt`
- Renamed `--denoise` to `--restore`
- Added Anime1080Fixer by @Zarxrax to `--restore`
- Added early TRT backend for `anime1080fixer-tensorrt`
- Added support for `yuv420p10le` and `yuv422p8le` inputs
- Enabled anipy support using `--input "anime"`

#### Changed
- Restructured TAS’ backend for improved I/O handling
- Upgraded the GitHub Actions runner (Python 3.12.4 → 3.12.7)
- Optimized memory allocations and defaults for `--upscale_skip`
- Removed redundant calculations in deduplication
- Upgraded Pytorch from 2.4.0 to 2.5.0 and improved input/output handling

#### Fixed
- Fixed variable issues in the 16bit workflow
- Fixed RIFE TRT duplicate frame issues
- Fixed benchmark script issues caused by backend changes

#### Breaking Changes
- All engines must be rebuilt due to the TensorRT upgrade

### Adobe Edition
#### Fixed
- Fixed model selection issues between Full and Lite methods

---

## [1.9.10] - 2024-09-29

### The Anime Scripter
#### Fixed
- Fixed issues where missing `--inpoint` and `--outpoint` caused FFMPEG crashes
- Fixed sharpening values exceeding allowed bounds

---

## [1.9.9] - 2024-09-28

### The Anime Scripter
#### Added
- Enhanced encoding now supports real-time video processing with adequate hardware
- Added Rife 4.25 and Rife 4.25-TensorRT
- Reintroduced VP9 and QSV_VP9 encoding for .webm inputs
- Precompiled `.pyc` files now included for faster startup
- Restructured the interpolation pipeline for TensorRT (up to 25% performance gain)
- Implemented a CUDA pinned memory workflow to boost data transfer efficiency
- Upgraded Span models to Spanimation-V2

#### Changed
- Reduced the Rife TensorRT weights folder size (recommend deleting the folder to regenerate engines)
- Enhanced metadata retrieval using pymediainfo
- Improved benchmarking accuracy and merged audio/subtitle processing during encoding
- Enabled parallel processing between encoding and inference
- Improved FFMPEG logging and overall system checks
- Auto-create output folders if missing

#### Fixed
- Fixed exaggerated performance reports
- Fixed a regression from 1.9.8 impacting encoding performance
- Fixed the first frame being black in upscaling
- Fixed frame processing issues from 1.9.8

### Adobe Edition
#### Added
- Added a Manual Method button for step-by-step TAS backend installation

#### Changed
- Enhanced backend download functionality

---

## [1.9.8] - 2024-09-15

### The Anime Scripter
#### Added
- Extended `--input` to support:
  - `.txt` files with video lists
  - Multiple videos in a single string (separated by semicolons)
- Moved interpolation before upscaling for higher quality and VRAM efficiency
- Added support for multi-subtitle and multi-audio extraction
- Introduced `--preset` and `--preset_list` for saving and reusing configurations
- Improved CTRL+C support for graceful termination

#### Changed
- Enhanced upscale TRT performance (~10% faster)
- Implemented new CUDA detection coroutines for better performance
- Decoupled STDOUT from the main loop (up to 50% performance boost)
- Reduced total model size and improved TensorRT engine robustness
- Rewrote backend chained processes and optimized deduplication (both SSIM-CUDA and CPU)
- Upgraded Torch from 2.3.1 to 2.4.1
- Improved Linux build sizes and encoding efficiency

#### Removed
- Removed the Scikit-Image package

#### Regressions
- Noted a RAM usage increase (~500MB) due to new encoding changes

### The Anime Scripter - Adobe Edition
#### Added
- Enabled Preview Windows using `--preview`
- Added new options for Remove Background with TensorRT acceleration
- Made Pre-Render more flexible with a choice between Lossless (default) and QuickTime

#### Changed
- UI cleanup and minor adjustments

#### Fixed
- Fixed UI issues and minor scaling problems

---

## [1.9.7] - 2024-09-02

### The Anime Scripter
#### Added
- Added Rife4.20-NCNN, 4.21-NCNN, 4.22-NCNN, and 4.22-Lite-NCNN

#### Fixed
- Fixed CUDA errors in the Lite Edition for Windows

#### Regressions
- Some performance gains from 1.9.6 were lost due to dependency handling issues

### Adobe Edition
#### Added
- Added new NCNN Models

#### Changed
- Backend downloads now up to 2300% faster
- Fixed race condition issues and improved path/error handling

#### Removed
- Removed older 4.15-lite & 4.17 models in favor of newer, more performant options

---

## [1.9.6] - 2024-09-02

### The Anime Scripter
#### Added
- Introduced Rife4.22-Lite and Rife4.22-Lite-Tensorrt
- Added `--static` flag to force static engine generation for Upscale TensorRT
- Added temporary state for ensuring file integrity during model downloads
- Introduced `--depth_quality` flag (options: low, high; default is high)
- Provided testing builds for linux-full and linux-lite

#### Changed
- Upgraded base polygraphy from 0.49.12 to 0.49.13
- Removed unnecessary clamps and optimized metadata/progress reporting
- Made log.txt more compact by removing unused arguments
- Ensured Rife TRT builds static engines for improved stability
- Improved Rife CUDA and TRT performance (up to 15% faster)
- Enhanced chained processes for better memory efficiency and benchmarking
- Upgraded ONNXRuntime-DirectML to 1.19.1 and improved download progress reporting

#### Fixed
- Fixed CUDA race conditions in extremely high FPS workflows
- Fixed issues in Rife 4.22 and Rife 4.22-lite that reduced output quality

### Adobe Edition
#### Added
- Added Rife4.22-Lite and Rife4.22-Lite-Tensorrt options to the dropdown menus
- Introduced Depth Quality options (low and high)

#### Fixed
- Fixed path issues when spaces are present

---

## [1.9.5] - 2024-08-17

### The Anime Scripter
- No significant changes

### Adobe Edition
#### Fixed
- Fixed issues with Full vs. Lite method selection during model downloads

---

## [1.9.4] - 2024-08-17

### The Anime Scripter
#### Added
- Introduced a new 3D-like Banner
- Added OpenProteus and AniScale2 by Sirosky
- Launched a new lite version of TAS (WIP)
- Added support for multi-audio and multi-subtitle extraction
- Introduced ShuffleSpan by Sudo (WIP)
- Added Differential and Differential-TensorRT scene change methods (WIP)
- Added Shift_LPIPS-TensorRT scene change methods by Sudo
- Added `--hide_banner` flag to suppress the TAS banner
- Introduced preview functionality via `--preview` (access via 127.0.0.1:5050/frame)

#### Changed
- Improved parameter examples and upgraded to nightly ONNXRuntime DirectML
- Added recursive checks for model downloads
- Enhanced I/O folder handling for better edge-case management

#### Fixed
- Fixed a bug with 16bit workflows and x264_animation_10bit
- Resolved issues with input/output folder case sensitivity
- Fixed concurrency issues with Rife TensorRT and high CPU usage
- Fixed span-directml host misdirection

#### Regressions
- Temporarily reverted to pytorch 2.2.2 and cuda 12.1 due to .dll issues

#### Removed
- Removed Updater.exe

### Adobe Edition
#### Added
- TAS now dynamically switches between “Full” and “Lite” modes based on GPU availability

#### Changed
- Improved error handling and minimized terminal disruption (now starts minimized)
- Enhanced output formatting with keyword highlighting (e.g., _DE for deduplication)
- Improved download functionality with potential for higher speeds

---

## [1.9.3] - 2024-08-09

### The Anime Scripter
#### Added
- Added Rife4.22 TensorRT
- Introduced Video Stabilization using Vidgear

#### Changed
- N/A

#### Removed
- N/A

### Adobe Edition
#### Added
- TBA

#### Changed
- TBA

---

## [1.9.2] - 2024-08-09

### The Anime Scripter
#### Added
- Upgraded to Python 3.12
- Added Rife 4.22 CUDA, Rife 4.21 CUDA and TensorRT, and Rife 4.20 TensorRT
- Introduced `--bit_depth` option (choices: 8bit, 16bit)
- Added experimental .GIF input support via `--encode_method gif`
- Added experimental .png/.jpeg support via `--encode_method image`
- Overhauled model downloading (recommend deleting the weights folder)
- Upgraded SPAN models to 2x_Spanimation V1.5

#### Changed
- Achieved up to 25% faster Rife TensorRT inference
- Improved TensorRT engine robustness and reduced available model count
- Streamlined deduplication and encoding performance

#### Removed
- Removed Rife4.15, Rife4.15-ncnn, and Rife4.15-TensorRT

#### Fixed
- Fixed TensorRT artifacting in Depth Maps
- Resolved inconsistent Depth Map outputs and aliasing issues
- Fixed issues with `--custom_encoder`
- Partially addressed issue [#44](https://github.com/NevermindNilas/TheAnimeScripter/issues/44)
- Fixed pathing issues for Linux

### The Anime Scripter - Adobe Edition
#### Added
- Enabled auto clip functionality
- Introduced half-automated TAS updates
- Added `--bit_depth` to encoding settings

#### Changed
- Various UI improvements

#### Fixed
- Fixed scaling issues and random TAS update popups

---

## [1.9.1] - 2024-07-30

### The Anime Scripter
#### Added
- Added Rife 4.20 CUDA
- Introduced Depth Anything V2 – DirectML
- Added `--scenechange_method` (options: maxvit-directml & maxvit-tensorrt)
- Added ProRes 444 HQ Encoder via `--encode_method prores` and ProRes encoding support

#### Changed
- Improved upscaling performance with TensorRT (up to 15% faster)
- Improved upscaling performance with CUDA (up to 20% faster)
- Enhanced interpolation performance with TensorRT (up to 10% faster) and CUDA (up to 30% faster)
- Decoupled scene change from interpolation with a performance boost (up to 20% faster with DirectML/TensorRT)
- Optimized Rife UHD mode and overall code formatting
- Upgraded Torch from 2.2.2 to 2.4.0 and CUDA from 12.1 to 12.5
- Reformatted help output for clarity

#### Fixed
- Fixed issues [#43](https://github.com/NevermindNilas/TheAnimeScripter/issues/43) and [#41](https://github.com/NevermindNilas/TheAnimeScripter/issues/41)
- Fixed scene change caching and benchmark script issues
- Resolved missing DLL issues with onnxruntime-directml

### Adobe Edition
#### Added
- Introduced a new secure installation method with code signing
- Enabled dynamic downloading and updating of TAS
- Enhanced Pre-Render to support multiple active/selected layers

#### Changed
- Redesigned the UI for a more compact layout (WIP)
- Moved the About page to a Help icon
- Improved tooltips and progress indicators
- Reduced the initial executable size (230kb) with Full and Lite versions available
- Updated dropdown hints and model sectioning
- Added new models and encoders; changed preset template from lossless to high quality

#### Fixed
- Fixed inpoint/outpoint boundary issues
- Fixed YouTube import issues when no composition was selected
- Fixed Pre-Render work area adjustment issues
