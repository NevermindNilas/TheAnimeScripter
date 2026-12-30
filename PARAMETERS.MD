<div align="center">

# 📋 TheAnimeScripter Parameters

#### _Every command-line option, what it does and what it accepts_

[![Quick start](https://img.shields.io/badge/Quick%20start-Examples-green?style=flat-square)](#-quick-start)
[![Stages](https://img.shields.io/badge/Stages-Order%20%26%20values-blue?style=flat-square)](#-stages-and-values)
[![Help](https://img.shields.io/badge/Help-Troubleshooting-orange?style=flat-square)](#-troubleshooting)

</div>

---

## 📖 Contents

- [🚀 Quick start](#-quick-start)
- [💡 Recipes](#-recipes)
- [🧩 How a command is built](#-how-a-command-is-built)
- [💻 Hardware and backends](#-hardware-and-backends)
- [📁 Input and output](#-input-and-output)
- **Stages** (run in the order you type them)
  - [🆙 Upscaling](#-upscaling)
  - [⏩ Interpolation](#-interpolation) · [scene cuts](#scene-cut-aware-interpolation) · [smooth dedup](#smooth-deduplication) · [resampling](#resampling-re-timing-held-drawings)
  - [🔧 Restoration](#-restoration)
  - [📏 Resizing](#-resizing)
- **Standalone capabilities** (one per run)
  - [🔄 Deduplication](#-deduplication)
  - [🌊 Depth maps](#-depth-maps)
  - [🎭 Segmentation](#-segmentation)
  - [🎯 Object detection](#-object-detection)
  - [🌀 Motion blur](#-motion-blur)
  - [📹 Stabilization](#-stabilization)
  - [🔍 Auto clip](#-auto-clip-scene-detection)
- [🎨 Masking](#-masking)
- [⚡ Performance and run options](#-performance-and-run-options)
- [🎬 Encoding](#-encoding)
- [🧰 Setup and utility flags](#-setup-and-utility-flags)
- [🧭 Stages and values](#-stages-and-values) — the full value grammar
- [📄 JSON config files](#-json-config-files)
- [❓ Troubleshooting](#-troubleshooting)

TheAnimeScripter (TAS) upscales, interpolates, restores and analyses video with AI models. Three things to know before the first run:

- **Commands are written `tas ...`**, the command the Windows installer sets up. Running from source or an unpacked build, type `python main.py ...` instead; the rest is the same. A `\` at the end of a line means the command continues on the next one.
- **Models download themselves** the first time a method runs. The first run of a `-tensorrt` method also builds an *engine* (a version of the model compiled for your GPU and resolution), which takes a few minutes once.
- **Not on an NVIDIA GPU?** Add a backend suffix to the method name, such as `span-directml` or `span-mps`. See [Choosing a backend](#choosing-a-backend).

---

## 🚀 Quick start

```bash
# Upscale 2x with the default anime model (shufflecugan)
tas --input video.mp4 --upscale

# Double the frame rate (24 fps → 48 fps) with the default RIFE model
tas --input video.mp4 --interpolate

# Pick the models: values go right after the flag
tas --input video.mp4 --interpolate rife4.25 --upscale span

# Upscale first, then interpolate, then fit the result to 4K
tas --input video.mp4 --upscale span --interpolate rife4.26 --resize 4k

# Anime drawn "on twos" (each drawing held for 2 frames) → smooth motion, same length
tas --input episode.mkv --smooth_dedup --scenechange

# See every method this version knows, grouped by backend
tas --list_methods
```

Without `--output`, the result is saved in the `output` folder inside TAS's own folder, under a name built from the input's name and the stages that ran. More examples are in [Recipes](#-recipes).

---

## 💡 Recipes

```bash
# TV anime: upscale, interpolate, 10-bit anime encode
tas --input episode.mkv \
  --upscale shufflecugan-tensorrt \
  --interpolate rife4.22-tensorrt \
  --encode_method x264_animation_10bit

# Old or compressed anime: clean up first, then upscale, then sharpen
tas --input old_anime.mkv \
  --restore deh264_real \
  --upscale span-tensorrt \
  --restore anime1080fixer-tensorrt autocas

# Anime on twos: real in-between motion, same length and audio
tas --input episode.mkv --smooth_dedup rife4.26 2x --scenechange

# Gameplay to a higher frame rate without smearing the HUD
tas --input gameplay.mp4 --interpolate rife4.25-tensorrt --mask hud.png --encode_method nvenc_h264

# Live action: denoise, then upscale
tas --input footage.mp4 --restore nafnet --upscale open-proteus-tensorrt

# A whole batch, as fast as possible on NVIDIA
tas --input batch_list.txt \
  --upscale shufflecugan-tensorrt \
  --interpolate rife4.22-lite-tensorrt \
  --encode_method nvenc_h265

# One minute of a YouTube video
tas --input "https://www.youtube.com/watch?v=VIDEO_ID" \
  --inpoint 30 --outpoint 90 \
  --upscale shufflecugan --interpolate rife4.22

# Best quality, speed no object
tas --input movie.mkv \
  --upscale span --interpolate rife4.26-ultra \
  --precision fp32 --bit_depth 16bit --encode_method slow_x265

# Apple Silicon
tas --input episode.mkv --upscale shufflecugan-mps --interpolate rife4.25-mps

# AMD / Intel on Windows
tas --input episode.mkv --upscale span-directml --interpolate rife4.22-directml

# Depth map and cut-out are separate runs
tas --input scene.mp4 --depth --depth_method video_small_v2
tas --input scene.mp4 --segment --segment_method anime-tensorrt --output scene_cutout.mov
```

| Content | Upscale | Interpolate | Restore |
|---------|---------|-------------|---------|
| **TV anime** | `shufflecugan-tensorrt` | `rife4.22-tensorrt` | `anime1080fixer` |
| **Anime film** | `span-tensorrt` | `rife4.25` with `ensemble` | `anime1080fixer` |
| **Gameplay** | `open-proteus-tensorrt` | `rife4.20-tensorrt` | `autocas` |
| **Live action** | `open-proteus-tensorrt` | `rife4.22-tensorrt` | `nafnet` |
| **Old content** | `span-tensorrt` | `rife4.25` | `scunet autocas` |
| **Apple Silicon** | `shufflecugan-mps` | `rife4.25-mps` | `anime1080fixer-mps` |

---

## 🧩 How a command is built

**1. Stages run in the order you type them.** `--restore`, `--upscale`, `--interpolate`, `--smooth_dedup` and `--resize` are the stages of the processing chain. `--upscale --interpolate` upscales first; `--interpolate --upscale` interpolates first. Any of them except `--smooth_dedup` can be typed more than once. At startup TAS prints the chain it resolved:

```
Order: resize 720p → upscale span → interpolate rife4.26 2x
```

**2. Each stage takes its settings as values.** `--upscale span 2x`, `--interpolate rife4.26 3x ensemble`, `--restore scunet nafnet`, `--resize 1440p`. The older long flags (`--upscale_method span`, `--interpolate_factor 3`, ...) still work and mean the same. The complete rules are in [Stages and values](#-stages-and-values).

**3. Standalone capabilities run alone.** `--autoclip`, `--depth`, `--segment`, `--obj_detect`, `--stabilize`, `--moblur` and `--dedup` each do one job on the whole video, outside the chain. Only one runs per command: if several are given, the first in that order wins, and stages typed next to it are ignored without a warning (`--dedup` stops with an error instead). To combine them, run TAS once per capability and feed each output to the next run.

**4. A setting flag turns its capability on.** `--upscale_method span` alone upscales, `--depth_method small_v2` alone makes a depth map; you do not need the switch as well.

<details>
<summary><b>Which flags turn what on</b></summary>

| Typing any of these | Turns on |
|---|---|
| `--upscale_method`, `--upscale_factor` | `--upscale` |
| `--interpolate_method`, `--interpolate_factor` | `--interpolate` |
| `--restore_method` | `--restore` |
| `--smooth_dedup_method`, `--smooth_dedup_sens`, `--smooth_dedup_max_span`, `--smooth_dedup_max_diff` | `--smooth_dedup` (which is an interpolation, and turns `--dedup` off) |
| `--dedup_method`, `--dedup_sens` | `--dedup` |
| `--depth_method` | `--depth` |
| `--segment_method`, `--segment_mask` | `--segment` |
| `--obj_detect_method` | `--obj_detect` |
| `--stabilize_method` | `--stabilize` |
| `--autoclip_method` | `--autoclip` |
| `--moblur_method`, `--moblur_factor`, `--moblur_strength`, `--moblur_shutter_angle` | `--moblur` |

On the command line the flag only has to be typed, whatever its value. These do **not** turn anything on: `--custom_model`, `--upscale_batch`, `--ensemble`, `--dynamic_scale`, `--static_step`, `--interpolate_resample`, `--scenechange_sens`, `--autoclip_sens`, and the depth/segment tuning flags (`--depth_quality`, `--depth_batch`, ...). In a `--json` file the rule is slightly different, see [JSON config files](#-json-config-files).

</details>

**5. A run needs at least one of them.** With no stage and no capability TAS stops with "No processing methods specified".

---

## 💻 Hardware and backends

### Requirements

| | Minimum | Notes |
|---|---|---|
| **GPU** | GTX 1060 6GB / RX 580 8GB / Apple Silicon (M1+) | TensorRT methods need an NVIDIA RTX card, `-kernel` methods an RTX 30 or newer, or a Radeon RX 7000 / RX 9000 with ROCm |
| **RAM** | 8GB (16GB recommended) | 32GB+ for 4K or several stages |
| **Storage** | 2GB+ free for models | Weights download the first time a method runs |
| **OS** | Windows 10/11, Linux x86_64, macOS 15+ (Apple Silicon) | |
| **Python** | 3.14 | Bundled with the release builds |
| **FFmpeg** | Not needed for normal runs | Only for URL inputs: downloaded on the first URL on Windows/Linux, installed with Homebrew on macOS (Homebrew itself must already be installed) |

### Choosing a backend

The backend is the suffix of the method name: `span` runs on CUDA, `span-tensorrt` on TensorRT, `span-directml` on DirectML, and so on. Not every method exists on every backend; the tables in each section list them, and `tas --list_methods <capability>` prints the exact names.

| Your hardware | Use |
|---|---|
| NVIDIA RTX 30 series or newer | `-kernel` where the method has one, otherwise `-tensorrt` or plain CUDA |
| Other NVIDIA RTX | `-tensorrt` (fastest after a one-time engine build) or plain CUDA |
| NVIDIA GTX 10 series or older | `-directml` on Windows, or `-ncnn` |
| AMD (Windows, Linux) | `-directml` on Windows, `-rocm` (experimental), `-kernel` on an RX 7000 / RX 9000 with a ROCm profile (experimental), or `-ncnn` |
| Intel CPU/GPU/NPU | `-openvino`, or `-directml` on Windows |
| Apple Silicon | `-mps` |
| Anything with Vulkan | `-ncnn` (RIFE, `shufflecugan`, `span`) |

With no usable CUDA/ROCm GPU, or an NVIDIA GPU older than the RTX/GTX 16 generation, TAS swaps a plain CUDA method for a sibling backend that exists for it (MPS on macOS, otherwise DirectML or NCNN). The method it settled on is in the `Order:` line and in `TAS-Log.log`.

### What each backend covers

| Backend | Suffix | Hardware | Covers |
|---------|--------|----------|--------|
| **CUDA** | *(none)* | NVIDIA | Everything except object detection (ONNX-only) |
| **Kernel** | `-kernel` | NVIDIA RTX 30 series or newer; Radeon RX 7000 / RX 9000 with ROCm (experimental, fewer models: see the notes below) (Windows, Linux) | Every CUDA upscaler, ArtCNN and Adore, every CUDA restorer, every CUDA RIFE and DistilDRBA method, GMFSS and NeuFlow, depth, segment, object detection, dedup, scene-cut, autoclip, stabilize (`dut`), motion blur (marked "Kernel" in the model tables) |
| **TensorRT** | `-tensorrt` | NVIDIA RTX | Upscale, interpolate, restore, depth, segment, object detection, autoclip, scene-cut, motion blur |
| **ROCm** | `-rocm` | AMD (Linux, Windows; HIP) | Upscale, interpolate, restore, dedup, scene-cut, segment, depth, motion blur, autoclip (`transnetv2`, `omnishotcut`), stabilize (`dut`) — eager, no CUDA graphs |
| **DirectML** | `-directml` | AMD / Intel / NVIDIA (Windows) | Upscale, interpolate, restore, depth, segment, object detection, autoclip, scene-cut, motion blur |
| **OpenVINO** | `-openvino` | Intel CPU/GPU/NPU (Windows; CPU only on Linux) | Upscale, interpolate, restore, depth, object detection |
| **NCNN** | `-ncnn` | Vulkan (AMD, Intel, NVIDIA) | Interpolate (RIFE), upscale (`shufflecugan`, `span`). Runs on the best GPU in the machine and tiles frames that do not fit its memory |
| **Vulkan** | `-vulkan` | Vulkan (tested on AMD and NVIDIA), or CUDA | Interpolate (`rife4.25-lite`, `rife4.25-lite-enhanced`) on the kernels of [rife.cpp](https://github.com/playeriv65/rife.cpp); frames pass through it with 16 bits. With CUDA the same methods run on its CUDA kernels, so frames stay in the card's memory. Never picked automatically. Needs `rife-cpp`, in the `windows-lite` and `linux-lite` profiles; elsewhere `pip install rife-cpp` |
| **MPS** | `-mps` | Apple Silicon | Upscale, interpolate, restore, depth, motion blur |

<details>
<summary><b>Backend notes: kernel, ROCm, macOS</b></summary>

**⚙️ Kernel (`-kernel`)**

- Runs the same weights as the CUDA method on the hand-written GPU kernels of the `tas-kernels` package, installed by the `windows-cuda`, `linux-cuda`, `windows-rocm` and `linux-rocm` profiles. No engine build, nothing extra to download. Output matches the CUDA method to within its own fp16 rounding.
- On a GPU older than the RTX 30 series, or without the package, the stage warns and runs the CUDA method instead. Without a usable NVIDIA GPU it runs the method's build for that machine (`-directml`, `-ncnn`, `-mps` or `-rocm`) where there is one, as the plain method does; `rife_elexor`, `distildrba`, `real-plksr` and the `video_limbo*` models have none on Windows and Linux without ROCm, and need CUDA. An interpolation also does so with `--ensemble`, `--dynamic_scale` or `--static_step`. `gmfss-kernel`, `neuflow-kernel`, `neuflow-ultra-kernel` and their `_int8` versions have no CUDA method behind them, so there they stop with the reason instead.
- On AMD it needs a Radeon RX 7000 or RX 9000 and a ROCm profile, with `tas-kernels` 0.9.0 or newer. On another Radeon the stage warns and runs the plain method on ROCm. The kernels there cover RIFE, DistilDRBA, GMFSS, NeuFlow, Limbo and the Compact, SPAN, Real-CUGAN and RealPLKSR upscalers and restorers; every other `-kernel` method warns and runs the method it stands in for. Experimental: the kernels were tested on two RX 9070 XT, not yet on an RX 7000.
- The int8 methods (`gmfss_int8-kernel`, `neuflow_int8-kernel`, `neuflow-ultra_int8-kernel`, `rife4.26_int8-kernel`) run the same weights partly in 8-bit integers: faster, with a small difference in the output. `rife4.26_int8-kernel` needs `tas-kernels` 0.6.3 or newer (0.9.0 is the pinned version); with an older one it warns and runs `rife4.26-kernel`.
- These need `tas-kernels` 0.9.0 or newer: `neuflow-ultra-kernel`, and the `-kernel` methods of RTMoSR, Saryn, Gauss, SmoSR, FigSR, SMoVSR, AnimeSR, ArtCNN, SCUNet, NAFNet, DPIR, GaterV3, deepDeband, TemporalFix, FastLineDarken, AutoCAS, LineThinner, Depth Anything, MoGe-3, segmentation, object detection, dedup, scene-cut, autoclip and `dut`. With an older package they warn and run the method they stand in for; `neuflow-ultra-kernel` and `neuflow-ultra_int8-kernel` have none and stop with the reason.
- `--custom_model` works when the file is a Compact (24 or 64 features), SPAN, Real-CUGAN 2x / ShuffleCUGAN or RealPLKSR (non-DySample) model, 1x to 4x; other architectures are refused with a message.
- Interpolation keeps warp coordinates, flow and the final blend in fp32, so it does not flicker on slow pans the way the fp16 CUDA and TensorRT paths can.
- Measured on an RTX 3090, 1080p fp16, 2x: 1.8x (`rife4.6`) to 4.1x (`rife4.26-ultra`) the `-tensorrt` method's speed, 5.4x for `distildrba`. `gmfss-kernel` runs at about 26 source fps (59 at 720p), `gmfss_int8-kernel` at 31 (72). `neuflow-kernel` runs at about 35 (77), `neuflow_int8-kernel` at 46 at 1080p.

> **🎮 ROCm note:** install the `linux-rocm` or `windows-rocm` profile (`tas --download_requirements windows-rocm`) for AMD HIP torch. `-rocm` shares `.pth` weights with CUDA and runs eager (no graphs/CUDA-graph windowing). TensorRT and Maxine stay NVIDIA-only. `windows-rocm` (experimental) installs AMD's torch build plus the kernels for the GPU target it detects; set `ROCM_BOOTSTRAP_FORCE_GFX_ARCH` (e.g. `gfx1100` for an RX 7900, `gfx1201` for an RX 9070) if detection fails or picks the wrong GPU.

> **🍎 macOS note:** `-mps` has no path for segmentation, object detection, autoclip, stabilization or scene-cut detection. `--dedup`'s default `block` detector runs wherever the frame is; the other detectors and `--scenechange` fall back to their CPU variants (`ssim`, `mse`). For autoclip use `pyscenedetect`; `transnetv2` and `omnishotcut` run on the CPU with a warning. BiRefNet segmentation runs on the CPU.

</details>

---

## 📁 Input and output

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--input` | str | - | **Input**: a video, an image, a folder, several paths separated by `;`, a `.txt` list, or a YouTube URL |
| `--output` | str | auto | **Output file or folder.** Left out, a name is generated from the stages that ran |
| `--inpoint` | float/str | 0 | **Start** in seconds (`60`), or in frames with an `f` suffix (`100f`) |
| `--outpoint` | float/str | 0 (end) | **End, exclusive**, in seconds (`90`) or frames (`500f`). `0` means the end of the file |
| `--json` | str | - | **Load every option from a JSON file.** Must be used alone; see [JSON config files](#-json-config-files) |

### Supported inputs

```
Video (read and written): .mp4, .mkv, .mov, .avi, .webm, .gif, .m4v
Video (read only):        .m2ts, .mts, .mpg, .mpeg, .m2v, .flv, .wmv, .ogv
Images: a single .png, a folder of numbered frames, or a pattern like frames_%05d.png (any start number)
Batch:  .txt (one path per line; a relative path is looked up next to the list, then in the working directory)
URLs:   YouTube (youtube.com and its subdomains, youtu.be)
```

- A read-only container is decoded normally, but the output is written as `.mp4` unless `--output` names something else.
- Pointing `--input` at a folder picks up every format above. Any other media file in it is named in a warning rather than skipped in silence.
- `ae-bridge:<pipe>:<session>` is the input the TAS panel passes when its After Effects plug-in sends the frames. It cannot be used by hand.
- `.ts` is deliberately not picked up from folders (it is TypeScript at least as often as MPEG-TS). Pass such a file directly with `--input`.

```bash
# Several files
tas --input "C:\Videos\ep1.mp4;C:\Videos\ep2.mp4" --upscale

# A list: one path per line in batch_list.txt
tas --input "C:\batch_list.txt" --upscale

# A whole folder
tas --input "C:\Videos" --upscale

# A YouTube URL (the best available quality is picked automatically)
tas --input "https://www.youtube.com/watch?v=VIDEO_ID" --upscale
```

### Trimming

```bash
# 30 seconds starting at the one-minute mark
tas --input video.mp4 --inpoint 60 --outpoint 90 --upscale

# By frame number (exact, no frame-rate rounding)
tas --input video.mp4 --inpoint 100f --outpoint 500f --upscale
```

A range shorter than one frame still yields exactly one frame.

---

## 🆙 Upscaling

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--upscale` | values | - | method, `2x`/`3x`/`4x`, model path, `batch=N` | **Upscaling stage**: `--upscale span 2x`. Repeatable (`--upscale span --upscale` is 4x in total) |
| `--upscale_method` | str | `shufflecugan` | [models](#upscaling-models) | **Model.** Same as the method value on `--upscale` |
| `--upscale_factor` | int | 2 | 2, 3, 4 | **Scale.** Every bundled model is 2x; 3x and 4x need a `maxine-*` method or a `--custom_model` of that scale. Any other method refuses them before loading |
| `--custom_model` | str | "" | path | **Your own model file**, see the note below. Does not turn upscaling on by itself |
| `--upscale_batch` | int | 1 | 1-16 | **Frames per model run** (inline: `batch=N`); see [Batched upscaling](#batched-upscaling). Does not turn upscaling on by itself |

> **⚠️ A custom model must match the backend.** Use a `.pt`, `.pth`, `.ckpt` or `.safetensors` file with CUDA, ROCm and `-kernel` methods (`--upscale shufflecugan --custom_model my.pth`; `artcnn_*-kernel` takes an `.onnx`), and an `.onnx` file with `-directml`, `-openvino` or `-tensorrt` methods. The `animesr*` and `smovsr*` methods load only their own weights.

> **💡 Where to start:** `shufflecugan-tensorrt` for balanced speed and quality, `span-tensorrt` for more quality, `shufflecugan-kernel` / `span-kernel` on an RTX 30 or newer. On Apple Silicon use `shufflecugan-mps` or `span-mps`.

### Upscaling models

"CUDA" in the last column is the plain method name; the others are the suffix to add (`TRT` = `-tensorrt`, `DML` = `-directml`). Speed, quality and VRAM are rough guidance, not measurements.

| Model | Speed | Quality | VRAM | Best For | Acceleration |
|-------|-------|---------|------|----------|--------------|
| **shufflecugan** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | General anime | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **adore** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | General anime (shufflecugan-arch, 2x) | Kernel, TRT, DML, OpenVINO |
| **fallin_soft** | ⚡⚡⚡ | ⭐⭐⭐⭐ | 2GB | Soft enhancement with denoising | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **fallin_strong** | ⚡⚡⚡ | ⭐⭐⭐⭐ | 2GB | Sharper enhancement with denoising | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **cyte** | ⚡⚡⚡⚡ | — | <2GB | Very small anime model (45,156 parameters), 2x only | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **span** | ⚡⚡ | ⭐⭐⭐ | 2GB | High quality anime | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **open-proteus** | ⚡ | ⭐⭐⭐⭐ | 2GB | Maximum quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **aniscale2** | ⚡ | ⭐⭐⭐⭐ | 2GB | Modern anime | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rtmosr** | ⚡⚡⚡⚡ | ⭐⭐ | 2GB | Real-time focus | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **saryn** | ⚡⚡ | ⭐⭐⭐ | 3GB | Anime-focused, balanced quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **gauss** | ⚡⚡ | ⭐⭐⭐⭐ | 2GB | DIS-based, quality focus | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **smosr** | ⚡⚡ | ⭐⭐⭐ | 2GB | enhancr DA SmoSR v1 (2x) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **figsr** | ⚡⚡ | ⭐⭐⭐ | 2GB | enhancr DA FigSR (2x) | CUDA, Kernel, ROCm, MPS |
| **animesr** | ⚡ | ⭐⭐⭐⭐⭐ | 4GB | High-quality restoration (temporal, uses the next frame) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO |
| **smovsr** | ⚡ | ⭐⭐⭐⭐ | 3GB (720p) | umzi's anime compression-removal video upscaler (2x, bidirectional: reads up to 11 frames ahead) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **artcnn_c4f16** / `_dn` / `_ds` | ⚡⚡⚡⚡ | ⭐⭐ | <2GB | Luma-only 2x, very light | Kernel, TRT, DML, OpenVINO |
| **artcnn_c4f32** / `_dn` / `_ds` | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | Luma-only 2x, `_dn` denoises, `_ds` de-sharpens | Kernel, TRT, DML, OpenVINO |
| **artcnn_r8f64** | ⚡⚡ | ⭐⭐⭐⭐ | 2GB | Luma-only 2x, heavier | Kernel, TRT, DML, OpenVINO |
| **artcnn_r16f96** | ⚡ | ⭐⭐⭐⭐ | 3GB | Luma-only 2x, heaviest | Kernel, TRT, DML, OpenVINO |
| **maxine-bicubic / -low / -medium / -high / -ultra** | ⚡⚡⚡ | ⭐⭐⭐ | varies | NVIDIA Maxine VSR (RTX only, SDK-provided) | CUDA (NVIDIA-only, no ROCm) |
| **maxine-highbitrate_low / _medium / _high / _ultra** | ⚡⚡⚡ | ⭐⭐⭐ | varies | Maxine VSR tuned for high-bitrate sources | CUDA |


- **Suffix required:** `adore` and the `artcnn_*` family have no plain CUDA method: always add `-kernel`, `-tensorrt`, `-directml` or `-openvino`. Where the kernels cannot run, `adore-kernel` warns and runs `adore-directml`, and an `artcnn_*-kernel` method its `-tensorrt` version (`-directml` without TensorRT).
- **Cyte** is fixed at 2x. Model source: [Cyte-V1-SuperUltraCompact](https://github.com/NevermindNilas/Ai-models/tree/main/Cyte-V1-SuperUltraCompact).
- **Maxine** methods use NVIDIA's SDK and need an RTX card.

**SMoVSR** (`smovsr`) is a 2x anime video upscaler trained to remove compression. It reads up to 11 frames ahead, so it starts a little behind the decoder.

<details>
<summary><b>SMoVSR details</b></summary>

SMoVSR (`smovsr`, `smovsr-kernel`, `smovsr-tensorrt`, `smovsr-directml`, `smovsr-openvino`, `smovsr-rocm`, `smovsr-mps`) is umzi's 2x_umzi_anime_smovsr ([enhancr/SMoVSR](https://github.com/enhancr/SMoVSR), MIT), a fixed **2×** anime video upscaler trained to remove compression. Each output frame uses the frames before and after it, so the stage runs in 12-frame windows and writes 8 per window: it holds 12 input frames and up to 8 output frames, and starts 11 frames behind the decoder. A detected scene cut ends the window there, but cuts are only detected with `--scenechange`, which needs an interpolation in the chain; with upscaling alone it is switched off. TensorRT builds one static engine per input size; the first build takes a few minutes.

</details>

### Batched upscaling

`--upscale span batch=2` (or `--upscale_batch 2`) runs 2 frames through the model at once. It is off by default: every extra frame costs GPU memory, and whether it is faster depends on the model and the frame size, so try it on your own clip. On CUDA and TensorRT the output can differ from batch 1 by a tiny rounding amount; on `-kernel` it is identical.

**Which methods batch**

| Backend | Methods | Output vs batch 1 |
|---|---|---|
| CUDA (PyTorch) | every plain CUDA upscaler (`shufflecugan`, `cyte`, `span`, `open-proteus`, `aniscale2`, `rtmosr`, `saryn`, `fallin_soft`, `fallin_strong`, `gauss`, `figsr`, `smosr`) and a `--custom_model` loaded on them | may differ slightly (rounding; see below) |
| TensorRT | every `-tensorrt` upscaler except the two that read neighbouring frames, including ArtCNN and a custom `.onnx` | may differ slightly (see below) |
| `-kernel` | every `-kernel` upscaler (`shufflecugan-kernel`, `cyte-kernel`, `span-kernel`, `open-proteus-kernel`, `aniscale2-kernel`, `fallin_soft-kernel`, `fallin_strong-kernel`, `adore-kernel`, `rtmosr-kernel`, `saryn-kernel`, `gauss-kernel`, `figsr-kernel`, `smosr-kernel`, `artcnn_*-kernel`) and a `--custom_model` loaded on them | identical (see below) |

Everything else warns and runs one frame at a time: `-directml`, `-openvino`, `-ncnn`, `-rocm` (and a ROCm/HIP PyTorch install), `-mps`, `maxine-*`, `animesr*` and `smovsr*` (they read the frames around each frame), and a CUDA method combined with `--compile_mode` (`-tensorrt` and `-kernel` keep their batch, they are never compiled). A batch a later `--upscale` inherits from the one before it is dropped with a warning on those methods.

<details>
<summary><b>How much the output differs, the startup check, and measured cost</b></summary>

**CUDA: may differ slightly (rounding).** cuDNN may run other kernels for N frames than for one, and those round differently on some frames. Usually that is at most about one fp16 step per value (9.77e-4 on a 0-1 scale, a quarter of an 8-bit level, which the 8-bit output usually hides): `saryn` 1280x720 batch 4 changed 7.7% of the values of one real frame by that much, `fallin_soft` (640x360, batch 4) and `shufflecugan` (642x362, batch 2) the same. On high-frequency patterns it can reach about 2 8-bit levels (`fallin_strong` 1280x720 batch 4: 5.37e-3), while batch N stays as close to the full-precision model as batch 1. Many cells matched batch 1 exactly, `cyte` and real frames for `fallin_strong` among them, but that is not guaranteed. The output is the same every run. At startup the model runs 11 test frames (random, dark, black, white, grey, gradients, smooth noise, mixed within each batch) through the batch and through the one-frame path at your frame size and precision. This catches faults rather than bounding the rounding: if any value differs by more than 0.002 (half an 8-bit level), for example because frames mix inside a batch, or the batch cannot be built (for example out of GPU memory), it tries the next smaller batch, down to 2, then one frame at a time, and says so. With `--precision fp32` on an RTX 30 card or newer, cuDNN's TF32 convolutions round coarser and deep models often fall back this way. When a batch is kept, the run logs once that its output may differ slightly from batch 1. Before an interpolation, such a small difference can move the motion estimate, so single pixels of in-between frames may differ more. The check adds a short startup (longest on heavy models such as `figsr`, and once per size it has to try).

**TensorRT: a separate engine per batch size.** `batch=N` builds and caches its own engine (named with `_b{N}`), next to the batch-1 engine, which is reused unchanged. The first run with a new batch size spends the engine build time again. A hosted model fixed to one frame is widened to N frames when it is loaded. TensorRT may choose other kernels for an N-frame engine, so its output differs from batch 1, the same way another TensorRT version or `--trt_opt_level` does; the run logs this once. Measured on `span-tensorrt` (720p input, batch 4, 30 frames): every frame differs, about half of the pixels by about one 8-bit level on average and up to about 20 levels at edges, yet batch 4 is no farther from the full-precision (fp32) model than batch 1 is (mean difference 0.684 against 0.685 levels). It is repeatable run to run.

**`-kernel`: identical.** The `tas-kernels` CUDA kernels (0.4.0 or newer) run a batch frame by frame inside each kernel, so every frame of a batch comes out bit for bit as it does at batch 1, with no startup check. That also means a batch saves only the per-frame call overhead: it helps the light models and not the heavy ones. Measured 720p to 1440p, `--benchmark`, 630 frames, RTX 3090, batch 1 → batch 4: `cyte-kernel` 410 → 443 fps (+8%), `span-kernel` 78.6 → 78.1 fps, `shufflecugan-kernel` 106.4 → 104.9 fps. Without usable kernels (no RTX 30 or newer, package missing) the stage runs the CUDA method with the same batch, which drops to 1 under `--compile_mode`.

**Cost.** GPU memory grows with the batch (the N frames of one batch also share one block until the last is written), host memory by roughly 65-100 MiB at any batch above 1 (measured on CUDA), and startup gets the check (CUDA) or, for TensorRT, an engine build on the first run and a short self-check every run. On CUDA the process thread sleeps while a batch runs, which cut CPU time on `cyte`; TensorRT's was not measured. The Order line shows the batch that was asked for; the warning says when a smaller one was kept. `cyte` at 720p with batch 2 (RTX 3090, fp16, NVENC, with the fused kernels, against batch 1): +2.4% fps, 42% fewer CPU-seconds, +80 MiB VRAM, +63-101 MiB RAM, +0.17 s startup. Other models were not measured.

</details>

---

## ⏩ Interpolation

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--interpolate` | values | - | method, factor, `ensemble`, ... | **Interpolation stage**: `--interpolate rife4.26 3x`. Repeatable (`--interpolate --interpolate 3x` is 6x in total) |
| `--interpolate_method` | str | `rife4.6` | [models](#interpolation-models) | **Model.** Same as the method value on `--interpolate` |
| `--interpolate_factor` | float | 2 | ≥ 1 | **Frame-rate multiplier** (2 = 24 → 48 fps). Fractions such as 2.5 work |
| `--ensemble` | flag | off | - | **Higher quality, slower.** RIFE only. Not with `rife4.26-ultra`, Maxine or `-kernel` (a `-kernel` method then runs on CUDA instead) |
| `--dynamic_scale` | flag | off | - | **Re-pick the RIFE pyramid scale per frame pair** (0.5 / 1.0 / 2.0) from how much the pair changed. RIFE on CUDA, ROCm and MPS only; switched off with a warning on TensorRT, DirectML, OpenVINO, NCNN, `distildrba*` and `rife4.26-ultra` |
| `--static_step` | flag | off | - | **Force a static timestep** for RIFE on CUDA/ROCm. Switched off when the factor is not a whole number |
| `--interpolate_resample` | int | 0 | 0-6 | **Re-time held drawings** (inline: `resample=N`; the flag alone means 2). See [Resampling](#resampling-re-timing-held-drawings) |
| `--slowmo` | flag | off | - | **Slow motion**: keeps the source frame rate, so the video gets longer instead of smoother. Audio is dropped. Needs an interpolation |

> **💡 Where to start:** `rife4.25` or `rife4.26` for quality, `rife4.22-lite` on weaker GPUs, and the `-kernel` (RTX 30+) or `-tensorrt` variants for speed. On Apple Silicon use `rife4.6-mps` or `rife4.25-mps`.

### Interpolation models

| Model | Speed | Quality | VRAM | Best For | Acceleration |
|-------|-------|---------|------|----------|--------------|
| **rife4.22** | ⚡⚡ | ⭐⭐⭐ | 4GB | General use | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.25** | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | High quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.25-lite** | ⚡⚡⚡ | ⭐⭐ | 3GB | Balanced performance | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.25-lite-vulkan** | ⚡⚡⚡ | ⭐⭐ | — | `rife4.25-lite` on any GPU with Vulkan, no CUDA needed. The network sees the brightness of the frames only, so the output is close to the other `rife4.25-lite` methods but not identical. Above 1080p it stays at the full size, where they run at scale 0.5 | Vulkan, CUDA |
| **rife4.25-lite-enhanced-vulkan** | ⚡⚡⚡ | ⭐⭐ | — | A fine-tuned `rife4.25-lite` that sees at most 720 lines, corrects the optical flow on the full frames and samples them with a cubic B-spline, so its output differs from the other `rife4.25-lite` methods | Vulkan, CUDA |
| **rife4.25-heavy** | ⚡ | ⭐⭐⭐⭐ | 8GB | Maximum quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.26** | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | Newer weights on the rife4.25 architecture, same speed | CUDA, Kernel, TRT, DML, OpenVINO, MPS |
| **rife4.26_int8-kernel** | ⚡⚡⚡ | ⭐⭐⭐⭐ | — | `rife4.26-kernel` with its fine blocks partly in int8: 6–9% less model time at 2x (720p / 1080p), slightly different output. No gain at 3x and up, where it runs like `rife4.26-kernel`; needs fp16, so frames above 1920×1080 also run like `rife4.26-kernel` | Kernel |
| **rife4.26-heavy** | ⚡ | ⭐⭐⭐⭐ | 8GB | Anime; 16-channel feature encoder (not a wider rife4.25-heavy) | CUDA, Kernel, TRT, DML, OpenVINO, MPS |
| **rife4.26-ultra** | ¼⚡ | ⭐⭐⭐⭐⭐ | ~4× heavy | Final renders: 3–4× slower than `rife4.26-heavy`, cleaner thin moving shapes and pans. Ignores `--ensemble` and `--dynamic_scale` | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.22-lite** | ⚡⚡⚡ | ⭐⭐ | 2GB | Low-end GPUs | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.6** | ⚡⚡⚡⚡ | ⭐⭐ | 4GB | Stable choice (default) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife** | ⚡⚡ | ⭐⭐⭐ | 4GB | Alias for `rife4.22` | ROCm, TRT, NCNN, MPS |
| **rife4.15** | ⚡⚡⚡ | ⭐⭐⭐ | 4GB | Legacy version | TRT, DML, OpenVINO |
| **rife4.15-lite** | ⚡⚡⚡ | ⭐⭐ | 2GB | Legacy lite | CUDA, Kernel, ROCm, NCNN, MPS |
| **rife4.16-lite** | ⚡⚡⚡ | ⭐⭐ | 2GB | Legacy lite | CUDA, Kernel, ROCm, NCNN, MPS |
| **rife4.17** | ⚡⚡ | ⭐⭐⭐ | 4GB | Legacy version | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.18** | ⚡⚡ | ⭐⭐⭐ | 4GB | Legacy version | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.20** | ⚡⚡ | ⭐⭐⭐ | 4GB | Legacy version | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.21** | ⚡⚡⚡ | ⭐⭐⭐ | 4GB | Legacy version | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife_elexor** | ⚡ | ⭐⭐⭐ | 8GB | Maximum quality | CUDA, Kernel, ROCm, TRT, MPS |
| **distildrba** | ⚡ | ⭐⭐⭐⭐ | 6GB | Distilled DRBA; uses the next frame as a motion cue | CUDA, Kernel, ROCm, TRT |
| **distildrba-lite** | ⚡⚡ | ⭐⭐⭐ | 4GB | Lighter DRBA variant | CUDA, Kernel, ROCm, TRT |
| **gmfss-kernel** | ¼⚡ | ⭐⭐⭐⭐⭐ | 0.9GB | GMFSS Fortuna (union): transformer optical flow + forward warping. Needs an RTX 30 or newer, no other backend. Ignores `--ensemble`, `--dynamic_scale` and `--static_step`. Above 1920×1080 its optical flow runs at half resolution | Kernel |
| **gmfss_int8-kernel** | ⚡ | ⭐⭐⭐⭐⭐ | 0.9GB | `gmfss-kernel` with its frame-fusion network in int8: 17–27% less time at 2x, 26–33% at 4x, visually the same (~52 dB from `gmfss-kernel`) | Kernel |
| **neuflow-kernel** | ½⚡ | ⭐⭐⭐⭐⭐ | 0.8GB | `gmfss-kernel` with NeuFlow v2 as its optical flow and a fusion network fine-tuned for it on anime: about 30% less time at 2x and fewer ghosts and broken lines. The same limits as `gmfss-kernel` | Kernel |
| **neuflow_int8-kernel** | ⚡ | ⭐⭐⭐⭐⭐ | 0.9GB | `neuflow-kernel` with the frame-fusion network in int8: about half the time of `gmfss-kernel` at 2x | Kernel |
| **neuflow-ultra-kernel** | ¼⚡ | ⭐⭐⭐⭐⭐ | 1.1GB | `neuflow-kernel`'s quality mode: the optical flow is averaged over four flips of each pair and RIFE's frame comes from `rife4.26-ultra`. About 1.7x the time of `neuflow-kernel` at 1080p 2x. Also downloads the weights of `rife4.26-heavy`. The same limits as `gmfss-kernel` | Kernel |
| **neuflow-ultra_int8-kernel** | ¼⚡ | ⭐⭐⭐⭐⭐ | 1.1GB | `neuflow-ultra-kernel` with the frame-fusion network in int8: about 12% less time at 1080p 2x | Kernel |
| **maxine-low / -medium / -high** | varies | varies | varies | NVIDIA Maxine Video Frame Generation (SDK-provided, no download). RTX 40/50 (Ada, Blackwell) only; fp32 internally; ignores `--ensemble`. Holds on shot changes it detects itself | CUDA (NVIDIA-only, no ROCm) |

- **Suffix required:** `rife` (an alias for `rife4.22`) and `rife4.15` have no plain CUDA choice; add one of the listed suffixes (`rife-tensorrt`, `rife4.15-directml`).
- **`rife4.26-ultra`** runs `rife4.26-heavy`'s weights as four flipped views (as-is, left-right, top-bottom, both), averaged after every block and finished with a sharper Catmull-Rom warp. VRAM is about 4 GB at 1080p and 21 GB at 4K. It cannot fix very large motion.

### Scene-cut-aware interpolation

Interpolating across a hard scene cut produces a melted, ghosted frame. With `--scenechange`, TAS detects the cut and **holds** the frame instead of morphing across it. Off by default; the output frame count is unchanged.

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--scenechange [METHOD]` | optional str | off | [detectors below](#scene-cut-aware-interpolation) | **Do not interpolate across hard cuts.** Typed alone it uses `ssim-cuda`; name a detector to pick another: `--scenechange transnetv2`. Needs an interpolation in the chain or `--moblur` (which then does not blur across cuts); without either it is switched off |
| `--scenechange_sens` | float | 50 | 0-100 | **Sensitivity** (higher = more cuts detected). Ignored by `omnishotcut` |

| Detector | How it works |
|---|---|
| `ssim`, `ssim-cuda`, `ssim-rocm`, `mse`, `mse-cuda`, `mse-rocm` | Compares each pair of frames as it is decoded. No model, cheapest |
| `maxxvit-tensorrt`, `maxxvit-kernel`, `maxxvit-directml` | A small classifier, also judging each pair as it is decoded |
| `transnetv2`, `omnishotcut` (and their `-kernel` and `-rocm` versions) | The [`--autoclip`](#-auto-clip-scene-detection) detectors. They scan the whole input once before the first frame, so the run starts later. `omnishotcut` holds only at hard cuts, not inside dissolves |

Without a CUDA/ROCm GPU the `-cuda`/`-rocm` pair detectors fall back to `ssim`/`mse`, and `maxxvit-tensorrt` to `maxxvit-directml`. `--scenechange_method` was removed: write the detector on the flag itself.

### Smooth deduplication

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--smooth_dedup` | values | - | interpolation and detection values | **Interpolate across duplicate frames**: `--smooth_dedup rife4.26 2x mse 20%`. At most one, and it is the first interpolation. Without interpolation values it takes over a single `--interpolate`. Keeps duration and audio; turns `--dedup` off |
| `--smooth_dedup_method` | str | `block` | [detectors](#detection-methods) | **Duplicate detector** |
| `--smooth_dedup_sens` | float | 35 | 0-100 | **How different a frame may be and still count as a duplicate** (same scale as `--dedup_sens`) |
| `--smooth_dedup_max_span` | int | 4 | 0+ | **Most source frames one motion is spread over.** A longer hold keeps the previous drawing and interpolates only its last frames. 0 = no cap |
| `--smooth_dedup_max_diff` | int | 40 | 0-255 | **Largest per-pixel change a duplicate may have**, checked at full resolution so mouth flaps, blinks and small UI changes are kept. 255 = off. Ignored by the `block` and `dedupnet` detectors |

Anime is usually drawn "on twos" or "on threes": each drawing is held for 2 or 3 identical frames. Plain interpolation then creates frames *between two identical drawings*, so the frame rate doubles but the motion is as choppy as before. `--smooth_dedup` finds the duplicates and interpolates between the real drawings instead, keeping the duration and the audio.

```
source, on 2s:    A   A   B   B   C     24 fps, 5 frames
--interpolate:    A A A ᵃᵇ B B B ᵇᶜ C   48 fps, 9 frames — the 'A A' and 'B B'
                                        in-betweens interpolate two identical
                                        drawings, so half the new frames are
                                        copies and the motion is unchanged
--smooth_dedup:   A ¹ ² ³ B ⁴ ⁵ ⁶ C     48 fps, 9 frames — every synthesized
                                        frame is a real in-between
```

```bash
tas --input "anime.mkv" \
  --smooth_dedup --smooth_dedup_method ssim-cuda \
  --interpolate_method rife4.25 --interpolate_factor 2
```

<details>
<summary><b>Long holds, small changes, baked slowdowns, and what it combines with</b></summary>

A run longer than `--smooth_dedup_max_span` keeps the previous drawing on screen and spreads the
motion only over its last `max_span` source frames, so a long hold neither drifts into the next
drawing early nor jumps into it without an in-between. Raising it costs inference time, not memory
— a long gap is written out as it is produced rather than held whole. `0` removes the cap entirely,
so the motion is spread over the whole run no matter how long; useful when the "duplicates" are
really slow motion (a baked slowdown) rather than static holds. Negative values are treated as 0.

`ssim`, `mse` and `vmaf` compare a 224×224 downsample and `flownets` averages its flow over the whole
frame, so none of them can see a mouth opening or a small UI element appearing. For them, `--smooth_dedup_max_diff` (default 40, on a 0–255 scale) re-checks every frame called a
duplicate at full resolution and keeps it if any pixel changed by more than that. On low-bitrate
sources compression noise alone can exceed it, so true holds are kept. `255` turns the check off.
The default `block` detector already compares at full resolution and ignores this setting.

Works alongside `--upscale` (either pipeline order), a second interpolation (`--smooth_dedup 1x --interpolate 2x`), `--restore`, `--resize`, `--scenechange`,
`--mask` and `--slowmo`. It is ignored by the standalone capabilities that bypass the frame loop
(`--depth`, `--segment`, `--obj_detect`, `--autoclip`, `--stabilize`, `--moblur`).

> **💡 Baked slowdowns:** a clip that was slowed *before* export (e.g. an After Effects precomp
> with time remap baked in) is already at the target frame rate and mostly duplicate frames. Use
> `--smooth_dedup --interpolate_factor 1 --smooth_dedup_sens 1 --smooth_dedup_max_span 0` to
> regenerate each duplicated slot as a true in-between while keeping duration and fps unchanged.
> `--smooth_dedup_max_span 0` removes the run-length cap: a heavy slowdown (4x and beyond) holds
> each drawing for many frames, and any run past the cap would hold most of its frames and move
> only over the last few — exactly the stutter being removed. The strict sensitivity matters too: baked duplicates are (near-)exact,
> and the default of 35 also swallows slow *real* motion, merging real movement into the duplicate
> runs. It cannot tell slowdown duplicates from intentional animation holds (twos/threes), so
> motion comes out fully smoothed.

</details>

### Resampling (re-timing held drawings)

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `resample=N` on `--interpolate` | int | 0 (off) | 0-6 | **Midpoint passes ahead of the interpolation.** `resample` alone is 2 |
| `--interpolate_resample [N]` | int | 0 | 0-6 | The same as a long flag (and JSON key). Applies to the last `--interpolate` typed before it, or, typed before every one, to the first |

`--smooth_dedup` finds duplicate frames and interpolates across them. Resampling fixes the same
judder without detecting anything: each pass replaces every frame by the flow midpoint of it and
its neighbour, so a drawing held for two frames becomes evenly moving. Because it works per pixel,
it also handles a panning background under a held character, or two characters on different
cadences, which a whole-frame duplicate detector cannot.

```
where the motion is (A = 0, B = 1, C = 2), frame by frame:
source, on 2s:   0     0     1     1     2     2      held: moves every other frame
after pass 1:    0     0.5   1     1.5   2     2      midpoint of each frame and the next
after pass 2:    0     0.25  0.75  1.25  1.75  2      midpoint of each frame and the previous:
                                                       an even half-step every frame
```

```bash
# Re-time anime on twos and double the frame rate
tas --input anime.mkv --interpolate rife4.26 2x resample=2 --scenechange

# Resample only: same frame rate and duration, holds removed
tas --input anime.mkv --interpolate rife4.26 1x resample=2 --scenechange
```

- 2 passes fix twos, 3 reduce threes. An even count keeps audio in sync exactly.
- Add `--scenechange`, or every cut becomes a short cross-fade.
- Frame count, duration and audio are unchanged; the factor alone sets the output frame rate (`1x` = resample only).
- Only on the first interpolation, and not with `--smooth_dedup`, `maxine-*` or `distildrba*`.

<details>
<summary><b>Costs, limits and details</b></summary>

- Two passes remove twos; three passes reduce threes (a faint every-third-frame unevenness
  remains). Up to 6 for high-frame-rate sources (a 24 fps drawing on twos is held ~5 frames at
  60 fps).
- Resampling keeps the frame count, so the frame rate, duration and audio are unchanged; the
  factor alone sets the output rate (`1x` = resample only). An odd pass count puts the picture
  half a source frame ahead of the audio (about 21 ms at 24 fps); even counts cancel out. The
  first and last frame or two of each shot are approximate.
- Costs: every output frame is an interpolated one, so content animated on ones loses some
  detail, and quality depends on the interpolation model. Each pass keeps one more model in
  VRAM, ~330 MB at 720p with `rife4.26`, and costs about one extra model run per source frame.
  On `-ncnn` backends each pass is an 8-bit round
  trip, so a 10/16-bit source is quantized once per pass; they are limited to 2 passes.
- Use `--scenechange`: without it every pass morphs across hard cuts, so each cut becomes a short
  cross-fade (TAS warns).
- Only the first interpolation may resample, and only once per run: it cannot be combined with
  `--smooth_dedup` (pick one). `maxine-*` is refused (each pass needs
  its own instance, which is unverified for Maxine), and so is `distildrba*`: DRBA keeps the
  source's timing by design, so its passes leave held drawings held (2 passes on a 3s clip: 52%
  of animated frames still held vs 6% with `rife4.26`). Use RIFE to resample, DistilDRBA to keep
  the original pacing. `--mask` protects resampled frames too;
  `--slowmo`, `--upscale`, `--restore` and `--resize` work as usual. Ignored by the standalone
  operations (`--depth`, `--segment`, `--obj_detect`, `--autoclip`, `--stabilize`, `--moblur`,
  `--dedup`).
- The startup order line shows the passes: `interpolate rife4.26 2x resample 2`. The output name
  gains `-Resample2`.
- Based on SVFI's spatiotemporal resampling (MultiPassDedup, MIT).

</details>

---

## 🔧 Restoration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--restore` | values | - | **Restoration stage.** `--restore scunet nafnet` runs both, in that order, as one stage. Repeatable |
| `--restore_method` | str (one or more) | `anime1080fixer` | **Model(s).** Same as the method values on `--restore` |
| `--restore_strength` | float 0-3 | `2` | **`temporalfix` strength.** Same as `strength=` on `--restore`. Ignored (with a warning) by every other method |

### Restoration models

| Model | Speed | Noise Removal | Detail Recovery | Best For | Acceleration |
|-------|-------|---------------|-----------------|----------|--------------|
| **scunet** | ⚡ | ⭐⭐⭐ | ⭐⭐⭐⭐ | General denoising | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **nafnet** | ⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | High-quality denoising | CUDA, Kernel, ROCm, MPS |
| **dpir** | ⚡ | ⭐⭐⭐ | ⭐⭐⭐ | JPEG denoising | CUDA, Kernel, ROCm, MPS |
| **real-plksr** | ⚡ | ⭐⭐ | ⭐⭐⭐⭐ | JPEG artifact removal | CUDA, Kernel, ROCm, MPS |
| **anime1080fixer** | ⚡⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐⭐ | Anime line enhancement (default) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **fastlinedarken** | ⚡⚡⚡⚡⚡ | ⭐⭐| ⭐⭐ | Line darkening | CUDA, Kernel, ROCm, TRT |
| **autocas** | ⚡⚡⚡⚡⚡ | ⭐ | ⭐⭐⭐ | Adaptive sharpening (auto-tuned FidelityFX CAS, no weights) | Kernel; without a suffix it runs where the frame is (CUDA, ROCm, MPS, CPU) |
| **gater3** | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | Advanced denoising | CUDA, Kernel, ROCm, DML, OpenVINO, MPS |
| **deh264_real** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | De-H.264 artifact removal | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **deh264_span** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | SPAN-based de-H.264 | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **hurrdeblur** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | Deblurring | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **dehalo** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | Halo/ringing removal around lines | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **deepdeband-f** | ⚡ | ⭐⭐⭐ | ⭐⭐⭐ | Debanding on flat gradients | CUDA, Kernel, ROCm |
| **linethinner-lite / -medium / -heavy** | ⚡⚡⚡⚡⚡ | ⭐ | ⭐⭐ | Line thinning, three strengths (no weights) | CPU (no suffix), CUDA (`-cuda`), Kernel, ROCm (`-rocm`) |
| **maxine-denoise_low / _medium / _high / _ultra** | ⚡⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | NVIDIA Maxine denoise (RTX only, SDK-provided) | CUDA |
| **maxine-deblur_low / _medium / _high / _ultra** | ⚡⚡⚡ | ⭐⭐ | ⭐⭐⭐⭐ | NVIDIA Maxine deblur (RTX only, SDK-provided) | CUDA |
| **temporalfix** | ⚡⚡ | - | ⭐⭐⭐⭐ | Temporal flicker after single-image upscalers: wiggling lines, fizzling texture (needs 3 frames on each side) | CUDA, Kernel, ROCm, TRT |

`autocas` and `linethinner-*` are filters without weights, so nothing is downloaded for them. `linethinner-*-kernel` samples in fp32 at every `--precision`, so it matches `linethinner-*-cuda --precision fp32`.

#### temporalfix

[TemporalFix](https://github.com/pifroggi/vs_temporalfix) (pifroggi, Apache-2.0) removes the frame-to-frame flicker an upscaler leaves behind by aligning the three frames on each side of every frame and averaging what agrees. Put it **after** the upscale, where the flicker is: `--upscale span --restore temporalfix`.

- `strength=` 0-3 (default 2; `--restore_strength`): higher removes more flicker but may smear small movements; higher resolutions tend to need more. Fractions blend the two neighbouring checkpoints. 0 leaves the frames unchanged. `--restore temporalfix strength=1.5`.
- It needs a restore stage of its own: `--restore scunet temporalfix` stops; write `--restore scunet --restore temporalfix`.
- It does not look across scene cuts when it comes after the scene-cut detector, which runs before the first `--upscale` or `--interpolate` (`--scenechange` needs an `--interpolate`): `--upscale span --restore temporalfix --interpolate --scenechange` sees the cuts. Placed before that point, or without `--scenechange`, it blends across cuts as upstream does, which its confidence gating mostly hides.
- It runs at the size it receives, so after an upscale it costs output resolution. RTX 3090, fp16: 1080p 26 fps (`temporalfix`) / 50 fps (`temporalfix-tensorrt`), 4K 6.5 / 14 fps; about 2 GB of VRAM at 1080p and 7-11 GB at 4K on the CUDA path.
- `temporalfix-tensorrt` builds two small engines the first time per size, precision and strength (under a minute at 1080p). Odd frame sizes are fine.

---

## 📏 Resizing

| Parameter | Type | Default | Values | Description |
|-----------|------|---------|--------|-------------|
| `--resize` | value | - | `1920x1080`, `1440p`, `4k`, `8k`, `0.5`, `0.5x`, `50%` | **Resize stage**, applied wherever it is typed. Repeatable. Always needs a target |

```bash
# Downscale before upscaling (done by the decoder; the old --resize --resize_factor 0.5)
tas --input anime.mp4 --resize 0.5 --upscale span-tensorrt

# Upscale, then fit the result to 4K (the old --output_scale 3840x2160)
tas --input anime.mp4 --upscale span-tensorrt --resize 3840x2160

# 1440p output, width from the aspect ratio
tas --input video.mp4 --interpolate rife4.22-tensorrt --resize 1440p
```

The size rules are under [Stages and values → Resize](#resize). `--resize_factor`, `--output_scale` and a bare `--resize` were removed and stop with a message naming the replacement; see [Removed flags](#removed-flags).

---

## 🔄 Deduplication

Removes duplicate frames. This is a **run of its own**, not a stage: the output is shorter than the input and has no audio. To keep the duration and turn the duplicates into real motion instead, use [`--smooth_dedup`](#smooth-deduplication).

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--dedup` | flag | off | - | **Remove duplicate frames** |
| `--dedup_method` | str | `block` | [detectors](#detection-methods) | **Detector** |
| `--dedup_sens` | float | 35 | 0-100 | **How different a frame may be and still count as a duplicate** (higher drops more) |
| `--dedup_frames` | flag | off | - | **List the kept frames instead of writing a video** (implies `--dedup`) |

- `--dedup` cannot be combined with `--upscale`, `--interpolate` or `--restore`; an error names them. One `--resize` is allowed and is applied at decode. To drop duplicates and then process the result, run `--dedup` first and feed its output to a second run.
- `--smooth_dedup` turns `--dedup` off, with a warning.
- `--dedup` takes no values: write `--dedup --dedup_method mse --dedup_sens 40`, not `--dedup mse 40`.
- `--dedup_frames` decodes and detects but encodes nothing. The output is a `.json` file: `{"start_frame": 120, "fps": 23.976, "frames": 240, "kept": [0, 2, 3, 5, ...]}`. `kept` counts from the first frame read, which is source frame `start_frame` (the `--inpoint`; exact when given in frames, `--inpoint 120f`). `frames` is how many frames were read. The After Effects panel uses it to drop the frames with time-remap keys instead of a new video.

### Detection methods

Shared by `--dedup_method` and `--smooth_dedup_method`. On AMD ROCm use the `-rocm` names (`ssim-rocm`, `mse-rocm`, `vmaf-rocm`, `flownets-rocm`).

| Method | Speed | Accuracy | VRAM | Best For | Acceleration |
|--------|-------|----------|------|----------|--------------|
| **block** (default) | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Low | Anime: keeps mouth flaps and small changes, tolerates compression | Kernel; without a suffix it runs the frame is (CPU, CUDA, ROCm, MPS) |
| **dedupnet** | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ | <1GB | Anime: a trained model that also keeps the subtle changes `block` drops; no sensitivity to set | Kernel; without a suffix it runs the frame is (a CUDA/ROCm GPU is recommended; slow on CPU) |
| **ssim** | ⚡⚡⚡ | ⭐⭐⭐ | Low | General use | CPU |
| **ssim-cuda** | ⚡⚡⚡⚡ | ⭐⭐⭐ | <1GB | GPU accelerated | CUDA, ROCm |
| **mse** | ⚡⚡⚡⚡⚡ | ⭐⭐ | Low | Fast processing | CPU |
| **mse-cuda** | ⚡⚡⚡⚡⚡ | ⭐⭐ | <1GB | Fast GPU processing | CUDA, ROCm |
| **flownets** | ⚡ | ⭐⭐⭐⭐ | <2GB | Large, full-frame motion; can drop small changes (see below) | CUDA, Kernel, ROCm |
| **vmaf** | ⚡ | ⭐⭐⭐⭐ | <2GB | Perceptual duplicate detection | CPU |
| **vmaf-cuda** | ⚡⚡ | ⭐⭐⭐⭐ | <2GB | GPU-accelerated VMAF-based dedup | CUDA, ROCm |

Without a CUDA/ROCm GPU, the `-cuda`/`-rocm` detectors fall back to their CPU versions and `flownets` to `ssim`.

`block` compares the full-resolution frame with the last kept one and calls it a duplicate when no
block changed, on average, by more than `--dedup_sens / 7` on the 0–255 luma scale (default 35 → 5).
Blocks are 32 px at 1080p and scale with the height. Against bit-exact labels from a lossless anime
master and six re-encodes (x264 CRF 18–36, 720p, AV1), the default dropped 2.0–2.2% of real changes
and missed at most 1.3% of duplicates, where `ssim` dropped 18–19% of real changes. On heavily
compressed sources (well below 1 Mbps at 1080p) it starts missing duplicates; raise `--dedup_sens`
there. With `--smooth_dedup`, `--smooth_dedup_max_diff` does not apply to `block`.

`dedupnet` is a small neural network trained on anime to tell a real change from compression noise
([anime-dedup](https://github.com/NevermindNilas/anime-dedup)). It compares each frame with the last
kept one at up to 540 lines and has one fixed decision: `--dedup_sens`, `--smooth_dedup_sens` and
`--smooth_dedup_max_diff` do not apply to it. On 25 held-out shows, from high-bitrate encodes down to
360p, it kept 99.2–99.8% of real changes and caught 98.8–99.99% of duplicates, where `block` at its
default kept 92–94% of real changes (it drops faint ones: small mouth flaps, fade steps). It takes
about 1 ms per 1080p frame on an RTX 3090 and downloads a 3.4 MB weight file on first use. Any real
change counts as a new frame for it, so sources with grain on every frame (film-era shows) have
almost no duplicates.

`flownets` calls a frame a duplicate when FlowNetS's flow magnitude, averaged over the whole
frame, is below `--dedup_sens × 0.015 / 35` (default 35 → 0.015). Because it averages over the
whole frame, a change confined to a small area (a mouth flap, a moving pupil) scores like a
hold, so under `--dedup`, which has no `--smooth_dedup_max_diff` re-check, it can delete such
frames; `ssim` and `mse` carry the same caveat, and `block` is the detector that keeps them.
Flow scores shrink with the frame size: on SD sources (480p and below) the default misses many
holds, so raise `--dedup_sens` to about 45–50 there, or use `block`.

---

## 🌊 Depth maps

Writes a grayscale depth video. Standalone: it does not combine with the stages, and the output has no audio.

| Parameter | Type | Default | Values | Description |
|-----------|------|---------|--------|-------------|
| `--depth` | flag | off | - | **Generate depth maps** |
| `--depth_method` | str | `small_v2` | [models](#depth-models) | **Depth model** |
| `--depth_quality` | str | `low` | `low`, `medium`, `high` | **Input size the model works at.** `low` is much faster |
| `--depth_window` | int | 32 | 4, 8, 16, 32 | **Temporal window** of the `video_*` methods. Smaller uses less memory |
| `--depth_batch` | int | 1 | 1+ | **Frames per model run** for the image (non-`video_`) methods |

<details>
<summary><b>These three settings in detail</b></summary>

**`--depth_quality` in detail**

- For `video_small_v2`, and for `small_v2` on CUDA, ROCm and MPS, it sets the shortest side and keeps the source aspect ratio: 518 / 700 / native.
- On the `-tensorrt`, `-directml` and `-openvino` backends `medium` and `high` are not available and fall back to `low` with a warning. Limbo (`limbo*`, `video_limbo*`) and MoGe-3 (`moge3*`) are exempt on every backend: they export their ONNX locally at that size.

**`--depth_window` in detail**

- For `video_small_v3`, `video_base_v3` and `video_limbo*` (including their `-kernel` and `-tensorrt` variants) it is the chunk size, with 50% overlap; smaller values reduce memory and lookahead latency.
- For `video_small_v2` it is the attended history (32 = full window; 32 frames are retained regardless).
- Ignored by the image methods.

**`--depth_batch` in detail**

- Works on the image methods on CUDA, ROCm, MPS, `-kernel` and TensorRT. Biggest gains at low resolution: RTX 3090, `small_v2` fp16, about +47% at `4` with `--depth_quality low`, about +21% at `medium`, negligible at `high`; TensorRT about +11%. It costs a little VRAM. Output matches one-at-a-time within the fp16 noise floor.
- Forced to `1`, with a warning, for the `video_*` methods, MoGe-3, the DirectML/OpenVINO backends, and `limbo-tensorrt` / `limbo_v2-tensorrt` / `limbo_v3-tensorrt`.

</details>

### Depth models

| Model | Speed | Quality | VRAM | Best For | Acceleration |
|-------|-------|---------|------|----------|--------------|
| **small_v2** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | General use (default). CUDA, ROCm and MPS keep the source aspect ratio; the fixed ONNX on TRT, DML and OpenVINO runs at 518×518 | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **small_v3** | ⚡⚡⚡⚡ | ⭐⭐ | 2GB | Depth Anything 3, fast | CUDA, Kernel, ROCm, MPS |
| **base_v3** | ⚡⚡⚡ | ⭐⭐⭐ | 4GB | Depth Anything 3, balanced | CUDA, Kernel, ROCm, MPS |
| **video_small_v3** | Window-dependent | Temporal DA3 Small | Resolution/window-dependent | Video depth with cross-frame attention and overlapping chunks | CUDA, Kernel, ROCm |
| **video_base_v3** | Window-dependent | Temporal DA3 Base | Resolution/window-dependent | Video depth with cross-frame attention and overlapping chunks | CUDA, Kernel, ROCm |
| **video_limbo** | Window-dependent | Temporal Limbo V1 | Window-dependent | Anime video depth; input size follows `--depth_quality` | CUDA, ROCm |
| **video_limbo_v2** | Window-dependent | Temporal Limbo V2 | Window-dependent | Anime video depth; input size follows `--depth_quality` | CUDA, ROCm |
| **video_limbo_v3** | Window-dependent | Temporal Limbo V3 | Window-dependent | Anime video depth; input size follows `--depth_quality` | CUDA, ROCm |
| **video_limbo-tensorrt** | Window-dependent | Temporal Limbo V1 | Window-dependent | Multi-view TensorRT; exports locally on first use | TensorRT |
| **video_limbo_v2-tensorrt** | Window-dependent | Temporal Limbo V2 | Window-dependent | Multi-view TensorRT; exports locally on first use | TensorRT |
| **video_limbo_v3-tensorrt** | Window-dependent | Temporal Limbo V3 | Window-dependent | Multi-view TensorRT; exports locally on first use | TensorRT |
| **video_limbo-kernel** / **video_limbo_v2-kernel** / **video_limbo_v3-kernel** | ⚡⚡⚡⚡ | Temporal Limbo V1 / V2 / V3 | Window-dependent | Limbo streaming on the `tas-kernels` CUDA kernels, closer to fp32 than the CUDA path | kernel (NVIDIA RTX 30+) |
| **large_v3** | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | DA3MONO-LARGE, relative depth, best v3 quality | CUDA, Kernel, ROCm, MPS |
| **video_small_v2** | ⚡⚡ | ⭐⭐⭐⭐ | 4GB | Temporal (VideoDepthAnything), flicker-free | CUDA, Kernel, ROCm, TRT |
| **limbo v1** | ⚡⚡⚡⚡ | ⭐⭐⭐ | 2GB | Anime — Depth Anything 3 small finetuned on an anime corpus (`--depth_method limbo`) | CUDA, kernel, ROCm, TRT, DirectML, OpenVINO, MPS |
| **limbo v2** | ⚡⚡⚡⚡ | ⭐⭐⭐ | 2GB | Anime — Limbo successor, same setup (`--depth_method limbo_v2`) | CUDA, kernel, ROCm, TRT, DirectML, OpenVINO, MPS |
| **limbo v3** | ⚡⚡⚡⚡ | ⭐⭐⭐ | 2GB | Anime — finetune of v2, steadier video depth, same setup (`--depth_method limbo_v3`) | CUDA, kernel, ROCm, TRT, DirectML, OpenVINO, MPS |
| **moge3** | ⚡⚡ | ⭐⭐⭐⭐⭐ | 1.2-2GB | MoGe-3 ViT-L: fine-detail geometry from a sparse 3D refiner, relative depth output (`--depth_method moge3`) | CUDA, Kernel, ROCm, TRT, DirectML, OpenVINO, MPS |

> **🎞️ Temporal vs image:** `video_*` methods look across frames (see `--depth_window`) and are far more stable over time; the rest predict each frame independently.

<details>
<summary><b>Model notes: Limbo, MoGe-3, streaming</b></summary>

> **🎨 limbo v1 / v2 / v3:** anime-specialised DA3-small finetunes (v1: 34.3M params). At `--depth_quality low` (the default) they run at the size they were trained at, picking the aspect closest to the source — `504x280` for widescreen, `504x378` for 4:3 and squarer (portrait is stretched to `504x378`). `medium` and `high` keep the source aspect with the longest side at 700 px or at the source's own, like the other `*_v3` methods; the TensorRT, DirectML and OpenVINO backends then export their own ONNX at that size from the checkpoint on first use into `weights/limbo*/streaming/` — a one-time cost per size, up to about 3 minutes with the TensorRT engine build at 1080p `high` on an RTX 3090. `--depth_batch` is forced to `1` on `limbo-tensorrt`/`limbo_v2-tensorrt`/`limbo_v3-tensorrt` because the ONNX bakes in batch 1 (the CUDA and MPS paths run the torch model and batch normally). v1 methods are `limbo`, `limbo-mps`, `limbo-tensorrt`, `limbo-directml`, `limbo-openvino`; v2 and v3 mirror them as `limbo_v2`, `limbo_v2-mps`, `limbo_v2-tensorrt`, `limbo_v2-directml`, `limbo_v2-openvino` and `limbo_v3`, `limbo_v3-mps`, `limbo_v3-tensorrt`, `limbo_v3-directml`, `limbo_v3-openvino` (every one also has a `-rocm` CUDA-path twin). Output is relative depth, inverted to disparity and percentile-stretched exactly like the other `*_v3` methods.

> **⚙️ limbo `-kernel`:** `limbo-kernel`, `limbo_v2-kernel`, `limbo_v3-kernel` and the streaming `video_limbo-kernel`, `video_limbo_v2-kernel`, `video_limbo_v3-kernel` run the same checkpoints on the hand-written CUDA kernels of `tas-kernels` (NVIDIA RTX 30 series or newer): same input sizes as the CUDA method at every `--depth_quality`, `--depth_batch` for the image methods, `--depth_window` for streaming (the views a chunk repeats from the previous one are not recomputed). fp16 tensor-core math with fp32 accumulation, residual stream and normalization, so the depth is closer to the fp32 model than the CUDA path's bf16 autocast: on a 720p anime clip the written maps are about 68 dB PSNR from fp32 against 48 dB for `limbo_v3`. RTX 3090, 720p source, 504x280, whole TAS run with x264 encode: `limbo_v3-kernel` 515 fps against 134 for `limbo_v3`; `video_limbo_v3-kernel` 241 fps against 116 for `video_limbo_v3`. x264 caps the image methods near 540 fps; with `--encode_method nvenc_h264` and `--depth_batch 4`, `limbo_v3-kernel` reaches 844 fps. Without a supported GPU or `tas-kernels` the method warns and runs the CUDA method.

> **moge3:** Methods are `moge3`, `moge3-mps`, `moge3-rocm`, `moge3-kernel`, `moge3-tensorrt`, `moge3-directml`, `moge3-openvino`. `--depth_quality` sets the ViT token count (`low` 1200, `medium` 2400, `high` 3600; about 736x416 / 1040x592 / 1280x720 voxels at 16:9) on every backend, including TensorRT, DirectML and OpenVINO. Those three export their ONNX from the checkpoint into `weights/moge3/onnx/` on first use for each size and precision. `--depth_batch` is forced to `1`: refinement is per frame. TensorRT runs the voxel refiner in torch on the same GPU. DirectML and OpenVINO build the voxel tables on the CPU each step, so expect them to be much slower than CUDA. Under `--precision fp16` the DINOv2 encoder runs in fp16 (its weights are stored in fp16 on NVIDIA CUDA), and the FlexGEMM refiner (`moge3`, `moge3-tensorrt`) runs its two coarsest levels in fp16; every other refiner route (ROCm, DirectML, OpenVINO, the plain fallback) is fp32, and MPS is fp32 throughout. `moge3` and `moge3-tensorrt` refine through vendored FlexGEMM (Triton) when its kernels compile here (NVIDIA CUDA, a C compiler, Python headers); the first run compiles them and tunes for about 15 s, later runs start in under a second. Anywhere else, including the Windows portable build for now, the plain torch refiner runs instead (about 4x slower refiner, same weights); `-mps`, `-rocm`, `-directml` and `-openvino` always use it. RTX 3090, 720p source: about 10.2 fps CUDA and 11.6 fps TensorRT at `low`, 4.4 at `high`; peak VRAM about 1.1 GB at `low` and 1.8 GB at `high` (TensorRT adds its engine). MIT licensed; provenance in `src/depth/moge/NOTICE.md`.

**DA3 streaming:** `video_small_v3` and `video_base_v3` use Apache-2.0 Small/Base weights with attention across overlapping chunks. CUDA, the CUDA kernels (`-kernel`) and ROCm (`-rocm`); memory depends on resolution and window size. This depth-video adaptation excludes camera reconstruction and loop closure. `large_v3` (DA3Mono-Large) remains an independent-frame model. See [implementation and licenses](docs/DA3_STREAMING.md).

**Limbo streaming:** `video_limbo` (V1), `video_limbo_v2` (V2) and `video_limbo_v3` (V3) use the same chunk scheduler and reuse the respective `limbo` / `limbo_v2` / `limbo_v3` checkpoint caches. Add `-tensorrt` for TensorRT streaming. `--depth_quality` sets the input size as for `limbo`, and `--depth_batch` is forced to `1`. Every view of a chunk attends to every other, so `high` is very heavy: at 1080p `video_limbo_v2` peaked at 19 GB with `--depth_window 8` and filled a 24 GB card at the default 32. Use `--depth_window` to select 4/8/16/32-frame chunks. Existing Limbo checkpoint licenses and grants apply.

TensorRT streaming exports a separate multi-view ONNX locally from the cached safetensors, then builds an engine on first use. The existing single-image ONNX files cannot provide temporal attention. Exports are cached by checkpoint content, resolution and precision; engines additionally depend on `--depth_window`. First-use export/build can take several minutes. FP16 conversion requires `onnxruntime` (included in full installations); `--precision fp32` exports FP32. Partial final windows use their actual frame count, without duplicate padding.

Example: `tas --input input/Raw.mp4 --depth --depth_method video_limbo_v2-tensorrt --depth_window 8`. For raw checkpoint export, run `python -m src.depth.export_limbo_streaming --help` to see the separate exporter options.

</details>

---

## 🎭 Segmentation

Cuts the subject out of the background and writes it with an alpha channel. Standalone. The output is always ProRes 4444 (`prores_segment`), whatever `--encode_method` says, and `--bit_depth 16bit` is switched back to 8-bit.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--segment` | flag | off | **Separate foreground from background** |
| `--segment_method` | str | `anime` | **Model**, see the table below |
| `--segment_batch` | int | 1 | **Frames per model run.** Higher uses proportionally more VRAM |
| `--segment_mask` | str | "" | **Rotoscope from ready-made mattes** instead of running a model; see [below](#rotoscoping-from-tracked-mattes) |

| Method | Speed | Quality | VRAM | Best For | Acceleration |
|--------|-------|---------|------|----------|--------------|
| **anime** | ⚡⚡⚡ | ⭐⭐⭐⭐ | 3GB | Anime content | CUDA, Kernel (`anime-kernel`), ROCm |
| **anime-tensorrt** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | 3GB | Fast anime processing | TensorRT |
| **anime-directml** | ⚡⚡ | ⭐⭐⭐⭐ | 3GB | AMD/Intel GPUs | DirectML |
| **birefnet** / **birefnet-rocm** | — | — | — | Screenshots from anime video; BiRefNet Lite trained at 1024×1024 | CUDA / ROCm (PyTorch), Kernel (`birefnet-kernel`) |

<details>
<summary><b><code>--segment_batch</code> in detail</b></summary>

- `anime` on CUDA/ROCm always runs the model in a fixed 1024 box, so the gain does not depend on resolution: RTX 3090, about +10% at `4` (24.2 → 26.7 FPS end to end). `8` is usually slower at 720p and above. Peak model VRAM 0.95 → 3.2 GB at `4`, 6.2 GB at `8`.
- `anime-tensorrt` runs in the same 1024 box. Each batch size builds and caches its own engine.
- Forced to `1` on DirectML, where batching measured slower.

</details>

`birefnet` uses [Zarxrax's Real Anime checkpoint](https://huggingface.co/Zarxrax/BiRefNet-Real_Anime). It resizes frames to 1024×1024, applies ImageNet normalization, and writes the predicted alpha with the original RGB. Segmentation output uses ProRes 4444 (`prores_segment`) for alpha, regardless of the requested encoder. Batch sizes above 1 raise VRAM use. On Apple Silicon it runs on CPU because the deformable convolution has no MPS kernel.

### Rotoscoping from tracked mattes

`--segment_mask <folder>` replaces the segmentation model with mattes made ahead of time, one per source frame, named by frame number in the untrimmed input (`000123.png` is frame 123). White is the object, black is background and grey is a partial edge; colour images are read by luma and an alpha channel multiplies in. A frame with no image is written fully transparent, and a matte of another size is stretched to the frame. TAS's SAM 2 session mode writes these folders for a front end's click-to-track tool (several objects merge into one matte). No model is loaded, so the run costs one image read per frame on any backend.

```bash
tas --input clip.mp4 --output clip.mov --segment_mask masks/tracked/0123456789abcdef
```

<details>
<summary><b>Roto documents (shapes and edge refinement)</b></summary>

`--segment_mask` also takes a `.json` roto document (`src/segment/rotoDoc.py` has the format) that names such a folder in `mattes` (or `null` for shapes alone) and adds, in order:

- **Shapes**: Bezier polygons and painted strokes that add to or cut from the matte on a span of frames. A polygon can carry keyframes and is interpolated between them.
- **Refine edge**, applied to every frame: remove specks and fill holes smaller than an area, reduce chatter (the edge averaged over up to 5 neighbouring frames), shift edge (grow or shrink in pixels), contrast and feather. `decontaminate` pulls the colour of soft edge pixels toward the object next to them, so the old background does not fringe the cutout.

A front end's preview runs the same code, through the SAM 2 session's `composite` command.

The mattes come from TAS's `--sam_session` mode, a helper that front ends talk to over stdin/stdout for click-to-track; it is not meant to be typed by hand.

</details>

---

## 🎯 Object detection

Draws detection boxes on the video. Standalone.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--obj_detect` | flag | off | **Detect objects** |
| `--obj_detect_method` | str | `yolov9_small-directml` | **Model**, see the table below |
| `--obj_detect_disable_annotations` | bool | False | **Boxes only.** `True` drops the class label and confidence drawn on each box. Takes a value: `--obj_detect_disable_annotations True` |

| Method | Speed | Accuracy | VRAM | Best For | Acceleration |
|--------|-------|----------|------|----------|--------------|
| **yolov9_small** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | Fast detection (default: `-directml`) | Kernel, DML, OpenVINO, TRT |
| **yolov9_medium** | ⚡⚡ | ⭐⭐⭐⭐ | 4GB | Balanced performance | Kernel, DML, OpenVINO, TRT |
| **yolov9_large** | ⚡ | ⭐⭐⭐⭐⭐ | 6GB | Maximum accuracy | Kernel, DML, OpenVINO, TRT |

Every choice carries a suffix: `-directml`, `-openvino`, `-tensorrt` or `-kernel` (`yolov9_medium-tensorrt`). There is no plain CUDA or MPS path.

---

## 🌀 Motion blur

Adds motion blur by interpolating extra frames and blending them. Standalone.

| Parameter | Type | Default | Range/Choices | Description |
|-----------|------|---------|---------------|-------------|
| `--moblur` | flag | off | - | **Add motion blur** |
| `--moblur_method` | str | `rife4.25` | `rife4.6`, `rife4.25`, each also `-kernel` / `-tensorrt` / `-directml` / `-mps` / `-rocm` | **Interpolation model and backend.** `rife4.25` is sharper, `rife4.6` faster |
| `--moblur_factor` | int | 8 | 8-16 recommended | **Sample count.** Higher = smoother trails, slower |
| `--moblur_shutter_angle` | float | 180 | 0-360 | **Blur amount.** 180 = cinema standard, 360 = maximum smear, 90 = crisp, 0 = off |
| `--moblur_strength` | str | `gaussian_sym` | `gaussian_sym`, `equal`, `pyramid`, `ascending`, `descending` | **How the samples are weighted** (`gaussian_sym` mimics a natural shutter) |
| `--moblur_no_linear_blend` | flag | off | - | Turn off gamma-correct blending (not recommended: muddy highlights, lifted shadows) |

`--mask` protects regions from the blur, see [Masking](#-masking).

With [`--scenechange`](#scene-cut-aware-interpolation), the frames on each side of a hard cut are not blurred across it: the samples that would come from the other shot are replaced by the frame itself, so those frames are blurred on their own side only.

---

## 📹 Stabilization

Standalone. Borders revealed by the correction are filled with black; nothing is cropped.

| Parameter | Type | Default | Choices | Description |
|-----------|------|---------|---------|-------------|
| `--stabilize` | flag | off | - | **Stabilize the video** |
| `--stabilize_method` | str | `classic` | `classic`, `dut`, `dut-kernel`, `dut-rocm` | **Method**, see below |

- **`classic`**: feature-point tracking that smooths global translation and rotation. Runs on the CPU.
- **`dut` / `dut-kernel` / `dut-rocm`**: DUT deep stabilization with per-region mesh warping, on CUDA, the `tas-kernels` CUDA kernels (RTX 30 or newer) or ROCm. Markedly smoother and pushes less content off-frame, but slower, and downloads about 57MB of weights on first use. Without a CUDA/ROCm GPU it falls back to `classic` with a warning.

---

## 🔍 Auto clip (scene detection)

Finds the cuts in a video and writes their timestamps to a text file. Standalone; no video is written.

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--autoclip` | flag | off | - | **Detect scene cuts** |
| `--autoclip_method` | str | `pyscenedetect` | see the table below | **Detector** |
| `--autoclip_sens` | float | 50 | 0-100 | **Sensitivity** (higher = more cuts) |

| Method | Speed | Accuracy | Best For | Acceleration |
|--------|-------|----------|----------|--------------|
| **pyscenedetect** | ⚡⚡⚡ | ⭐⭐⭐ | No model, works everywhere (default) | CPU |
| **transnetv2** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Learned shot-boundary detection | CUDA, Kernel (`transnetv2-kernel`), ROCm (`transnetv2-rocm`), CPU fallback |
| **omnishotcut** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Shot transformer that also labels dissolves and fades | CUDA, Kernel (`omnishotcut-kernel`), ROCm (`omnishotcut-rocm`), CPU fallback |
| **maxxvit-tensorrt** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Fast classifier on NVIDIA | TensorRT |
| **maxxvit-kernel** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Same classifier without an engine build | Kernel |
| **maxxvit-directml** | ⚡⚡ | ⭐⭐⭐⭐ | Same classifier on AMD/Intel | DirectML |

> **Output:** cut timestamps (seconds, one per line) are written per input video as `<name>-Autoclip.txt` in the output directory; `--output cuts.txt` names the file explicitly. Batches write one file per video.

> **Note:** The sensitivity is mapped onto each backend's own threshold scale internally: for `pyscenedetect`, 50 lands on AdaptiveDetector's default ratio of 3.0 (0 → 6.0, 100 → 0.5); for `transnetv2`/`maxxvit`, sens 50 → cut-probability threshold 0.5. Higher sensitivity always means more cuts. `omnishotcut` takes no threshold and ignores `--autoclip_sens`. No MPS path — use `pyscenedetect` on macOS.

<details>
<summary><b>How <code>omnishotcut</code> decides what a cut is</b></summary>

> **omnishotcut** ([OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut), MIT) reads 100-frame windows at 128×96 and splits them into shots, labelling transitions. A dissolve or fade (including fade out, then fade in) gives one cut at its middle. Wipe, push, slide, zoom and doorway segments are not cuts, because on anime they mostly come from movement inside a shot; the shot after one counts only when it opens with a hard cut. A fade at the very start or end of the clip is not a cut. A hard cut is written at the first frame of the new shot. Cut times assume a constant frame rate; on a variable-frame-rate source TAS warns, and `pyscenedetect` reads real timestamps. The labelled boundaries are written to `TAS-Log.log`.

</details>

---

## 🎨 Masking

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--mask` | str | "" | **Protect regions** from `--interpolate` and `--moblur`: a transparent PNG, or a folder of per-frame images. Opaque dark areas stay sharp and static; transparent areas are processed normally |

One mask covers both `--moblur` and `--interpolate`. Paint the regions you want left alone — a HUD, hardsubs, a watermark, a logo — as opaque dark pixels on a transparent background. RGB (no alpha) and grayscale images work too: dark = protected. The mask is resized to match the frame if the dimensions differ.

`--mask` also takes a folder holding one image per source frame, named by frame number (`000123.png` is frame 123 of the untrimmed input), for a mask that moves. A frame with no image is not protected, and a generated frame is protected everywhere the object is at either source frame around it.

```bash
# Interpolate gameplay to 120fps without smearing the HUD
tas --input game.mp4 --output out.mp4 --interpolate --interpolate_factor 2 --mask hud.png

# Motion blur that leaves the hardsubs readable
tas --input anime.mp4 --output out.mp4 --moblur --mask subs.png
```

<details>
<summary><b>What exactly is protected, and what it costs</b></summary>

- With `--moblur`, protected pixels are taken from the unblurred source frame, so they stay sharp while everything else smears.
- With `--interpolate`, protected pixels are taken from the source frame preceding each generated frame, so they hold instead of warping. This kills the rippling that RIFE produces on text and UI overlaid on moving footage. Static protected content is pixel-identical to the source; content that does change (a subtitle line swapping) snaps on its own source frame rather than morphing across the gap.

Masking costs one blend per generated frame (~0.97 ms at 1080p, roughly 7% of a rife4.6 frame) and nothing at all when `--mask` is unset. Pixels outside the mask are bit-identical to an unmasked run.

</details>

---

## ⚡ Performance and run options

### Speed and precision

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--precision` | str | `fp16` | `fp16`, `fp32` | **Inference precision.** `fp16` is faster and uses less VRAM; `fp32` is full precision. A few models ignore it and say so |
| `--decode_method` | str | `cpu` | `cpu`, `nvdec` | **Decoder.** `nvdec` needs an NVIDIA GPU with NVDEC, frees the CPU for encoding, and falls back to `cpu` if decoding fails. The GPU decoder tops out around 690 fps at 1080p |
| `--static` | flag | off | - | **Build static-shape TensorRT engines** |
| `--trt_opt_level` | int | 3 | 0-5 | **TensorRT builder optimization level** for every engine of the run. Higher levels try more kernels: much longer first builds, sometimes faster inference. Each level builds and caches its own engines; 3 is TensorRT's default |
| `--compile_mode` | str | `default` | `default`, `max`, `max-graphs` | **Experimental PyTorch compilation** for CUDA models, see below |
| `--low_cpu` | flag | off | - | **Use less CPU while waiting on the GPU** (NVIDIA CUDA), see below |
| `--detect_ahead` | flag | off | - | **Run the duplicate / scene-cut detectors one frame ahead** on their own thread (NVIDIA CUDA), see below |

<details>
<summary><b><code>--compile_mode</code>, <code>--low_cpu</code> and <code>--detect_ahead</code> in detail</b></summary>

**`--compile_mode`** — `default` runs TAS's normal CUDA-graph path without compiling. `max` compiles with PyTorch's `max-autotune-no-cudagraphs`; `max-graphs` does the same with a full graph. It applies to CUDA (PyTorch) upscale, interpolate, depth and motion-blur models; ROCm and MPS ignore it with a message. Both modes raise startup time and memory use, turn CUDA graphs off (which can be slower at low resolutions), may not work with every model, and disable `--upscale_batch`. Try it per model and keep it only if it measures faster.

**`--low_cpu`** — The thread feeding the GPU sleeps through most of each wait for a frame instead of busy-waiting on a full core. Measured: steady CPU of a 1080p `span` upscale 110% → 19% of a core at 0.5-1% lower FPS; 1080p `rife4.26` about 19% less CPU at 0.7% lower FPS; with x264 on 4 cores, about 1% higher FPS. The `-kernel` upscale, restore, interpolate and Limbo depth methods sleep through the whole wait instead: 27-38% less CPU per frame for 720p 2x interpolation and Limbo, 70-97% for upscale and restore, at up to 3% lower FPS for upscale and restore and 2.5-4.6% for fast 720p interpolation. Non-NVIDIA backends are unchanged.

**`--detect_ahead`** — With `--smooth_dedup` or `--scenechange`, the detectors judge the next frame while the interpolation model works on the current one. Output is identical. RTX 3090, 720p: `rife4.26` +3% FPS with `--smooth_dedup`, +2% with `--scenechange`; `rife4.26-kernel` +9% with either. Costs one extra decoded frame, +10-60 MB VRAM and 2-6% more CPU time. No effect unless the detector is the chain's first stage (not after a `--restore` or `--upscale`), or on non-NVIDIA GPUs, or with `--moblur`.

</details>

### Running and monitoring

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--benchmark` | flag | off | **Measure speed without writing an output.** Turns `--preview` off |
| `--preview` | flag | off | **Live preview** in the browser at `http://127.0.0.1:5000/`, at output resolution, for every encoder. Free while the page is closed; about 2 frames/sec while it is open (about 3% at 1080p) |
| `--preview_port` | int | 5000 | **Preview port.** Left unset, TAS moves to a free port when 5000 is taken (macOS AirPlay uses it) and prints the real URL; a port you set is used or reported as busy |
| `--bit_depth` | str | `8bit` | **Bit depth of the frames handed to the encoder**: `8bit` (standard, fastest) or `16bit` (kept at full precision into a 10-bit encode; see [Encoding](#-encoding)) |
| `--ae` | str | "" | **After Effects host** (`127.0.0.1:PORT`). Set by the After Effects panel to receive progress; not needed by hand |
| `--profile` | flag | off | **Developer profiling**: runs under `torch.profiler` and writes a trace. Slow; for finding bottlenecks only |

The log of the last run is `TAS-Log.log` in TAS's folder; attach it when asking for help.

---

## 🎬 Encoding

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--encode_method` | str | `x264` | **Encoder and preset**, from the tables below |
| `--custom_encoder` | str | *(none)* | **Your own encoder settings** in ffmpeg's vocabulary, as one quoted string; see [Custom encoder](#custom-encoder) |

### Software encoders

| Encoder | Codec | Settings | Best For |
|---------|-------|----------|----------|
| **x264** | H.264 | veryfast, CRF 15 | General use, plays everywhere (default) |
| **x264_10bit** | H.264 10-bit | veryfast, CRF 15 | Smoother gradients; fewer players support it |
| **x264_animation** | H.264 | veryfast, CRF 15, animation tuning | Anime |
| **x264_animation_10bit** | H.264 10-bit | veryfast, CRF 15, animation tuning | Anime, smoother gradients |
| **slow_x264** | H.264 | slow, CRF 18, animation tuning | Smaller files, slower |
| **x265** | HEVC | veryfast, CRF 15 | Smaller files on modern devices |
| **x265_10bit** | HEVC 10-bit | veryfast, CRF 15 | High-quality HEVC |
| **slow_x265** | HEVC | slow, CRF 18 | Best compression, slow |
| **av1** | AV1 (SVT-AV1) | preset 8, CRF 15 | Smallest files, newer players |
| **slow_av1** | AV1 (SVT-AV1) | preset 4, CRF 27 | Smallest files, slow |
| **vp9** | VP9 | CRF 15 | Web delivery (`.webm`) |

### Hardware encoders

| Encoder | Needs | Settings | Notes |
|---------|-------|----------|-------|
| **nvenc_h264** | NVIDIA | p1 (fastest), CQ 15 | Fast H.264; 8-bit only |
| **slow_nvenc_h264** | NVIDIA | p7 (slowest), CQ 15 | Better H.264 |
| **nvenc_h265** | NVIDIA | p1, CQ 15 | Fast HEVC |
| **slow_nvenc_h265** | NVIDIA | p7, CQ 12 | Better HEVC |
| **nvenc_h265_10bit** | NVIDIA | p1, CQ 15 | 10-bit HEVC |
| **nvenc_av1** | NVIDIA RTX 40+ | p1, CQ 15 | Fast AV1 |
| **slow_nvenc_av1** | NVIDIA RTX 40+ | p7, CQ 15 | Better AV1 |
| **qsv_h264** | Intel Quick Sync | quality 15 | H.264 |
| **qsv_h265** | Intel Quick Sync | quality 15 | HEVC |
| **qsv_h265_10bit** | Intel Quick Sync | quality 15 | 10-bit HEVC |
| **qsv_vp9** | Intel Quick Sync | - | VP9 |
| **h264_amf** | AMD | speed, constant QP (driver default) | H.264 |
| **hevc_amf** | AMD | speed, constant QP (driver default) | HEVC |
| **hevc_amf_10bit** | AMD | speed, constant QP (driver default) | 10-bit HEVC |

The AMD encoders have not yet been tested on an AMD GPU.

### Special formats

| Format | What it writes | Notes |
|--------|----------------|-------|
| **prores** | ProRes 4444 | Editing; large files |
| **prores_segment** | ProRes 4444 with alpha | What `--segment` always writes. Chosen by hand for a normal run it has no alpha |
| **lossless** | H.264, CRF 0 | Lossless H.264 (4:2:0), large files |
| **lossless_nvenc** | H.264 NVENC, QP 0 | Lossless on the GPU (NVIDIA) |
| **gif** | Animated GIF | No audio |
| **png** | Numbered PNG sequence | Lossless frames, no audio |
| **jpeg** | Numbered JPEG sequence | Much smaller frames, 8-bit lossy, no audio |

### How encoding runs

Encoding runs inside TAS, so no FFmpeg install is needed. Audio and subtitles are copied into the output (converted where the container requires it). `--bit_depth 16bit` gives a true 10-bit encode, except with the NVENC H.264 methods (`nvenc_h264`, `slow_nvenc_h264`, `lossless_nvenc`), `qsv_h264`, `jpeg` and `gif`, which are 8-bit only.

<details>
<summary><b>Colour, pixel formats and removed encoder names</b></summary>

Every encoder runs inside TAS through [Nelux](https://github.com/NevermindNilas/Nelux), which ships its own FFmpeg libraries: no FFmpeg install is needed except for YouTube URL inputs (yt-dlp merges the downloaded streams with it). Each method keeps the settings it had when TAS piped frames to an FFmpeg subprocess. The output is converted to and tagged BT.709, or for a probed BT.2020 source converted and tagged bt2020nc with its own transfer copied. Audio and subtitles are stream-copied where the container takes them and converted where it does not (opus into `.mov` becomes AAC, subrip into `.mp4`/`.mov` becomes mov_text, into `.webm` WebVTT).

`--bit_depth 16bit` keeps uint16 frames at full precision into a 10-bit pixel format (`yuv444p10le`; `p010le` on HEVC/AV1 NVENC and `hevc_amf_10bit`; `yuv420p10le` on SVT-AV1). The NVENC H.264 methods (`nvenc_h264`, `slow_nvenc_h264`, `lossless_nvenc`), `qsv_h264`, `jpeg` and `gif` stay 8-bit, and `png` writes 16-bit files. `--depth` encodes its grayscale maps into `yuv420p` (`yuv444p10le`/`p010le` at `--bit_depth 16bit`) whatever the method, and `--segment` always writes `prores_segment` (ProRes 4444 with alpha); neither applies the BT.709 conversion. `png`/`jpeg` write a numbered sequence (one file for a single-image input) and carry no audio. The AMF encoders (`h264_amf`, `hevc_amf`, `hevc_amf_10bit`) have not yet been run on an AMD GPU.

> **Note:** the `<method>_nelux` names (`x264_nelux`, `prores_nelux`, ...) from when the in-process encoders were opt-in are gone: use the plain name. TAS stops with that replacement if it is given one.

</details>

**Which one?** `x264` if unsure; `x264_animation_10bit` for anime; `nvenc_h265` for speed on NVIDIA; `x265` or `slow_x265` for small files; `prores` for editing.

### Custom encoder

`--custom_encoder "<string>"` sets the encoder yourself, with the names ffmpeg uses. It starts from an `--encode_method` preset or from any video encoder in TAS's FFmpeg build, and changes only what you write. It needs Nelux 0.25.0 or newer.

```bash
# An encoder name, a bit depth, a quality and a preset
tas --input in.mkv --upscale --custom_encoder "libx265 10bit crf=16 slow"

# The same thing the way an ffmpeg command line spells it
tas --input in.mkv --upscale --custom_encoder "-c:v libx265 -pix_fmt yuv420p10le -crf 16 -preset slow"

# Start from a preset and change one setting (both lines do the same)
tas --input in.mkv --upscale --custom_encoder "slow_x265 crf=14"
tas --input in.mkv --upscale --encode_method slow_x265 --custom_encoder "-crf 14"

# Encoder parameters, filters and a container option
tas --input in.mkv --upscale --custom_encoder "libx265 crf=16 -x265-params aq-mode=3:bframes=8"
tas --input in.mkv --upscale --custom_encoder "ffv1 -vf hqdn3d,scale=1280:-2"
tas --input in.mkv --upscale --custom_encoder "libx264 crf=16 -movflags +faststart"
```

Write the whole string as **one quoted argument**. A string that is a single dash word needs the `=` form: `--custom_encoder=-an`.

| You write | Meaning |
|-----------|---------|
| `x265`, `slow_x264`, `nvenc_av1`, ... | An `--encode_method` preset as the starting point (`png` and `jpeg` are refused: the string writes video files) |
| `libx265`, `ffv1`, `hevc_nvenc`, ... or `-c:v NAME` | Any video encoder, with FFmpeg's own defaults. `h264`/`avc`, `h265`/`hevc`, `svtav1` are short for `libx264`, `libx265`, `libsvtav1` |
| `yuv420p10le` or `-pix_fmt yuv420p10le` | The pixel format, used exactly as written |
| `8bit` `10bit` `12bit`, `420` `422` `444` | The encoder's format with that depth or chroma, keeping the rest of the format the run would otherwise use: `x264 444` is `yuv444p`, and `yuv444p10le` with `--bit_depth 16bit`. Not next to a pixel format that says otherwise (`yuv420p10le 8bit` is an error) |
| `slow`, `animation`, `main10`, `p7` | A preset, tune or profile word of that encoder. A word that fits two (`hq` on NVENC) must be written `preset=hq` or `tune=hq`. Next to an encoder that has it, a word that is also an `--encode_method` name is the encoder's (`h264_nvenc lossless` is NVENC's lossless tune) |
| `crf=16` or `-crf 16` | Any option of the encoder; the value is passed as written (`-b:v 5M`, `-x265-params aq-mode=3`). After `-name` the next word is always its value |
| `-q:v N` | Fixed quantiser, as ffmpeg's `-q:v` |
| `-vf GRAPH` | A simple filter chain (one video in, one out, software filters), run on the converted frames right before the encoder. `scale`, `crop` and `pad` may change the output size |
| `-movflags +faststart` | A container option |
| `-an` | No audio in this output |

- Name one preset or one encoder. Without one, `--encode_method` is the starting point. A quality option or a bit rate (`crf`, `qp`, `cq`, `-q:v`, `-b:v`) replaces the preset's quality target, and a preset word replaces the preset's speed setting; an encoder named on its own with no quality option runs its own default rate control, as it does in ffmpeg.
- Nothing is guessed. A bare number is an error (write `crf=16`), an option the encoder does not have is an error with the closest names, and the encoder is opened once at startup with one small test frame, before any model loads, so a wrong value or a container that cannot hold the codec stops there with FFmpeg's message. What depends on the frame size (a `-vf crop=1280:536`, DNxHD's fixed sizes) is checked the same way once the run knows its output size, still before any model loads; the standalone modes (`--depth`, `--stabilize`, `--moblur`, ...) report it when the output is opened. Hardware encoders (`*_nvenc`, `*_qsv`, `*_amf`) are checked for names only and open when the first frame arrives.
- TAS still decides everything outside the encoder, and these are refused with the flag to use instead: `-r` (`--interpolate`, `--slowmo`), `-s` (`--resize`), `-ss`/`-to`/`-t`/`-frames:v` (`--inpoint`, `--outpoint`), `-i`, `-f`, `-map`, `-pass`, `-tag:v`, `-bsf:v`, `-metadata`, `-force_key_frames`, `-vsync`/`-fps_mode`, `-filter_complex`, `-sws_flags`, every audio and subtitle option (`-c:a`, `-b:a`, `-sn`, ...) and a trailing output file name. Filters that add, drop or retime frames (`fps`, `minterpolate`, `mpdecimate`, `select`, `trim`, `setpts`, `tpad`, `loop`, `reverse`, `zoompan`, `tile`, `palettegen`, deinterlacers, ...) are refused too.
- `--bit_depth` still decides whether frames are 8-bit or 16-bit. A 10-bit format with `--bit_depth 8bit` works and prints a note that `--bit_depth 16bit` carries full precision; a format you name is never changed. With no format named, a preset keeps its own (10-bit at `--bit_depth 16bit`), and a plain encoder gets `yuv420p` (`yuv420p10le` at 16-bit) or the nearest format it takes. An encoder that is full range by nature (`mjpeg`) gets its own full-range format (`yuvj420p`).
- Colour: YUV outputs are converted to and tagged BT.709 (or BT.2020 for such a source), a full-range format (`yuvj420p`, `-color_range pc`) is tagged full range, RGB formats are tagged RGB, gray formats are left alone, and your own `-colorspace`, `-color_primaries`, `-color_trc`, `-color_range` win.
- Output name: without an extension in `--output`, `gif` writes `.gif`, ProRes, DNxHD, CineForm and QuickTime Animation write `.mov`, H.264/HEVC/AV1/VP9 keep the input's container where it can hold them (else `.mp4`), and every other encoder (`ffv1`, `utvideo`, `huffyuv`, ...) writes `.mkv`. A container option picks a container that has it: with `-movflags +faststart` an `.mkv` input writes `.mp4`. The encoder is never swapped for another one to fit a `.webm` or `.gif` output name.
- `--segment` (always ProRes 4444), `--autoclip` and single-image inputs ignore the string with a note. `--depth` keeps a `gray*` format you name and otherwise uses its usual gray format.

In a JSON config it is the `"custom_encoder"` key:

```json
{
  "input": "episode.mkv",
  "chain": ["upscale span"],
  "custom_encoder": "libx265 10bit crf=16 slow -vf hqdn3d"
}
```

---

## 🧰 Setup and utility flags

| Parameter | Type | Description |
|-----------|------|-------------|
| `--list_methods [capability]` | optional str | **List the methods of one capability** (`--list_methods upscale`) or, with no value, of every capability, grouped by backend, then exit. It lists every method TAS knows; whether one runs depends on your hardware and installed profile |
| `--download_requirements [profile]` | optional str | **Install the dependencies** of a profile: `windows-cuda`, `windows-lite`, `windows-rocm`, `linux-cuda`, `linux-lite`, `linux-rocm`, `macos-mps` or `macos-lite`. With no value it asks which one (or picks from your hardware when there is no terminal; a ROCm profile must be named). On Windows and Linux it also installs FFmpeg into `ffmpeg_shared/` |
| `--cleanup` | flag | **Uninstall the dependencies** of the installed profile (or of the one detected from the hardware) |
| `-v`, `--version` | flag | Print the TAS version and exit |
| `-h`, `--help` | flag | Print every option and exit |

Model weights are downloaded on demand the first time a method runs, so there is no separate download step.

---

## 🧭 Stages and values

The stages of the chain are `--restore`, `--upscale`, `--interpolate`, `--smooth_dedup` and `--resize`. They run in the order you type them. Every stage except `--smooth_dedup` may be typed any number of times, and each one takes its own settings as values right after the flag:

```bash
tas --input video.mp4 \
  --resize 720p --upscale span --resize 1440p --interpolate rife4.26 \
  --upscale shufflecugan --interpolate 3x --restore scunet nafnet anime1080fixer
```

This runs, in order: resize to 720p → upscale with `span` (2x) → resize to 1440p → interpolate with `rife4.26` (2x) → upscale with `shufflecugan` (2x) → interpolate 3x (still `rife4.26`, carried over from the previous `--interpolate`) → restore with `scunet`, then `nafnet`, then `anime1080fixer`. The output runs at 6x the source frame rate. At startup TAS prints the resolved chain. The `span` upscale already hands on 1440p frames, so the 1440p resize changes nothing: the line marks it `(no-op)` and it is skipped:

```
Order: resize 720p → upscale span → resize 1440p (no-op) → interpolate rife4.26 2x → upscale shufflecugan → interpolate rife4.26 3x → restore scunet nafnet anime1080fixer
```

### Values

A stage flag takes zero or more values, up to the next option. The `=` form (`--upscale=span`) gives exactly one value. The order of the values does not matter. Each value is read as one of these forms:

| Stage | Method name | Factor `2x` | Percent `40%` | Bare number `40` | Size | `key=value` | Words |
|-------|-------------|-------------|---------------|------------------|------|-------------|-------|
| `--restore` | one or more restore methods, run in the order given (one stage) | - | - | - | - | `method=` (repeatable), `strength=` (`temporalfix`) | - |
| `--upscale` | an upscale method, or a custom model file path | factor (2, 3, 4) | - | factor | - | `method=`, `factor=`, `model=`, `batch=` | - |
| `--interpolate` | an interpolation method | factor | - | factor | - | `method=`, `factor=`, `ensemble=`, `dynamic_scale=`, `static_step=`, `resample=` | `ensemble`, `dynamic_scale`, `static_step`, `resample` (= `resample=2`) |
| `--smooth_dedup` | an interpolation method or a detection method | factor | sensitivity | **error**: ambiguous, write `2x` or `40%` | - | the interpolate keys, `detector=`, `sens=`, `max_span=`, `max_diff=` | as `--interpolate` |
| `--resize` | - | scale | scale (`50%` = 0.5) | scale below 16; 16 or more is an **error**: ambiguous, write `1080p` or `1080x` | `WxH`, `Np`, `4k`, `8k` | `size=`, `scale=` | - |

A `-` means that form is an error for that stage.

- **Method names** match exactly and are always one value. `--interpolate rife 4.26` is an error ("did you mean 'rife4.26'"), never "rife" plus a factor of 4.26. `--smooth_dedup` tells an interpolation method from a detection method by name; the two lists never overlap.
- **Factors** are written `2x`, `x2`, `2.5x` (the `x` is case-insensitive). Numbers are plain decimals: `1e3`, `inf`, `nan`, `1_000` and signed values such as `-2x` are refused.
- **Ranges** are checked per stage: sensitivity 0-100 (a value on the stage flag; `--smooth_dedup_sens` accepts what it always did), upscale factor 2, 3 or 4, upscale `batch=` 1-16, interpolation factor at least 1 (1 only does something on `--smooth_dedup` or with `resample=`), `resample=` 0-6 passes. A bare number right after the word `resample` (`resample 3`) is an error: write `resample=3` for passes or `3x` for the factor.
- **Bool settings** are a bare word (`ensemble`) or `ensemble=true` / `ensemble=false` (also `yes`/`no`, `1`/`0`).
- **One setting per flag:** `--interpolate 2x 4x` or `--upscale span method=cyte` is an error. The same value twice is fine. To run a second stage, type the flag again.
- **Custom models:** a value containing `/` or `\`, or ending in `.pt`, `.pth`, `.ckpt`, `.safetensors` or `.onnx`, is a custom model path for `--upscale` and must exist (`model=PATH` does the same). Quote paths with spaces.
- **Errors name the stage** (`upscale #2`), the value and the closest matches, e.g. `interpolate #1: unknown value 'rife'. Did you mean 'rife4.26'? A method name is one value; do not split it with a space.`

### Resize

| Value | Meaning |
|-------|---------|
| `1920x1080` | exactly that size |
| `1440p` | height 1440; the width keeps the aspect ratio of the frames this stage receives (`round(w * 1440 / h / 2) * 2`) |
| `4k`, `8k` | `2160p`, `4320p` |
| `0.5`, `0.5x`, `50%`, `scale=0.5` | scale both sides: the width is rounded to an even number and the height follows from it through the aspect ratio; at least 16 |

- Typed sizes (`W`, `H` and `N` of `Np`) must be even and at least 16. A scale must be above 0. A bare `--resize` with no target is an error.
- A `--resize` that is the **first** stage is done by the decoder; it is bit-identical to the removed `--resize --resize_factor`. Any other `--resize` resizes in the chain (bicubic, antialiased when either side shrinks).
- A resize to the size the stage already receives is skipped.
- Resize does not carry over: every `--resize` needs its own target.
- The standalone capabilities (`--depth`, `--segment`, `--obj_detect`, `--autoclip`, `--stabilize`, `--moblur`) take at most one `--resize`, applied when decoding.

### Repeating a stage

- A repeated stage without values reuses the settings of the previous stage of the same kind: `--upscale maxine-high 4x --interpolate --upscale` runs `maxine-high` 4x twice.
- Values given on the repeat replace only those settings: in `--interpolate rife4.26 --interpolate 3x`, the second stage keeps `rife4.26`.
- A repeat inherits what the previous stage asked for, and each stage is then checked on its own: in `--interpolate rife4.26-tensorrt --dynamic_scale --interpolate rife4.26`, `dynamic_scale` is dropped (with a warning) on the TensorRT stage and kept on the second.
- A plain `--interpolate` after a `--smooth_dedup` that has values of its own reuses its interpolation settings (method, factor, `ensemble`, ...), not its detection settings.
- A repeated `--restore` reuses the whole method list (and its `strength=`).
- `resample=` does not carry over: only the first interpolation may resample (`--interpolate rife4.26 resample=2 --interpolate 2x` resamples once, then interpolates twice).
- An `--upscale` that names its own method does not reuse a previous custom model.
- Each stage loads its own model, so VRAM adds up.
- Stages are named `upscale`, `upscale#2`, ... in the log; error messages say `upscale #2 (span)`.
- The output name gets one suffix per stage, grouped by kind (resize, smooth dedup, interpolate, resample, upscale, restore) and in chain order within a kind: `--interpolate --interpolate 3x` gives `-Int2-Int3`, a resize adds its target (`-Resize1440p`) and a resampling stage its passes (`-Resample2`).

### Long flags

`--restore_method`, `--restore_strength`, `--upscale_method`, `--upscale_factor`, `--upscale_batch`, `--custom_model`, `--interpolate_method`, `--interpolate_factor`, `--ensemble`, `--dynamic_scale`, `--static_step`, `--interpolate_resample` and `--smooth_dedup_method`/`_sens`/`_max_span`/`_max_diff` keep working:

- A long flag applies to the **last stage of its kind typed before it**. `--interpolate_method`, `--interpolate_factor`, `--ensemble`, `--dynamic_scale` and `--static_step` apply to the last `--interpolate` or `--smooth_dedup`; `--smooth_dedup_method`, `--smooth_dedup_sens`, `--smooth_dedup_max_span` and `--smooth_dedup_max_diff` apply only to `--smooth_dedup`; `--custom_model` and `--upscale_batch` apply to `--upscale`.
- Typed **before every stage of its kind**, it is the default for all of them (`--interpolate_resample`: for the first interpolation only). Typed there twice, the last one wins, as before.
- With **no stage of its kind** at all, a method, factor or sensitivity flag adds one stage where it is typed, as before: `--upscale_method span` alone upscales. `--custom_model`, `--upscale_batch`, `--ensemble`, `--dynamic_scale`, `--static_step` and `--interpolate_resample` never add a stage (`--interpolate_resample` with no interpolation warns and is ignored).
- A long flag that disagrees with a value given on its stage, or with another long flag applied to the same stage, is an error. Equal values are fine.
- **Precedence** for each setting: a value on the stage flag > a long flag applied to that stage > the previous stage of the same kind > a long flag typed before every stage of its kind > the built-in default.

| Command | Runs |
|---------|------|
| `--upscale maxine-high --upscale_factor 4` | `maxine-high` 4x |
| `--upscale_factor 4 --upscale maxine-high --upscale maxine-ultra` | `maxine-high` 4x, then `maxine-ultra` 4x |
| `--upscale maxine-high --upscale_factor 4 --upscale maxine-ultra` | `maxine-high` 4x, then `maxine-ultra` 4x (the factor carries over) |
| `--upscale maxine-high --upscale maxine-ultra --upscale_factor 4` | `maxine-high` 2x, then `maxine-ultra` 4x |
| `--upscale 2x --upscale_factor 4` | error: factor given twice |
| `--interpolate_method rife4.26 --upscale` | interpolate with `rife4.26`, then upscale (the long flag added the stage where it was typed) |

### Smooth dedup

- `--smooth_dedup` is an interpolation stage that interpolates across duplicate frames. A chain has at most one, and it must be the first interpolation, because its gaps are measured in source frames.
- It takes interpolation and detection values: `--smooth_dedup rife4.26 2x mse 20%` (or `sens=20`). A bare number is refused, because it could mean either.
- Without interpolation values of its own it takes over a single plain `--interpolate`, whatever long flags were typed around them, so `--interpolate rife4.26 --smooth_dedup` and `--smooth_dedup --ensemble --interpolate rife4.26` are still one interpolation, as before. For two, give `--smooth_dedup` a value: `--smooth_dedup 1x --interpolate 2x`. It runs where `--smooth_dedup` was typed; smooth-dedup long flags alone (`--smooth_dedup_sens 20`) do not move a typed `--interpolate`.
- With two or more plain `--interpolate`, put the method and factor of the smooth interpolation on `--smooth_dedup` itself: `--smooth_dedup rife4.26 2x --upscale --interpolate 2x`.
- It turns `--dedup` off, with a warning. Its duplicate detector always runs first, on decoded frames.

### Order notes

- `--scenechange` is a modifier, not a stage. It runs before the first upscale or interpolation (a resize does not count).
- A stage after `--upscale` (or an enlarging `--resize`) works on the larger frames, and a stage after `--interpolate` works on every interpolated frame.
- The output frame rate is the source rate times every interpolation factor (`--interpolate --interpolate 3x` = 6x); `--slowmo` keeps the source rate.
- Motion blur, depth, segmentation, object detection, stabilization, autoclip and `--dedup` run outside the frame loop and have no place in the chain.
- Frontends that build a command line or a `--json` file must emit the stages in the order the user chose.

### Shells

- In a Windows `.bat`/`.cmd` file, `%` must be written `%%`: `--smooth_dedup 40%%`. `sens=40` needs no escaping and works in every shell.
- Quote values with spaces: `--upscale "D:/my models/4x_custom.pth"`.

### Removed flags

| Removed | Use instead |
|---------|-------------|
| `--resize --resize_factor 0.5` | `--resize 0.5`. Typed first, it is the same decoder resize, bit-identical. |
| `--output_scale 2560x1440` | `--resize 2560x1440` typed last. It resizes in the chain (bicubic) instead of in the encoder (bilinear). Standalone capabilities take one `--resize` at decode instead; they no longer scale in the encoder. |
| `--resize` with no value | `--resize <target>` |
| `--scenechange_method mse-cuda` | `--scenechange mse-cuda` |
| `--half` / `--half False` | `--precision fp16` / `--precision fp32` |

Using a removed flag stops with a message naming its replacement. The JSON keys `output_scale`, `resize_factor`, `half` and `"resize": true/false` do the same.

### Examples

```bash
# Two upscalers, one after the other
tas --input in.mp4 --upscale span --upscale shufflecugan

# Downscale a 4K source before upscaling (done by the decoder)
tas --input in.mp4 --resize 1080p --upscale span

# Final size, the replacement for --output_scale
tas --input in.mp4 --upscale span --interpolate rife4.26 --resize 2560x1440

# Interpolate twice: 2x, then 3x on the result (6x in total)
tas --input in.mp4 --interpolate rife4.26 --interpolate 3x

# Re-time anime on twos without duplicate detection (resample only, same frame rate), then double it
tas --input in.mp4 --interpolate rife4.26 1x resample=2 --scenechange --interpolate 2x

# Smooth the motion of anime on twos (2x), then double it again: 4x the source frame rate
tas --input in.mp4 --smooth_dedup rife4.26 --interpolate 2x

# Restore before and after upscaling, three restore stages
tas --input in.mp4 --restore deh264_real --upscale span --restore scunet --restore anime1080fixer

# DirectML restore, then a resize
tas --input in.mp4 --restore scunet-directml --resize 0.5

# key=value form, any order
tas --input in.mp4 --interpolate factor=2.5 method=rife4.26 ensemble

# A custom model, with a long flag as the default for every upscale
tas --input in.mp4 --upscale_factor 4 --upscale "D:/models/4x_custom.pth" --upscale maxine-high

# The long-flag spelling still works and means the same as before
tas --input in.mp4 --interpolate --interpolate_method rife4.26 --interpolate_factor 3
```

---

## 📄 JSON config files

`--json <path>` loads options from a JSON file instead of the command line. It must be supplied alone (no other CLI flags); the script refuses to mix JSON with other CLI arguments. Unknown keys are reported and ignored. The key order in the file is the processing order, the same rule as the command line. A key that carries its default value takes no place in the order.

`"chain"` describes the stages with the command line's value grammar, one string per stage, in processing order. The first word is the stage (`restore`, `upscale`, `interpolate`, `smooth_dedup`, `resize`; `dedup` is not a stage and is refused), the rest are its values. Entries are split like a shell line, so quote paths with spaces:

```json
{
  "input": "episode.mkv",
  "chain": ["resize 1440p", "upscale span", "interpolate rife4.26 3x", "upscale \"D:/my models/4x.pth\"", "restore scunet nafnet"],
  "encode_method": "x265_10bit"
}
```

- `temporalfix`'s strength goes on its entry, `"restore temporalfix strength=1.5"`; without `"chain"` it is the `"restore_strength"` key (`"restore": true, "restore_method": ["temporalfix"], "restore_strength": 1.5`).
- `"chain"` cannot be combined with a per-stage key (`upscale`, `upscale_method`, `upscale_factor`, `upscale_batch`, `custom_model`, `interpolate*`, `ensemble`, `dynamic_scale`, `static_step`, `smooth_dedup*`, `restore*`, `resize`); put those values on the entries instead. Global keys (`precision`, `slowmo`, `scenechange`, encode options, ...) are fine.
- An empty list means no frame-loop stages. A non-string or empty entry, or an unknown stage name, is an error naming the entry's index (`"chain"[2]`).
- `"interpolate_resample"` configures the first interpolation, the smooth-dedup one included, where it is an error. A front end must send `0` (or leave the key out) while `--smooth_dedup` is selected; with no interpolation at all a non-zero value only warns.
- Without `"chain"`, the key-order form below works as before: one stage per kind. `"resize": "1440p"` (or `0.5`) is a resize stage at that key's position; `"resize": true/false`, `"output_scale"`, `"resize_factor"` and `"half"` (now `"precision": "fp16"` or `"fp32"`) were removed and stop with a message.
- `"scenechange"` takes `true` or a detector name (`"scenechange": "transnetv2"`). The `"scenechange_method"` key was removed and stops with a message.

> A JSON key only turns a capability on when its value **differs from the default**. `{"upscale_method": "span"}` enables upscaling; `{"upscale_method": "shufflecugan"}` (the default) does not — say `"upscale": true` for that. And a capability the file names explicitly wins: `"upscale": false` alongside `"upscale_method"` stays off. A `null` value keeps that option's default; on a switch (`"upscale"`, `"moblur"`, ...) it means off.

---

## ❓ Troubleshooting

<details>
<summary><b>💾 Out of GPU memory</b></summary>

1. **Work on smaller frames:** put `--resize 0.5` (or `--resize 720p`) before `--upscale`.
2. **Keep `--precision fp16`** (the default); `fp32` needs more memory.
3. **Use a lighter model:** the `-lite` RIFE variants, `shufflecugan` or `cyte` for upscaling.
4. **Use fewer stages:** every stage loads its own model, so VRAM adds up.
5. **Lower `--upscale_batch`, `--depth_batch`, `--segment_batch`** back to 1, and `--depth_window` for the `video_*` depth methods.
6. **Close other GPU applications.**

</details>

<details>
<summary><b>🐌 Slow processing</b></summary>

1. **Use a faster backend:** `-kernel` (RTX 30+) or `-tensorrt` on NVIDIA. The first TensorRT run builds an engine and is slow; later runs are not.
2. **Use a hardware encoder:** `--encode_method nvenc_h264` / `nvenc_h265` when the CPU encoder is the limit.
3. **Try `--decode_method nvdec`** on NVIDIA to free the CPU.
4. **Use a lighter model** (`rife4.22-lite`, `shufflecugan`).
5. **Update the GPU driver.**
6. **Measure with `--benchmark`**, which runs without writing an output, and test on a short range with `--inpoint`/`--outpoint`.

</details>

<details>
<summary><b>❌ A model does not load or download</b></summary>

1. **Check the connection:** weights download the first time a method runs.
2. **An interrupted download retries by itself.** If a model still fails to load, delete its folder under `weights/` to get a fresh copy and rebuild any cached TensorRT engine.
3. **Check the method name:** `tas --list_methods <capability>` prints the exact names; a typo gets a "did you mean" suggestion.
4. **Check the backend fits the hardware**, see [Hardware and backends](#-hardware-and-backends).
5. **Reinstall the dependencies:** `tas --download_requirements`.

</details>

<details>
<summary><b>🎨 The output does not look right</b></summary>

1. **Melted frames at scene changes:** add `--scenechange`.
2. **Wobbling text, HUD or subtitles when interpolating:** protect them with `--mask`.
3. **Anime still stutters after interpolation:** it is animated on twos; use `--smooth_dedup` or `resample=2`.
4. **Banding or blocky gradients:** use a 10-bit encoder (`x264_animation_10bit`, `x265_10bit`), optionally with `--bit_depth 16bit`.
5. **Flicker on slow pans with fp16:** try the `-kernel` method or `--precision fp32`.
6. **Noisy or compressed source:** add a `--restore` stage before `--upscale`.

</details>

<details>
<summary><b>⚠️ "Nothing happened" or a flag was ignored</b></summary>

1. **"No processing methods specified":** add at least one stage or capability (`--upscale`, `--interpolate`, `--depth`, ...).
2. **A stage was ignored:** a standalone capability (`--depth`, `--segment`, `--moblur`, ...) was also on; see [How a command is built](#-how-a-command-is-built).
3. **A removed flag:** `--output_scale`, `--resize_factor`, `--half`, `--scenechange_method` and the `<method>_nelux` encoder names stop with the replacement to use; see [Removed flags](#removed-flags).
4. **Read the yellow warnings and the `Order:` line** at startup: they say what TAS changed and which stages will run. (Standalone capabilities print no `Order:` line.)
</details>

---

<div align="center">

[![Discord](https://img.shields.io/discord/1041502781808328704?style=for-the-badge&logo=discord&logoColor=white&label=Join%20Discord&color=5865F2)](https://discord.gg/hwGHXga8ck)
[![GitHub](https://img.shields.io/github/stars/NevermindNilas/TheAnimeScripter?style=for-the-badge&logo=github&label=Star%20on%20GitHub&color=yellow)](https://github.com/NevermindNilas/TheAnimeScripter)

**Need more help?** Join the [Discord community](https://discord.gg/hwGHXga8ck).

</div>
