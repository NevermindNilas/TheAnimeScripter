<div align="center">

# 📋 TheAnimeScripter Parameters Guide

#### _Complete reference for AI video enhancement parameters_

[![Parameters](https://img.shields.io/badge/Parameters-Complete%20Guide-blue?style=flat-square)](PARAMETERS.md)
[![Examples](https://img.shields.io/badge/Examples-Ready%20to%20Use-green?style=flat-square)](#usage-examples)
[![Troubleshooting](https://img.shields.io/badge/Help-FAQ%20Available-orange?style=flat-square)](#troubleshooting--faq)

</div>

---

## 📖 Table of Contents

- [🚀 Quick Start Guide](#-quick-start-guide)
- [⚙️ Prerequisites & System Requirements](#️-prerequisites--system-requirements)
- [🎯 Core Workflow Examples](#-core-workflow-examples)
- [📋 Parameter Reference](#-parameter-reference)
  - [📁 Input & Output Configuration](#-input--output-configuration)
  - [🎬 Video Processing Options](#-video-processing-options)
  - [🤖 AI Enhancement Features](#-ai-enhancement-features)
  - [⚡ Performance & Hardware Settings](#-performance--hardware-settings)
  - [🔧 Advanced Configuration](#-advanced-configuration)
- [🎯 Model Selection Guide](#-model-selection-guide)
- [🎞️ Encoding & Output Options](#️-encoding--output-options)
- [🧭 Stages and values](#-stages-and-values)
- [📄 JSON Config Files](#-json-config-files)
- [❓ Troubleshooting & FAQ](#-troubleshooting--faq)
- [💡 Complete Usage Examples](#-complete-usage-examples)

---

## 🚀 Quick Start Guide

> **New to TAS?** Start here for the fastest path to enhancing your videos!

### 🎬 Common Workflows

<table>
<tr>
<td width="50%">

**🎯 Basic Anime Upscaling**
```bash
./python.exe ./main.py --input video.mp4 --upscale
```
*Enhances resolution 2x with anime-optimized AI*

**⚡ Smooth Motion Enhancement**
```bash
./python.exe ./main.py --input video.mp4 --interpolate
```
*Creates buttery-smooth 60fps from 30fps*

</td>
<td width="50%">

**🎨 Complete Enhancement**
```bash
./python.exe ./main.py --input video.mp4 \
  --interpolate --upscale
```
*Full AI enhancement with 4K output*

**🔧 Custom Quality**
```bash
./python.exe ./main.py --input video.mp4 \
  --interpolate_method rife4.25 \
  --upscale_method span-tensorrt
```
*High-end processing with latest models — auto-enables features when method is specified*

</td>
</tr>
</table>

### 📊 Feature Difficulty Levels

| Level | Features | Use Case |
|-------|----------|----------|
| 🟢 **Beginner** | `--upscale`, `--interpolate` | Basic enhancement, anime upscaling |
| 🟡 **Intermediate** | `--restore`, `--dedup` | Quality optimization, batch processing |
| 🔴 **Advanced** | TensorRT models, 10-bit encoders, model chaining | Professional workflows, maximum performance |

### 🚀 Auto-Enable Feature

TheAnimeScripter now automatically enables processing features when you specify their method! Instead of:
```bash
--interpolate --interpolate_method rife4.25 --upscale --upscale_method span-tensorrt
```

You can now simply use:
```bash
--interpolate_method rife4.25 --upscale_method span-tensorrt
```

Or give the method as a value on the stage flag itself:
```bash
--interpolate rife4.25 --upscale span-tensorrt
```

The `--upscale` and `--interpolate` flags are **automatically enabled** when their corresponding `*_method` arguments are provided. This applies to all 8 processing operations:
- `--upscale_method` → auto-enables `--upscale`
- `--interpolate_method` → auto-enables `--interpolate`
- `--dedup_method` → auto-enables `--dedup` (a run of its own, see [Deduplication](#-deduplication))
- `--smooth_dedup_method` → auto-enables `--smooth_dedup` (which in turn enables `--interpolate` and disables `--dedup`)
- `--restore_method` → auto-enables `--restore`
- `--segment_method` → auto-enables `--segment`
- `--segment_mask` → auto-enables `--segment`
- `--depth_method` → auto-enables `--depth`
- `--obj_detect_method` → auto-enables `--obj_detect`

---

## ⚙️ Prerequisites & System Requirements

### 🖥️ Minimum Requirements

<table>
<tr>
<td width="50%">

**🔧 Hardware**
- **GPU:** GTX 1060 6GB / RX 580 8GB / Apple Silicon (M1+)
- **RAM:** 8GB+ (16GB recommended)
- **Storage:** 2GB free space for models
- **OS:** Windows 10/11, Linux, macOS (Apple Silicon)

</td>
<td width="50%">

**📦 Software**
- **Python:** 3.14 ( automatically bundled by TAS )
- **FFmpeg:** only for YouTube URL inputs ( downloaded by TAS on first use; Homebrew on macOS )
- **GPU Drivers:** Latest NVIDIA/AMD drivers

</td>
</tr>
</table>

### 🚀 Recommended Hardware by Use Case

| Use Case | GPU | RAM | Notes |
|----------|-----|-----|-------|
| **1080p Anime** | RTX 3060 | 16GB | Good balance of speed/quality |
| **TensorRT Optimization** | RTX Series | 16GB+ | Best performance gains |
| **4K & Complex Workflows** | RTX 3090/4090/5090 | 32GB+ | Handles high-res and multi-model |
| **macOS** | Apple Silicon (M1+) | 16GB+ | `-mps` methods; unified memory is shared with the system |

> **💡 Performance Tip:** TensorRT models offer 2-3x speed improvements but require RTX GPUs

### 🧩 Backend Availability

| Backend | Suffix | Hardware | Covers |
|---------|--------|----------|--------|
| **CUDA** | *(none)* | NVIDIA | Everything except object detection (ONNX-only) |
| **ROCm** | `-rocm` | AMD (Linux, Windows; HIP) | Upscale, interpolate, restore, dedup, scene-cut, segment, depth, motion blur, autoclip (transnetv2, omnishotcut), stabilize (dut) — eager, no CUDA graphs |
| **Kernel** | `-kernel` | NVIDIA RTX 30 series or newer (Windows, Linux) | Upscale (`shufflecugan`, `cyte`, `span`, `open-proteus`, `aniscale2`, `fallin_soft`, `fallin_strong`), restore (`real-plksr`, `anime1080fixer`, `deh264_real`, `deh264_span`, `hurrdeblur`, `dehalo`), interpolate (every CUDA RIFE method, `rife_elexor`, `distildrba`, `distildrba-lite`) |
| **TensorRT** | `-tensorrt` | NVIDIA RTX | Upscale, interpolate, restore, depth, segment, object detection, autoclip, scene-cut, motion blur |
| **DirectML** | `-directml` | AMD / Intel / NVIDIA (Windows) | Upscale, interpolate, restore, depth, segment, object detection, autoclip, scene-cut, motion blur |
| **OpenVINO** | `-openvino` | Intel CPU/GPU/NPU (Windows; runs on the CPU on Linux, where no Python 3.14 `onnxruntime-openvino` wheel exists) | Upscale, interpolate, restore, depth, object detection |
| **NCNN** | `-ncnn` | Vulkan / low-power (AMD, Intel, NVIDIA) | Interpolate (RIFE), upscale (`shufflecugan`, `span`). Runs on the best GPU in the machine and tiles frames that do not fit its memory |
| **MPS** | `-mps` | Apple Silicon | Upscale, interpolate, restore, depth, motion blur |

> **⚙️ Kernel note:** a `-kernel` method runs the same `.pth`/`.safetensors` weights as its CUDA method on the hand-written CUDA kernels of the `tas-kernels` package (installed by the `windows-cuda` and `linux-cuda` profiles). There is no engine build and nothing extra to download. Output matches the CUDA method to within its own fp16/TF32 rounding. On a GPU older than the RTX 30 series, or without the package, the stage warns and runs the CUDA method instead. `--custom_model` works with a `-kernel` upscale method when the file is a Compact (24 or 64 features), SPAN, Real-CUGAN 2x / ShuffleCUGAN or RealPLKSR (non-DySample) model, 1x to 4x; any other architecture is refused with a message. An interpolate `-kernel` method runs TAS's fast RIFE path (per-pair encode, per-frame flow) and keeps warp coordinates, flow and the final blend in fp32 in both precisions, so it does not flicker on slow pans the way the fp16 CUDA and TensorRT paths can; RTX 3090, 1080p fp16, 2x: 1.8x (`rife4.6`) to 4.1x (`rife4.26-ultra`) the `-tensorrt` method's speed, 5.4x for `distildrba`. `--ensemble`, `--dynamic_scale` and `--static_step` are not implemented by the kernels: with any of them the stage warns and runs the CUDA method. `--moblur_method rife4.6-kernel` / `rife4.25-kernel` run motion blur's samples on the same kernels, under the same fallbacks.
>
> **🎮 ROCm note:** install the `linux-rocm` or `windows-rocm` profile (`python main.py --download_requirements windows-rocm`) for AMD HIP torch. `-rocm` shares `.pth` weights with CUDA and runs eager (no graphs/CUDA-graph windowing). TensorRT and Maxine stay NVIDIA-only. `windows-rocm` (experimental) installs AMD's torch build plus the kernels for the GPU target it detects; set `ROCM_BOOTSTRAP_FORCE_GFX_ARCH` (e.g. `gfx1100` for an RX 7900, `gfx1201` for an RX 9070) if detection fails or picks the wrong GPU.
>
> **🍎 macOS note:** `-mps` has no path yet for segmentation, object detection, autoclip, deduplication (the default `block` detector runs wherever the frame is), stabilization, or scene-cut detection. Those run on their CPU variants (`ssim`, `mse`, `pyscenedetect`) or are unavailable.

---

## 🎯 Core Workflow Examples

### 🎬 Anime Enhancement Workflows

<details>
<summary><b>📺 TV Anime → Theatrical Quality</b></summary>

```bash
# Standard anime enhancement
./python.exe ./main.py --input anime_episode.mp4 \
  --upscale --upscale_method shufflecugan-tensorrt \
  --interpolate --interpolate_method rife4.22-tensorrt \
  --encode_method x264_animation_10bit
```
**What it does:** Upscales, smooths motion, optimizes for anime
</details>

<details>
<summary><b>🎥 Old Anime Restoration</b></summary>

```bash
# Comprehensive restoration
./python.exe ./main.py --input old_anime.mp4 \
  --upscale --upscale_method shufflecugan-tensorrt \
  --restore --restore_method anime1080fixer-tensorrt autocas \
  --interpolate --interpolate_method rife4.25 \
```
**What it does:** Restores quality, removes noise, enhances details, smooths motion
</details>

### 🎮 Gaming & Live Action

<details>
<summary><b>🎮 Gaming Footage Enhancement</b></summary>

```bash
# Gaming content optimization
./python.exe ./main.py --input gameplay.mp4 \
  --upscale --upscale_method open-proteus-tensorrt \
  --interpolate --interpolate_method rife4.25-tensorrt \
  --restore --restore_method autocas \
  --encode_method x264_animation
```
**What it does:** Enhances motion and detail for gaming footage
</details>

---

## 📋 Parameter Reference

### 📁 Input & Output Configuration

#### Core I/O Parameters

| Parameter | Type | Default | Description | Example |
|-----------|------|---------|-------------|---------|
| `--input` | str | - | **Input video path(s)** - Supports multiple files separated by `;` | `video.mp4` or `vid1.mp4;vid2.mp4` |
| `--output` | str | auto | **Output path** - Auto-generates if not specified | `enhanced_video.mp4` |
| `--json` | str | - | **Path to JSON configuration file** (loads options from JSON; when used it must be used alone without additional CLI arguments) | `config.json` |

#### Supported Input Formats
```
Video (written and read): .mp4, .mkv, .mov, .avi, .webm, .gif, .m4v
Video (read only):        .m2ts, .mts, .mpg, .mpeg, .m2v, .flv, .wmv, .ogv
Images: a single .png, a folder of numbered frames, or a pattern like frames_%05d.png (any start number)
Batch: .txt (one file path per line; a relative path is looked up next to the list, then in the working directory)
URLs: YouTube (youtube.com and its subdomains, youtu.be)
```

A read-only container is decoded normally, but the output is written as `.mp4`
unless `--output` names something else — the default encoder cannot mux into
ASF/FLV/MPEG-1. Pointing `--input` at a folder picks up every format above; any
other media file in that folder is named in a warning rather than skipped in
silence. `.ts` is deliberately not scanned (it is TypeScript at least as often
as MPEG-TS) — pass such a file directly with `--input` to process it.

#### Input Examples

<details>
<summary><b>📁 Multiple Files Processing</b></summary>

```bash
# Method 1: Semicolon separated
--input "C:\Videos\anime1.mp4;C:\Videos\anime2.mp4"

# Method 2: Text file batch
--input "C:\batch_list.txt"

# Contents of batch_list.txt:
C:\Videos\episode1.mp4
C:\Videos\episode2.mp4
C:\Videos\episode3.mp4

# Method 3: Directory processing
--input "C:\Videos\"
```
</details>

<details>
<summary><b>🌐 YouTube Processing</b></summary>

```bash
# Direct YouTube URL
--input "https://www.youtube.com/watch?v=VIDEO_ID"

# With quality selection (handled automatically)
./python.exe ./main.py --input "https://youtu.be/VIDEO_ID" --upscale
```
</details>

---

### 🎬 Video Processing Options

#### Time Range Control

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--inpoint` | float/str | 0 | 0+ | **Start** in seconds (e.g. `60`), or frames with an `f` suffix (e.g. `100f`) |
| `--outpoint` | float/str | end | 0+ | **End (exclusive)** in seconds (e.g. `90`), or frames with an `f` suffix (e.g. `500f`). `0` means EOF |

```bash
# Process 30 seconds starting from 1 minute
--inpoint 60 --outpoint 90

# Select a range by frame numbers (exact, no fps rounding)
--inpoint 100f --outpoint 500f
```

> **Note:** a range shorter than one frame still yields exactly one frame. It
> used to be read as "no trim at all" and re-encoded the whole file (or, with a
> non-zero `--inpoint`, produced no frames), because the end test rounded to a
> frame index before checking whether a trim had been asked for.

#### Basic Processing Flags

| Parameter | Type | Description | Performance Impact |
|-----------|------|-------------|-------------------|
| `--benchmark` | flag | **Performance testing** - No output, measures speed | None (testing only) |
| `--preview` | flag | **Preview mode** - Serves a live preview at `http://127.0.0.1:5000/` (see `--preview_port`), at output resolution, for every encoder | None while the page is closed; ~2 frames/sec while it is open (~3% at 1080p) |
| `--preview_port` | int | **Preview server port** (default 5000). Port 5000 is heavily contested — Flask/uvicorn dev servers use it, and macOS AirPlay Receiver owns it by default. Left at the default, TAS falls back to an OS-assigned free port and prints the real URL; set explicitly, it reports the port as busy instead of silently moving | None |
| `--ae` | str | **After Effects host string (e.g., "127.0.0.1:PORT")** - Enables AE comms and sets Adobe mode | None |
| `--decode_method` | str | **Decoder backend** - `cpu` (default) or `nvdec`. `nvdec` needs an NVIDIA GPU with NVDEC and falls back to `cpu` automatically if decoding fails | `nvdec` frees CPU for encoding; the GPU decoder is capped around 690fps at 1080p |
| `--low_cpu` | flag | **Lower CPU usage** - On NVIDIA CUDA, the thread feeding the GPU sleeps through most of each wait for a frame instead of busy-waiting on a full core; it learns each wait's length and spins only the last few ms | Steady CPU of a 1080p `span` upscale 110% → 19% of a core at 0.5-1% lower FPS (720p `shufflecugan`: 1.1%); 1080p `rife4.26` uses ~19% less CPU at 0.7% lower FPS (little change at 720p); with x264 on 4 cores, ~1% higher FPS. Applies to every CUDA stream wait in the process; non-NVIDIA backends are unchanged |
| `--detect_ahead` | flag | **Run the duplicate / scene-cut detectors a frame ahead** - With `--smooth_dedup` or `--scenechange` on NVIDIA CUDA, the detectors judge the next frame on their own thread while the interpolation model works on the current one, instead of leaving the GPU idle between them. Output is identical | RTX 3090, 720p: `rife4.26` +3% FPS with `--smooth_dedup`, +2% with `--scenechange`; `rife4.26-kernel` +9% with either. Costs one extra decoded frame and the detectors' working memory alongside the model (+10-60 MB VRAM) and 2-6% more CPU time. Off by default; no effect unless the detector is the chain's first stage (not after a `--restore` or `--upscale`), or on non-NVIDIA GPUs |
| `--profile` | flag | **Developer profiling** - Runs under `torch.profiler` and writes a trace for finding GPU/CPU bottlenecks | Large; profiling only |

---

### 🤖 AI Enhancement Features

### 🆙 Upscaling Parameters

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--upscale` | values | - | method, `2x`/`3x`/`4x`, model path | **AI upscaling stage** — `--upscale span 2x`; repeatable (`--upscale span --upscale` is 4x); see [Stages and values](#-stages-and-values). Also enabled by `--upscale_method` alone |
| `--upscale_factor` | int | 2 | 2, 3, 4 | **Upscale multiplier (minimum 2)**. Every bundled model is 2x; 3x and 4x need a `maxine-*` method or a `--custom_model` of that scale, any other method refuses them before loading |
| `--upscale_method` | str | "shufflecugan" | [see table](#upscaling-models) | **AI model selection** — specifying a non-default method auto-enables upscaling |
| `--custom_model` | str | "" | path | **Custom model file**. Use `.pt`, `.pth`, `.ckpt`, or `.safetensors` with CUDA, ROCm and `-kernel` methods like `shufflecugan`; use `.onnx` with `-directml`, `-openvino`, or `-tensorrt` methods. The `animesr*` and `smovsr*` methods load only their own weights and refuse one |
| `--upscale_batch` | int | 1 | 1-16 | **Frames per upscale model forward** (inline: `batch=N`). Opt-in, CUDA and `-tensorrt` upscalers; see [Batched upscaling](#-batched-upscaling). Binds to the last `--upscale` typed before it; never adds a stage |

> **💡 Tip:** You can now simplify commands by omitting `--upscale` when specifying a method. For example: `--upscale_method span-tensorrt` automatically enables upscaling.

> **⚠️ Backend Match Required:** `--custom_model` must match the selected upscale backend. A custom ONNX model will not load with plain CUDA methods such as `shufflecugan`; use `shufflecugan-directml`, `shufflecugan-openvino`, or `shufflecugan-tensorrt` instead.

#### 📦 Batched upscaling

`--upscale span batch=2` (or `--upscale_batch 2`) runs 2 frames through the model at once instead of one. It is opt-in and off by default: every extra frame costs GPU memory, and whether it is faster depends on the model and the frame size, so try it on your own clips. Frames are always handed on in their original order; the last batch of a clip may be smaller.

**Which methods batch**

| Backend | Methods | Output vs batch 1 |
|---|---|---|
| CUDA (PyTorch) | every plain CUDA upscaler (`shufflecugan`, `cyte`, `span`, `open-proteus`, `aniscale2`, `rtmosr`, `saryn`, `fallin_soft`, `fallin_strong`, `gauss`, `figsr`, `smosr`) and a `--custom_model` loaded on them | may differ slightly (rounding; see below) |
| TensorRT | every `-tensorrt` upscaler except the two that read neighbouring frames, including ArtCNN and a custom `.onnx` | may differ slightly (see below) |

Everything else warns and runs one frame at a time: `-directml`, `-openvino`, `-ncnn`, `-rocm` (and a ROCm/HIP PyTorch install), `-mps`, `-kernel`, `maxine-*`, `animesr*` and `smovsr*` (they read the frames around each frame), and a CUDA method combined with `--compile_mode`. A batch a later `--upscale` inherits from the one before it is dropped with a warning on those methods.

**CUDA: may differ slightly (rounding).** cuDNN may run other kernels for N frames than for one, and those round differently on some frames. Usually that is at most about one fp16 step per value (9.77e-4 on a 0-1 scale, a quarter of an 8-bit level, which the 8-bit output usually hides): `saryn` 1280x720 batch 4 changed 7.7% of the values of one real frame by that much, `fallin_soft` (640x360, batch 4) and `shufflecugan` (642x362, batch 2) the same. On high-frequency patterns it can reach about 2 8-bit levels (`fallin_strong` 1280x720 batch 4: 5.37e-3), while batch N stays as close to the full-precision model as batch 1. Many cells matched batch 1 exactly, `cyte` and real frames for `fallin_strong` among them, but that is not guaranteed. The output is the same every run. At startup the model runs 11 test frames (random, dark, black, white, grey, gradients, smooth noise, mixed within each batch) through the batch and through the one-frame path at your frame size and precision. This catches faults rather than bounding the rounding: if any value differs by more than 0.002 (half an 8-bit level), for example because frames mix inside a batch, or the batch cannot be built (for example out of GPU memory), it tries the next smaller batch, down to 2, then one frame at a time, and says so. With `--precision fp32` on an RTX 30 card or newer, cuDNN's TF32 convolutions round coarser and deep models often fall back this way. When a batch is kept, the run logs once that its output may differ slightly from batch 1. Before an interpolation, such a small difference can move the motion estimate, so single pixels of in-between frames may differ more. The check adds a short startup (longest on heavy models such as `figsr`, and once per size it has to try).

**TensorRT: a separate engine per batch size.** `batch=N` builds and caches its own engine (named with `_b{N}`), next to the batch-1 engine, which is reused unchanged. The first run with a new batch size spends the engine build time again. A hosted model fixed to one frame is widened to N frames when it is loaded. TensorRT may choose other kernels for an N-frame engine, so its output differs from batch 1, the same way another TensorRT version or `--trt_opt_level` does; the run logs this once. Measured on `span-tensorrt` (720p input, batch 4, 30 frames): every frame differs, about half of the pixels by about one 8-bit level on average and up to about 20 levels at edges, yet batch 4 is no farther from the full-precision (fp32) model than batch 1 is (mean difference 0.684 against 0.685 levels). It is repeatable run to run.

**Cost.** GPU memory grows with the batch (the N frames of one batch also share one block until the last is written), host memory by roughly 65-100 MiB at any batch above 1 (measured on CUDA), and startup gets the check (CUDA) or, for TensorRT, an engine build on the first run and a short self-check every run. On CUDA the process thread sleeps while a batch runs, which cut CPU time on `cyte`; TensorRT's was not measured. The Order line shows the batch that was asked for; the warning says when a smaller one was kept. `cyte` at 720p with batch 2 (RTX 3090, fp16, NVENC, with the fused kernels, against batch 1): +2.4% fps, 42% fewer CPU-seconds, +80 MiB VRAM, +63-101 MiB RAM, +0.17 s startup. Other models were not measured.

#### 🎯 Upscaling Models

| Model | Speed | Quality | VRAM | Best For | Acceleration |
|-------|-------|---------|------|----------|--------------|
| **shufflecugan** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | General anime | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **adore** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | General anime (shufflecugan-arch, 2x) | TRT, DML, OpenVINO |
| **fallin_soft** | ⚡⚡⚡ | ⭐⭐⭐⭐ | 2GB | Soft enhancement with denoising | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **fallin_strong** | ⚡⚡⚡ | ⭐⭐⭐⭐ | 2GB | Sharper enhancement with denoising | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **span** | ⚡⚡ | ⭐⭐⭐ | 2GB | High quality anime | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **open-proteus** | ⚡ | ⭐⭐⭐⭐ | 2GB | Maximum quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **aniscale2** | ⚡ | ⭐⭐⭐⭐ | 2GB | Modern anime | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rtmosr** | ⚡⚡⚡⚡ | ⭐⭐ | 2GB | Real-time focus | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **saryn** | ⚡⚡ | ⭐⭐⭐ | 3GB | Anime-focused, balanced quality | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **gauss** | ⚡⚡ | ⭐⭐⭐⭐ | 2GB | DIS-based, quality focus | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **smosr** | ⚡⚡ | ⭐⭐⭐ | 2GB | enhancr DA SmoSR v1 (2x) | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **figsr** | ⚡⚡ | ⭐⭐⭐ | 2GB | enhancr DA FigSR (2x) | CUDA, ROCm, MPS |
| **animesr** | ⚡ | ⭐⭐⭐⭐⭐ | 4GB | High-quality restoration (temporal, uses the next frame) | CUDA, ROCm, TRT, DML, OpenVINO |
| **smovsr** | ⚡ | ⭐⭐⭐⭐ | 3GB (720p) | umzi's anime compression-removal video upscaler (2x, bidirectional: reads up to 11 frames ahead) | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **artcnn_c4f16** / `_dn` / `_ds` | ⚡⚡⚡⚡ | ⭐⭐ | <2GB | Luma-only 2x, very light | TRT, DML, OpenVINO |
| **artcnn_c4f32** / `_dn` / `_ds` | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | Luma-only 2x, `_dn` denoises, `_ds` de-sharpens | TRT, DML, OpenVINO |
| **artcnn_r8f64** | ⚡⚡ | ⭐⭐⭐⭐ | 2GB | Luma-only 2x, heavier | TRT, DML, OpenVINO |
| **artcnn_r16f96** | ⚡ | ⭐⭐⭐⭐ | 3GB | Luma-only 2x, heaviest | TRT, DML, OpenVINO |
| **maxine-bicubic / -low / -medium / -high / -ultra** | ⚡⚡⚡ | ⭐⭐⭐ | varies | NVIDIA Maxine VSR (RTX only, SDK-provided) | CUDA (NVIDIA-only, no ROCm) |
| **maxine-highbitrate_low / _medium / _high / _ultra** | ⚡⚡⚡ | ⭐⭐⭐ | varies | Maxine VSR tuned for high-bitrate sources | CUDA |

Cyte (`cyte`, `cyte-tensorrt`, `cyte-directml`, `cyte-openvino`, `cyte-mps`) is a 45,156-parameter anime upscaler with a fixed **2×** scale. Use `--upscale_method cyte --upscale_factor 2`. Weights download from the [Cyte model folder](https://github.com/NevermindNilas/Ai-models/tree/main/Cyte-V1-SuperUltraCompact).

SMoVSR (`smovsr`, `smovsr-tensorrt`, `smovsr-directml`, `smovsr-openvino`, `smovsr-rocm`, `smovsr-mps`) is umzi's 2x_umzi_anime_smovsr ([enhancr/SMoVSR](https://github.com/enhancr/SMoVSR), MIT), a fixed **2×** anime video upscaler trained to remove compression. Each output frame uses the frames before and after it, so the stage runs in 12-frame windows and writes 8 per window: it holds 12 input frames and up to 8 output frames, and starts 11 frames behind the decoder. Add `--scenechange` to keep it from reading across cuts. TensorRT builds one static engine per input size; the first build takes a few minutes.

> **💡 Recommendation:** Use `shufflecugan-tensorrt` for balanced speed/quality, `span-tensorrt` for best quality. On Apple Silicon use `shufflecugan-mps` or `span-mps`.

> **⚠️ Suffix required:** the `artcnn_*` family is ONNX-only — always pass a `-tensorrt`, `-directml`, or `-openvino` suffix. There is no bare-CUDA choice for it.

### ⏱️ Interpolation Parameters

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--interpolate` | values | - | method, factor, `ensemble`, ... | **Interpolation stage** — `--interpolate rife4.26 3x`; repeatable; see [Stages and values](#-stages-and-values). Also enabled by `--interpolate_method` alone |
| `--interpolate_factor` | float | 2 | >=1 | **Frame multiplication** (2 = 30→60fps). Accepts fractional values for fractional interpolation; when non-integer the `--static_step` flag will be disabled. |
| `--interpolate_method` | str | "rife4.6" | [see table](#interpolation-models) | **Interpolation model** — specifying a non-default method auto-enables interpolation |
| `--ensemble` | flag | False | - | **Higher quality** (slower, RIFE only) |
| `--dynamic_scale` | flag | False | - | **Dynamic scaling** — re-picks the RIFE pyramid scale per frame pair (0.5 / 1.0 / 2.0) from how much the pair changed. RIFE torch backends only (CUDA, ROCm, MPS); ignored by `rife_elexor` and `distildrba` |
| `--interpolate_resample` | int | 0 | 0-6 | **Resample held drawings** (inline: `resample=N`; bare `resample` or the flag alone = 2) — re-times every frame to the flow midpoint of its neighbours, N passes, removing the judder of anime on twos (2 passes; 3 reduce threes) without duplicate detection. First interpolation only; not with `--smooth_dedup`; never adds a stage. See [Resampling](#-resampling-re-timing-held-drawings) |

> **💡 Tip:** You can now simplify commands by omitting `--interpolate` when specifying a method. For example: `--interpolate_method rife4.25` automatically enables interpolation.

#### 🎯 Interpolation Models

| Model | Speed | Quality | VRAM | Best For | Acceleration |
|-------|-------|---------|------|----------|--------------|
| **rife4.22** | ⚡⚡ | ⭐⭐⭐ | 4GB | General use | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.25** | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | High quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.25-lite** | ⚡⚡⚡ | ⭐⭐ | 3GB | Balanced performance | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.25-heavy** | ⚡ | ⭐⭐⭐⭐ | 8GB | Maximum quality | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.26** | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | Newer weights on the rife4.25 architecture, same speed | CUDA, Kernel, TRT, DML, OpenVINO, MPS |
| **rife4.26-heavy** | ⚡ | ⭐⭐⭐⭐ | 8GB | Anime; 16-channel feature encoder (not a wider rife4.25-heavy) | CUDA, Kernel, TRT, DML, OpenVINO, MPS |
| **rife4.26-ultra** | ¼⚡ | ⭐⭐⭐⭐⭐ | ~4× heavy (≈4 GB at 1080p, ≈21 GB at 4K) | Final renders: rife4.26-heavy's weights run as four flipped views (as-is, left-right, top-bottom, both) averaged after every block, finished with a sharper Catmull-Rom warp. About 3–4× heavy's time. Cleaner thin moving shapes and no every-other-frame softness on pans; it cannot fix very large motion. Ignores `--ensemble` and `--dynamic_scale` | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **rife4.22-lite** | ⚡⚡⚡ | ⭐⭐ | 2GB | Low-end GPUs | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife4.6** | ⚡⚡⚡⚡ | ⭐⭐ | 4GB | Stable choice (default) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, NCNN, MPS |
| **rife** | ⚡⚡ | ⭐⭐⭐ | 4GB | Alias for the current recommended RIFE build | TRT, NCNN, MPS |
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
| **maxine-low / -medium / -high** | varies | varies | varies | NVIDIA Maxine Video Frame Generation (SDK-provided, no download). RTX 40/50 (Ada, Blackwell) only; fp32 internally; ignores `--ensemble`. Holds on shot changes it detects itself | CUDA (NVIDIA-only, no ROCm) |

> **💡 Performance Tip:** Use `--ensemble` for final renders, disable for previews. On Apple Silicon use `rife4.6-mps` or `rife4.25-mps`.

> **⚠️ Suffix required:** `rife` and `rife4.15` have no bare-CUDA choice — pass one of the listed suffixes (e.g. `rife-tensorrt`, `rife4.15-directml`).

#### Additional Interpolation Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--slowmo` | flag | False | **Slow motion mode** - Slows video instead of increasing frame rate |
| `--static_step` | flag | False | **Static timestep** - Force static timestep for RIFE CUDA, ROCm |

> Where interpolation runs relative to upscaling is set by flag order, not by a flag, and `--interpolate` may be typed more than once (`--interpolate rife4.26 --interpolate 3x`). See [Stages and values](#-stages-and-values).

#### ✂️ Scene-Cut-Aware Interpolation

Interpolating across a hard scene cut produces a melt/ghost frame. When enabled, TAS detects the cut and **holds** (duplicates) the frame instead of morphing across it. Opt-in; off by default; output frame count is unchanged.

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--scenechange` | flag | False | - | **Skip interpolation across hard cuts** (requires `--interpolate`) |
| `--scenechange_method` | str | "ssim-cuda" | ssim, ssim-cuda, ssim-rocm, mse, mse-cuda, mse-rocm, maxxvit-tensorrt, maxxvit-directml | **Streaming cut detector** — cheap `ssim`/`mse` (no model) or the `maxxvit` classifier |
| `--scenechange_sens` | float | 50 | 0-100 | **Cut sensitivity** (higher = more cuts detected); mapped to a per-method threshold |

> **Note:** `transnetv2`, `omnishotcut` and `pyscenedetect` are prepass-only (windowed / whole-file) and are not available here — use `--autoclip` for those.

### 🔄 Deduplication

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--dedup` | flag | False | - | **Remove duplicate frames** — a run of its own, like `--depth`. Also enabled by `--dedup_method` alone |
| `--dedup_method` | str | "block" | [see table](#deduplication-methods) | **Detection algorithm** — specifying a non-default method auto-enables deduplication |
| `--dedup_sens` | float | 35 | 0-100 | **Similarity threshold** |


#### 🎯 Deduplication Methods

| Method | Speed | Accuracy | VRAM | Best For | Acceleration |
|--------|-------|----------|------|----------|--------------|
| **ssim** | ⚡⚡⚡ | ⭐⭐⭐ | Low | General use | CPU |
| **ssim-cuda** | ⚡⚡⚡⚡ | ⭐⭐⭐ | <1GB | GPU accelerated | CUDA, ROCm |
| **mse** | ⚡⚡⚡⚡⚡ | ⭐⭐ | Low | Fast processing | CPU |
| **mse-cuda** | ⚡⚡⚡⚡⚡ | ⭐⭐ | <1GB | Fast GPU processing | CUDA, ROCm |
| **flownets** | ⚡ | ⭐⭐⭐⭐ | <2GB | Maximum accuracy | CUDA, ROCm |
| **vmaf** | ⚡ | ⭐⭐⭐⭐ | <2GB | Perceptual duplicate detection | CPU |
| **vmaf-cuda** | ⚡⚡ | ⭐⭐⭐⭐ | <2GB | GPU-accelerated VMAF-based dedup | CUDA, ROCm |
| **block** (default) | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Low | Anime: keeps mouth flaps and small changes, tolerates compression | Runs where the frame is (CPU, CUDA, ROCm, MPS) |

`block` compares the full-resolution frame with the last kept one and calls it a duplicate when no
block changed, on average, by more than `--dedup_sens / 7` on the 0–255 luma scale (default 35 → 5).
Blocks are 32 px at 1080p and scale with the height. Against bit-exact labels from a lossless anime
master and six re-encodes (x264 CRF 18–36, 720p, AV1), the default dropped 2.0–2.2% of real changes
and missed at most 1.3% of duplicates, where `ssim` dropped 18–19% of real changes. On heavily
compressed sources (well below 1 Mbps at 1080p) it starts missing duplicates; raise `--dedup_sens`
there. With `--smooth_dedup`, `--smooth_dedup_max_diff` does not apply to `block`.

> **Note:** `--dedup` *removes* frames, so the output is shorter than the input and audio is dropped. To keep the duration and recover the motion instead, use `--smooth_dedup`.
>
> **On its own:** `--dedup` is not a stage of the chain. It decodes, drops the duplicates and encodes, and cannot be combined with `--upscale`, `--interpolate` or `--restore` (an error names them); one `--resize` is allowed and is applied at decode. To drop duplicates and then process the result, run `--dedup` first and feed its output to a second run. `--smooth_dedup` turns `--dedup` off, with a warning. `--dedup` no longer takes values: `--dedup mse 40` is now `--dedup --dedup_method mse --dedup_sens 40`.

### 🎞️ Smooth Deduplication

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--smooth_dedup` | values | - | interpolation and detection values | **Interpolate across duplicate frames** — an interpolation stage of its own (`--smooth_dedup rife4.26 2x mse 20%`): at most one, the first interpolation, runs where it is typed. Without interpolation values it takes over a single `--interpolate`. Disables every `--dedup`, keeps audio |
| `--smooth_dedup_method` | str | "block" | [same as dedup](#-deduplication-methods) | **Duplicate detection algorithm** — auto-enables `--smooth_dedup`; places interpolation only if `--interpolate` was not typed |
| `--smooth_dedup_sens` | float | 35 | 0-100 | **Similarity threshold** (same scale as `--dedup_sens`) |
| `--smooth_dedup_max_span` | int | 4 | 0+ | **Most source frames one motion is spread over** — a longer hold keeps the previous drawing and interpolates only its last frames. 0 = no cap, spread over the whole run |
| `--smooth_dedup_max_diff` | int | 40 | 0-255 | **Largest per-pixel change a duplicate may have**, checked at full resolution so mouth flaps, blinks and small UI changes are kept. 255 = off |

Anime is animated on twos or threes: a 24 fps master carries 8–12 unique drawings per second, each
held for 2–3 identical frames. Plain interpolation synthesizes frames *between two identical
drawings*, so the output is 48 fps but the motion is still 12 fps. `--smooth_dedup` detects the
duplicates and widens each gap instead, so every held drawing gets real in-between motion while the
duration and audio stay untouched.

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
./python.exe ./main.py --input "anime.mkv" \
  --smooth_dedup --smooth_dedup_method ssim-cuda \
  --interpolate_method rife4.25 --interpolate_factor 2
```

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
`--mask` and `--slowmo`. It is ignored by the standalone operations that bypass the frame loop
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

### 🔁 Resampling (re-timing held drawings)

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `resample=N` on `--interpolate` | int | 0 (off) | 0-6 | **Midpoint passes ahead of the interpolation** — `resample` alone is 2 |
| `--interpolate_resample [N]` | int | 0 | 0-6 | The same as a long flag (and JSON key); applies to the last `--interpolate` typed before it, or, typed before every one, to the first |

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
./python.exe ./main.py --input anime.mkv --interpolate rife4.26 2x resample=2 --scenechange

# Resample only: same frame rate and duration, holds removed
./python.exe ./main.py --input anime.mkv --interpolate rife4.26 1x resample=2 --scenechange
```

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

### 🔧 Restoration & Enhancement

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--restore` | values | - | restore methods | **Restoration stage** — `--restore scunet nafnet` runs both in order as one stage; repeatable. Also enabled by `--restore_method` alone |
| `--restore_method` | str | list | ["anime1080fixer"] | **Restoration model(s) — accepts multiple methods for chained processing** — specifying a non-default method auto-enables restoration |
| `--stabilize` | flag | False | - | **Enable video stabilization** (black border fill, no crop) |
| `--stabilize_method` | str | "classic" | ["classic", "dut", "dut-rocm"] | **Stabilization method** — specifying it auto-enables `--stabilize`. `classic`: feature-point global translation/rotation smoothing (CPU); `dut` / `dut-rocm`: DUT deep unsupervised stabilization with per-region mesh warping — markedly smoother output and less content pushed off-frame, CUDA / ROCm respectively, slower, downloads ~57MB of weights on first use |

#### 🎯 Restoration Models

| Model | Speed | Noise Removal | Detail Recovery | Best For | Acceleration |
|-------|-------|---------------|-----------------|----------|--------------|
| **scunet** | ⚡ | ⭐⭐⭐ | ⭐⭐⭐⭐ | General denoising | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **nafnet** | ⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | High-quality denoising | CUDA, ROCm, MPS |
| **dpir** | ⚡ | ⭐⭐⭐ | ⭐⭐⭐ | JPEG denoising | CUDA, ROCm, MPS |
| **real-plksr** | ⚡ | ⭐⭐ | ⭐⭐⭐⭐ | JPEG artifact removal | CUDA, Kernel, ROCm, MPS |
| **anime1080fixer** | ⚡⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐⭐ | Anime line enhancement (default) | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **fastlinedarken** | ⚡⚡⚡⚡⚡ | ⭐⭐| ⭐⭐ | Line darkening | CUDA, ROCm, TRT |
| **autocas** | ⚡⚡⚡⚡⚡ | ⭐ | ⭐⭐⭐ | Adaptive sharpening (auto-tuned FidelityFX CAS, no weights) | CUDA, ROCm, CPU |
| **gater3** | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | Advanced denoising | CUDA, DML, OpenVINO, MPS |
| **deh264_real** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | De-H.264 artifact removal | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **deh264_span** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | SPAN-based de-H.264 | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **hurrdeblur** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | Deblurring | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **dehalo** | ⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | Halo/ringing removal around lines | CUDA, Kernel, ROCm, TRT, DML, OpenVINO, MPS |
| **deepdeband-f** | ⚡ | ⭐⭐⭐ | ⭐⭐⭐ | Debanding on flat gradients | CUDA, ROCm |
| **linethinner-lite / -medium / -heavy** | ⚡⚡⚡⚡⚡ | ⭐ | ⭐⭐ | Line thinning, three strengths (no weights) | CPU, CUDA, ROCm (`-cuda`) |
| **maxine-denoise_low / _medium / _high / _ultra** | ⚡⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | NVIDIA Maxine denoise (RTX only, SDK-provided) | CUDA |
| **maxine-deblur_low / _medium / _high / _ultra** | ⚡⚡⚡ | ⭐⭐ | ⭐⭐⭐⭐ | NVIDIA Maxine deblur (RTX only, SDK-provided) | CUDA |

### 🎭 Segmentation & Depth

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--segment` | flag | False | **Background/foreground separation** — automatically enabled when `--segment_method` is specified |
| `--segment_method` | str | "anime" | **Segmentation model** [see table](#segmentation-methods) — specifying a non-default method auto-enables segmentation |
| `--segment_batch` | int | 1 | **Frames per model forward** for segmentation. `>1` batches independent frames to amortize kernel-launch overhead, at a proportional VRAM cost. ISNet (`anime`) and BiRefNet (`birefnet`) process frames independently. `1` matches the previous one-frame path exactly. **CUDA, ROCm** (`anime`) always runs the model in a fixed 1024-box, so the gain is resolution-independent: RTX 3090, 402 frames, ~**+10%** at `4` (24.2 → 26.7 FPS end-to-end); `8` is usually a regression at 720p+ (peak model VRAM 0.95 → 3.2 GB at `4`, 6.2 GB at `8`). **TensorRT** (`anime-tensorrt`) runs at the native `/64`-padded resolution, so batching pays only at low resolution: at 640×360 `4` gives **+57%** (93.8 → 147.1 FPS), while at 1280×720 it is already compute-bound and gains nothing (38.4 → 38.6). A batch-`N` engine is a separate build cached under a batch-aware filename. Forced to `1` for DirectML/OpenVINO, where batching measured *slower*. |
| `--segment_mask` | str | "" | **Rotoscope from tracked mattes**: a folder of one matte per source frame (`000123.png`, white is the object), or a `.json` roto document adding shapes and edge refinement to one, cut out with alpha instead of running `--segment_method`. Auto-enables segmentation |
| `--depth` | flag | False | **Generate depth maps** — automatically enabled when `--depth_method` is specified |
| `--depth_method` | str | "small_v2" | **Depth model** [see table](#depth-models) — specifying a non-default method auto-enables depth estimation |
| `--depth_quality` | str | "low" | **Processing quality** (low/medium/high). Note: higher quality modes are incompatible with TensorRT/DirectML backends and will be automatically downgraded to `low` when those backends are used. Limbo (`limbo*`, `video_limbo*`) and MoGe-3 (`moge3*`) are exempt on every backend: `medium`/`high` export their ONNX locally at that size. For `video_small_v2`, and for `small_v2` on CUDA, ROCm and MPS, it sets the shortest side and keeps the source aspect ratio: 518 / 700 / native. |
| `--depth_window` | int | 32 | **Video depth window**, one of `32/16/8/4`. For `video_small_v3`, `video_base_v3`, `video_limbo`, `video_limbo_v2`, `video_limbo_v3`, and their TensorRT variants, this is the chunk size with 50% overlap; smaller values reduce memory and lookahead latency. For `video_small_v2`, this controls attended history (32 = full window; 32 frames are retained regardless). Ignored by image depth methods. |
| `--depth_batch` | int | 1 | **Frames per model forward** for the CUDA, ROCm image depth methods (v2/`og_*_v2`/v3, plus the `*_v2-tensorrt`/`og_*_v2-tensorrt` image engines). `>1` batches independent frames to amortize kernel-launch overhead — biggest gains at low resolution where the model is launch-bound (e.g. RTX 3090 `small_v2` fp16: CUDA `--depth_quality low` ~+47% at `4`, `medium` ~+21%, `high` negligible; TensorRT ~+11% since it already fuses/graphs away most launch overhead), at a small VRAM cost. `1` matches the previous one-frame path exactly. Output matches one-at-a-time within the fp16/bf16 noise floor. TensorRT batching needs dynamic-batch ONNX (hosted on TAS-Models-Host). Not supported for the temporal `video_*` methods, the DirectML/OpenVINO backends, or `limbo-tensorrt`/`limbo_v2-tensorrt`/`limbo_v3-tensorrt` (all forced to `1`). |

#### 🎯 Segmentation Methods

| Method | Speed | Quality | VRAM | Best For | Acceleration |
|--------|-------|---------|------|----------|--------------|
| **anime** | ⚡⚡⚡ | ⭐⭐⭐⭐ | 3GB | Anime content | CUDA, ROCm |
| **anime-tensorrt** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | 3GB | Fast anime processing | TensorRT |
| **anime-directml** | ⚡⚡ | ⭐⭐⭐⭐ | 3GB | AMD/Intel GPUs | DirectML |
| **birefnet** / **birefnet-rocm** | — | — | — | Screenshots from anime video; BiRefNet Lite trained at 1024×1024 | CUDA / ROCm (PyTorch) |

`birefnet` uses [Zarxrax's Real Anime checkpoint](https://huggingface.co/Zarxrax/BiRefNet-Real_Anime). It resizes frames to 1024×1024, applies ImageNet normalization, and writes the predicted alpha with the original RGB. Segmentation output uses ProRes 4444 (`prores_segment`) for alpha, regardless of the requested encoder. Batch sizes above 1 raise VRAM use. On Apple Silicon it runs on CPU because the deformable convolution has no MPS kernel.

> **Note:** There is no MPS segmentation path.

### Rotoscoping from tracked mattes

`--segment_mask <folder>` replaces the segmentation model with mattes made ahead of time, one per source frame, named by frame number in the untrimmed input (`000123.png` is frame 123). White is the object, black is background and grey is a partial edge; colour images are read by luma and an alpha channel multiplies in. A frame with no image is written fully transparent, and a matte of another size is stretched to the frame. TAS's SAM 2 session mode writes these folders for a front end's click-to-track tool (several objects merge into one matte). No model is loaded, so the run costs one image read per frame on any backend.

```bash
python main.py --input clip.mp4 --output clip.mov --segment_mask masks/tracked/0123456789abcdef
```

`--segment_mask` also takes a `.json` roto document (`src/segment/rotoDoc.py` has the format) that names such a folder in `mattes` (or `null` for shapes alone) and adds, in order:

- **Shapes**: Bezier polygons and painted strokes that add to or cut from the matte on a span of frames. A polygon can carry keyframes and is interpolated between them.
- **Refine edge**, applied to every frame: remove specks and fill holes smaller than an area, reduce chatter (the edge averaged over up to 5 neighbouring frames), shift edge (grow or shrink in pixels), contrast and feather. `decontaminate` pulls the colour of soft edge pixels toward the object next to them, so the old background does not fringe the cutout.

A front end's preview runs the same code, through the SAM 2 session's `composite` command.

#### 🎯 Depth Models

| Model | Speed | Quality | VRAM | Best For | Acceleration |
|-------|-------|---------|------|----------|--------------|
| **small_v2** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | General use (default). CUDA, ROCm and MPS keep the source aspect ratio; the fixed ONNX on TRT, DML and OpenVINO runs at 518×518 | CUDA, ROCm, TRT, DML, OpenVINO, MPS |
| **small_v3** | ⚡⚡⚡⚡ | ⭐⭐ | 2GB | Depth Anything 3, fast | CUDA, ROCm, MPS |
| **base_v3** | ⚡⚡⚡ | ⭐⭐⭐ | 4GB | Depth Anything 3, balanced | CUDA, ROCm, MPS |
| **video_small_v3** | Window-dependent | Temporal DA3 Small | Resolution/window-dependent | Video depth with cross-frame attention and overlapping chunks | CUDA, ROCm |
| **video_base_v3** | Window-dependent | Temporal DA3 Base | Resolution/window-dependent | Video depth with cross-frame attention and overlapping chunks | CUDA, ROCm |
| **video_limbo** | Window-dependent | Temporal Limbo V1 | Window-dependent | Anime video depth; input size follows `--depth_quality` | CUDA, ROCm |
| **video_limbo_v2** | Window-dependent | Temporal Limbo V2 | Window-dependent | Anime video depth; input size follows `--depth_quality` | CUDA, ROCm |
| **video_limbo_v3** | Window-dependent | Temporal Limbo V3 | Window-dependent | Anime video depth; input size follows `--depth_quality` | CUDA, ROCm |
| **video_limbo-tensorrt** | Window-dependent | Temporal Limbo V1 | Window-dependent | Multi-view TensorRT; exports locally on first use | TensorRT |
| **video_limbo_v2-tensorrt** | Window-dependent | Temporal Limbo V2 | Window-dependent | Multi-view TensorRT; exports locally on first use | TensorRT |
| **video_limbo_v3-tensorrt** | Window-dependent | Temporal Limbo V3 | Window-dependent | Multi-view TensorRT; exports locally on first use | TensorRT |
| **video_limbo-kernel** / **video_limbo_v2-kernel** / **video_limbo_v3-kernel** | ⚡⚡⚡⚡ | Temporal Limbo V1 / V2 / V3 | Window-dependent | Limbo streaming on the `tas-kernels` CUDA kernels, closer to fp32 than the CUDA path | kernel (NVIDIA RTX 30+) |
| **large_v3** | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | DA3MONO-LARGE, relative depth, best v3 quality | CUDA, ROCm, MPS |
| **video_small_v2** | ⚡⚡ | ⭐⭐⭐⭐ | 4GB | Temporal (VideoDepthAnything), flicker-free | CUDA, ROCm, TRT |
| **limbo v1** | ⚡⚡⚡⚡ | ⭐⭐⭐ | 2GB | Anime — Depth Anything 3 small finetuned on an anime corpus (`--depth_method limbo`) | CUDA, kernel, ROCm, TRT, OpenVINO, MPS |
| **limbo v2** | ⚡⚡⚡⚡ | ⭐⭐⭐ | 2GB | Anime — Limbo successor, same setup (`--depth_method limbo_v2`) | CUDA, kernel, ROCm, TRT, OpenVINO, MPS |
| **limbo v3** | ⚡⚡⚡⚡ | ⭐⭐⭐ | 2GB | Anime — finetune of v2, steadier video depth, same setup (`--depth_method limbo_v3`) | CUDA, kernel, ROCm, TRT, OpenVINO, MPS |
| **moge3** | ⚡⚡ | ⭐⭐⭐⭐⭐ | 1.2-2GB | MoGe-3 ViT-L: fine-detail geometry from a sparse 3D refiner, relative depth output (`--depth_method moge3`) | CUDA, ROCm, TRT, DirectML, OpenVINO, MPS |

> **🎨 limbo v1 / v2 / v3:** anime-specialised DA3-small finetunes (v1: 34.3M params). At `--depth_quality low` (the default) they run at the size they were trained at, picking the aspect closest to the source — `504x280` for widescreen, `504x378` for 4:3 and squarer (portrait is stretched to `504x378`). `medium` and `high` keep the source aspect with the longest side at 700 px or at the source's own, like the other `*_v3` methods; the TensorRT and OpenVINO backends then export their own ONNX at that size from the checkpoint on first use into `weights/limbo*/streaming/` — a one-time cost per size, up to about 3 minutes with the TensorRT engine build at 1080p `high` on an RTX 3090. `--depth_batch` is forced to `1` on `limbo-tensorrt`/`limbo_v2-tensorrt`/`limbo_v3-tensorrt` because the ONNX bakes in batch 1 (the CUDA and MPS paths run the torch model and batch normally). v1 methods are `limbo`, `limbo-mps`, `limbo-tensorrt`, `limbo-openvino`; v2 and v3 mirror them as `limbo_v2`, `limbo_v2-mps`, `limbo_v2-tensorrt`, `limbo_v2-openvino` and `limbo_v3`, `limbo_v3-mps`, `limbo_v3-tensorrt`, `limbo_v3-openvino` (every one also has a `-rocm` CUDA-path twin). Output is relative depth, inverted to disparity and percentile-stretched exactly like the other `*_v3` methods.

> **⚙️ limbo `-kernel`:** `limbo-kernel`, `limbo_v2-kernel`, `limbo_v3-kernel` and the streaming `video_limbo-kernel`, `video_limbo_v2-kernel`, `video_limbo_v3-kernel` run the same checkpoints on the hand-written CUDA kernels of `tas-kernels` (NVIDIA RTX 30 series or newer): same input sizes as the CUDA method at every `--depth_quality`, `--depth_batch` for the image methods, `--depth_window` for streaming (the views a chunk repeats from the previous one are not recomputed). fp16 tensor-core math with fp32 accumulation, residual stream and normalization, so the depth is closer to the fp32 model than the CUDA path's bf16 autocast: on a 720p anime clip the written maps are about 68 dB PSNR from fp32 against 48 dB for `limbo_v3`. RTX 3090, 720p source, 504x280, whole TAS run with x264 encode: `limbo_v3-kernel` 515 fps against 134 for `limbo_v3`; `video_limbo_v3-kernel` 241 fps against 116 for `video_limbo_v3`. x264 caps the image methods near 540 fps; with `--encode_method nvenc_h264` and `--depth_batch 4`, `limbo_v3-kernel` reaches 844 fps. Without a supported GPU or `tas-kernels` the method warns and runs the CUDA method.

> **moge3:** Methods are `moge3`, `moge3-mps`, `moge3-rocm`, `moge3-tensorrt`, `moge3-directml`, `moge3-openvino`. `--depth_quality` sets the ViT token count (`low` 1200, `medium` 2400, `high` 3600; about 736x416 / 1040x592 / 1280x720 voxels at 16:9) on every backend, including TensorRT, DirectML and OpenVINO. Those three export their ONNX from the checkpoint into `weights/moge3/onnx/` on first use for each size and precision. `--depth_batch` is forced to `1`: refinement is per frame. TensorRT runs the voxel refiner in torch on the same GPU. DirectML and OpenVINO build the voxel tables on the CPU each step, so expect them to be much slower than CUDA. Under `--precision fp16` the DINOv2 encoder runs in fp16 (its weights are stored in fp16 on NVIDIA CUDA), and the FlexGEMM refiner (`moge3`, `moge3-tensorrt`) runs its two coarsest levels in fp16; every other refiner route (ROCm, DirectML, OpenVINO, the plain fallback) is fp32, and MPS is fp32 throughout. `moge3` and `moge3-tensorrt` refine through vendored FlexGEMM (Triton) when its kernels compile here (NVIDIA CUDA, a C compiler, Python headers); the first run compiles them and tunes for about 15 s, later runs start in under a second. Anywhere else, including the Windows portable build for now, the plain torch refiner runs instead (about 4x slower refiner, same weights); `-mps`, `-rocm`, `-directml` and `-openvino` always use it. RTX 3090, 720p source: about 10.2 fps CUDA and 11.6 fps TensorRT at `low`, 4.4 at `high`; peak VRAM about 1.1 GB at `low` and 1.8 GB at `high` (TensorRT adds its engine). MIT licensed; provenance in `src/depth/moge/NOTICE.md`.

**DA3 streaming:** `video_small_v3` and `video_base_v3` use Apache-2.0 Small/Base weights with attention across overlapping chunks. CUDA only; memory depends on resolution and window size. This depth-video adaptation excludes camera reconstruction and loop closure. `large_v3` (DA3Mono-Large) remains an independent-frame model. See [implementation and licenses](docs/DA3_STREAMING.md).

**Limbo streaming:** `video_limbo` (V1), `video_limbo_v2` (V2) and `video_limbo_v3` (V3) use the same chunk scheduler and reuse the respective `limbo` / `limbo_v2` / `limbo_v3` checkpoint caches. Add `-tensorrt` for TensorRT streaming. `--depth_quality` sets the input size as for `limbo`, and `--depth_batch` is forced to `1`. Every view of a chunk attends to every other, so `high` is very heavy: at 1080p `video_limbo_v2` peaked at 19 GB with `--depth_window 8` and filled a 24 GB card at the default 32. Use `--depth_window` to select 4/8/16/32-frame chunks. Existing Limbo checkpoint licenses and grants apply.

TensorRT streaming exports a separate multi-view ONNX locally from the cached safetensors, then builds an engine on first use. The existing single-image ONNX files cannot provide temporal attention. Exports are cached by checkpoint content, resolution and precision; engines additionally depend on `--depth_window`. First-use export/build can take several minutes. FP16 conversion requires `onnxruntime` (included in full installations); `--precision fp32` exports FP32. Partial final windows use their actual frame count, without duplicate padding.

Example: `python main.py --input input/Raw.mp4 --depth --depth_method video_limbo_v2-tensorrt --depth_window 8`. For raw checkpoint export, run `python -m src.depth.export_limbo_streaming --help` to see the separate exporter options.

> **🎞️ Temporal vs image:** `video_*` methods attend across frames (see `--depth_window`) and are far more stable over time; the rest predict each frame independently.

### 🎯 Object Detection

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--obj_detect` | flag | False | **Detect objects in video** — automatically enabled when `--obj_detect_method` is specified |
| `--obj_detect_method` | str | "yolov9_small-directml" | **Object detection model** [see table](#object-detection-methods) — specifying a non-default method auto-enables object detection |
| `--obj_detect_disable_annotations` | str | False | **Boxes only** — `True` drops the class label and confidence percentage drawn on each box. Takes a value: `--obj_detect_disable_annotations True` |

#### 🎯 Object Detection Methods

| Method | Speed | Accuracy | VRAM | Best For | Acceleration |
|--------|-------|----------|------|----------|--------------|
| **yolov9_small** | ⚡⚡⚡ | ⭐⭐⭐ | 2GB | Fast detection (default: `-directml`) | DML, OpenVINO, TRT |
| **yolov9_medium** | ⚡⚡ | ⭐⭐⭐⭐ | 4GB | Balanced performance | DML, OpenVINO, TRT |
| **yolov9_large** | ⚡ | ⭐⭐⭐⭐⭐ | 6GB | Maximum accuracy | DML, OpenVINO, TRT |

> **Note:** Object detection is ONNX-only — every choice carries a `-directml`, `-openvino`, or `-tensorrt` suffix. There is no plain CUDA or MPS path.

### 🌀 Motion Blur

| Parameter | Type | Default | Range/Choices | Description |
|-----------|------|---------|---------------|-------------|
| `--moblur` | flag | False | - | **Add motion blur** via interpolation + frame blending — auto-enabled when `--moblur_method` is set |
| `--moblur_method` | str | "rife4.25" | rife4.6, rife4.25 (each also `-kernel` / `-tensorrt` / `-directml` / `-mps` / `-rocm`) | **Interpolation model + backend.** rife4.25 sharper, rife4.6 faster. No suffix = CUDA (NVIDIA, windowed); `-kernel` = tas-kernels CUDA kernels (NVIDIA RTX 30+, windowed; see the kernel note); `-tensorrt` = NVIDIA, `-directml` = AMD/Intel, `-mps` = Apple Silicon, `-rocm` = AMD ROCm/HIP (eager) |
| `--moblur_factor` | int | 8 | 8-16 | **Sample count** — higher = smoother trails, slower |
| `--moblur_shutter_angle` | float | 180 | 0-360 | **Blur amount.** 180 = cinema standard, 360 = max smear, 90 = crisp, 0 = off |
| `--moblur_strength` | str | "gaussian_sym" | gaussian_sym, equal, pyramid, ascending, descending | **Frame-weighting scheme** (gaussian_sym mimics a natural shutter) |
| `--moblur_no_linear_blend` | flag | False | - | Disable gamma-correct blending (not recommended) |

### 🎭 Masking

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--mask` | str | "" | path | **Protect regions** — transparent PNG; opaque dark areas stay sharp and static, transparent areas process normally |

`--mask` also takes a folder holding one image per source frame, named by frame number (`000123.png` is frame 123 of the untrimmed input), for a mask that moves. A frame with no image is not protected, and a generated frame is protected everywhere the object is at either source frame around it.

One mask covers both `--moblur` and `--interpolate`. Paint the regions you want left alone — a HUD, hardsubs, a watermark, a logo — as opaque dark pixels on a transparent background. RGB (no alpha) and grayscale images work too: dark = protected. The mask is resized to match the frame if the dimensions differ.

- With `--moblur`, protected pixels are taken from the unblurred source frame, so they stay sharp while everything else smears.
- With `--interpolate`, protected pixels are taken from the source frame preceding each generated frame, so they hold instead of warping. This kills the rippling that RIFE produces on text and UI overlaid on moving footage. Static protected content is pixel-identical to the source; content that does change (a subtitle line swapping) snaps on its own source frame rather than morphing across the gap.

```bash
# Interpolate gameplay to 120fps without smearing the HUD
python main.py --input game.mp4 --output out.mp4 --interpolate --interpolate_factor 2 --mask hud.png

# Motion blur that leaves the hardsubs readable
python main.py --input anime.mp4 --output out.mp4 --moblur --mask subs.png
```

Masking costs one blend per generated frame (~0.97 ms at 1080p, roughly 7% of a rife4.6 frame) and nothing at all when `--mask` is unset. Pixels outside the mask are bit-identical to an unmasked run.

### 🔍 Auto Clip Detection

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--autoclip` | flag | False | - | **Automatic clip detection** — auto-enabled when `--autoclip_method` is specified |
| `--autoclip_method` | str | "pyscenedetect" | [see table](#autoclip-methods) | **Detection backend** |
| `--autoclip_sens` | float | 50 | 0-100 | **Detection sensitivity** |

#### 🎯 Autoclip Methods

| Method | Speed | Accuracy | Best For | Acceleration |
|--------|-------|----------|----------|--------------|
| **pyscenedetect** | ⚡⚡⚡ | ⭐⭐⭐ | No model, works everywhere (default) | CPU |
| **transnetv2** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Learned shot-boundary detection | CUDA, ROCm |
| **omnishotcut** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Shot transformer that also labels dissolves and fades | CUDA, ROCm (`omnishotcut-rocm`), CPU fallback |
| **maxxvit-tensorrt** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Fast classifier on NVIDIA | TensorRT |
| **maxxvit-directml** | ⚡⚡ | ⭐⭐⭐⭐ | Same classifier on AMD/Intel | DirectML |

> **Note:** The sensitivity is mapped onto each backend's own threshold scale internally: for `pyscenedetect`, 50 lands on AdaptiveDetector's default ratio of 3.0 (0 → 6.0, 100 → 0.5); for `transnetv2`/`maxxvit`, sens 50 → cut-probability threshold 0.5. Higher sensitivity always means more cuts. `omnishotcut` takes no threshold and ignores `--autoclip_sens`. No MPS path — use `pyscenedetect` on macOS.

> **omnishotcut** ([OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut), MIT) reads 100-frame windows at 128×96 and splits them into shots, labelling transitions. A dissolve or fade (including fade out, then fade in) gives one cut at its middle. Wipe, push, slide, zoom and doorway segments are not cuts, because on anime they mostly come from movement inside a shot; the shot after one counts only when it opens with a hard cut. A fade at the very start or end of the clip is not a cut. A hard cut is written at the first frame of the new shot. Cut times assume a constant frame rate; on a variable-frame-rate source TAS warns, and `pyscenedetect` reads real timestamps. The labelled boundaries are written to `TAS-Log.log`.

> **Output:** cut timestamps (seconds, one per line) are written per input video as `<name>-Autoclip.txt` in the output directory; `--output cuts.txt` names the file explicitly. Batches write one file per video.

### 📏 Resizing

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `--resize` | value | - | `1920x1080`, `1440p`, `4k`, `8k`, `0.5`, `0.5x`, `50%` | **Resize stage**, wherever it is typed; repeatable. The first stage of the chain is resized by the decoder |

```bash
# Downscale before upscaling (decoder resize, the old --resize --resize_factor 0.5)
./python.exe ./main.py --input anime.mp4 --resize 0.5 --upscale span-tensorrt

# Upscale anime, then fit the result to 4K (the old --output_scale 3840x2160)
./python.exe ./main.py --input anime.mp4 --upscale span-tensorrt --resize 3840x2160

# 1440p output, width from the aspect ratio
./python.exe ./main.py --input video.mp4 --interpolate rife4.22-tensorrt --resize 1440p
```

`--resize_factor` and `--output_scale` were removed. See [Stages and values](#-stages-and-values) for the size rules and the migration table.

---

### ⚡ Performance & Hardware Settings

#### Performance Optimization

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--precision` | str | fp16 | fp16/fp32 | **Inference precision**: `fp16` (half) or `fp32` (full). Replaces `--half`, which now stops with the `--precision` value to use (`--half False` → `--precision fp32`). Some models ignore it and say so: SCUNet ONNX and NVIDIA VSR always run fp32, and a custom ONNX model runs in its own precision. |
| `--static` | flag | False | - | **Force Static Mode engine generation for TensorRT** |
| `--trt_opt_level` | int | 3 | 0-5 | **TensorRT builder optimization level** for every TensorRT engine of the run. Higher levels try more kernels: much longer first builds, sometimes faster inference (vs-mlrt builds at 5). Each level builds and caches its own engines; 3 is TensorRT's default and keeps existing engines. |
| `--compile_mode` | str | "default" | default/max/max-graphs | **PyTorch compilation** (CUDA, ROCm only) |

#### Compilation Modes Explained

| Mode | Performance | Startup Time | Memory | Compatibility |
|------|-------------|--------------|---------|---------------|
| **default** | Baseline | Fast | Low | High |
| **max** | +20-40% | Slow | Medium | Medium |
| **max-graphs** | +40-60% | Very Slow | High | Low |

> **⚠️ Warning:** Compilation modes are experimental and may cause issues with some models

#### Hardware Acceleration

**TensorRT (NVIDIA RTX):**
```bash
# Maximum performance
--upscale_method shufflecugan-tensorrt \
--interpolate_method rife4.22-tensorrt \
```

**DirectML (AMD/Intel):**
```bash
# Cross-platform acceleration
--upscale_method span-directml \
--depth_method small_v2-directml
```

**OpenVINO (Intel CPU/GPU/NPU):**
```bash
--upscale_method span-openvino \
--interpolate_method rife4.6-openvino \
--restore_method scunet-openvino
```

**NCNN (Mobile/Low-power):**
```bash
# Lightweight processing
--interpolate_method rife4.22-ncnn
```

**MPS (Apple Silicon):**
```bash
# macOS, M1 and newer
--upscale_method shufflecugan-mps \
--interpolate_method rife4.25-mps \
--restore_method anime1080fixer-mps \
--depth_method small_v2-mps
```

> Install the macOS profile first: `python main.py --download_requirements macos-mps`. Run `python main.py --list_methods upscale` (or any capability, or no value for all) to print exactly which methods this install supports.

---

### 🔧 Advanced Configuration

#### Model Management

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--download_requirements` | optional str | None | **Download dependencies** for `windows-cuda`, `windows-lite`, `windows-rocm`, `linux-cuda`, `linux-lite`, `linux-rocm`, `macos-mps`, or `macos-lite`. With no value, prompts for CUDA, ROCm/lite profiles on Windows/Linux and selects the Apple Silicon MPS profile on macOS. With no terminal to prompt in, installs the hardware-detected profile instead (it can only detect `windows-rocm`/`linux-rocm` once a ROCm torch is installed; pass it by name). On Windows and Linux it then installs FFmpeg into `ffmpeg_shared/` (used by yt-dlp and the After Effects panel's Auto Cut review and previews); a failed FFmpeg download only warns. |
| `--list_methods` | optional str | None | **List available methods** for one capability (e.g. `--list_methods upscale`) or, with no value, for every capability |
| `--cleanup` | flag | False | **Remove unused libraries/dependencies** (attempts to uninstall extras based on detected GPU capability) |

Weights are downloaded on demand the first time a method runs, so no separate download step is needed.

#### Bit Depth Configuration

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--bit_depth` | str | "8bit" | 8bit/16bit | **Color bit depth** |

**Bit Depth Impact:**
- **8bit:** Standard, fastest, smallest files
- **16bit:** Maximum quality, largest files

---

## 🎯 Model Selection Guide

### 📊 Performance vs Quality Matrix

<table>
<tr>
<td width="25%">

**🚀 Speed Priority**
```bash
# Fastest processing
--upscale_method shufflecugan-tensorrt
--interpolate_method rife4.22-lite-tensorrt
--precision fp16
```

</td>
<td width="25%">

**⚖️ Balanced**
```bash
# Good speed + quality
--upscale_method shufflecugan-tensorrt
--interpolate_method rife4.22-tensorrt
--precision fp16
```

</td>
<td width="25%">

**🧠 OpenVINO (Intel/AMD)**
```bash
# Optimized for Intel/AMD
--upscale_method span-openvino
--interpolate_method rife4.6-openvino
--restore_method scunet-openvino
--precision fp16
```

</td>
<td width="25%">

**🍎 Apple Silicon**
```bash
# macOS, M1 and newer
--upscale_method shufflecugan-mps
--interpolate_method rife4.25-mps
--restore_method anime1080fixer-mps
--precision fp16
```

</td>
</tr>
</table>

### 🎬 Content-Specific Recommendations

| Content Type | Upscaling | Interpolation | Additional |
|--------------|-----------|---------------|------------|
| **TV Anime** | shufflecugan-tensorrt | rife4.22-tensorrt | restore_method anime1080fixer |
| **Movie Anime** | span-tensorrt | rife4.25 | ensemble, restore |
| **Gaming** | open-proteus-tensorrt | rife4.20-tensorrt | restore_method autocas |
| **Live Action** | open-proteus-tensorrt | rife4.22-tensorrt | restore_method nafnet |
| **Old Content** | span-tensorrt | rife4.25 | restore_method scunet autocas |
| **macOS (Apple Silicon)** | shufflecugan-mps | rife4.25-mps | restore_method anime1080fixer-mps |

---

## 🎞️ Encoding & Output Options

### Core Encoding Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--encode_method` | str | "x264" | **Encoder selection** |

### 📊 Encoder Comparison

#### Standard Encoders

| Encoder | Speed | Quality | File Size | Best For |
|---------|-------|---------|-----------|----------|
| **x264** | ⚡⚡⚡ | ⭐⭐⭐ | Medium | General use, compatibility |
| **x264_animation** | ⚡⚡⚡ | ⭐⭐⭐⭐ | Small | Anime content |
| **x264_animation_10bit** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Small | Best anime quality |
| **x264_10bit** | ⚡⚡ | ⭐⭐⭐⭐ | Medium | HDR, gradients |
| **x265** | ⚡⚡ | ⭐⭐⭐⭐ | Small | Modern devices |
| **x265_10bit** | ⚡ | ⭐⭐⭐⭐⭐ | Small | High quality HEVC |
| **av1** | ⚡ | ⭐⭐⭐⭐⭐ | Smallest | Future-proof |

#### Hardware Encoders

| Encoder | Speed | Quality | Requirements | Notes |
|---------|-------|---------|--------------|-------|
| **nvenc_h264** | ⚡⚡⚡⚡⚡ | ⭐⭐ | NVIDIA GPU | Fast H.264 |
| **nvenc_h265** | ⚡⚡⚡⚡ | ⭐⭐⭐ | NVIDIA GPU | Fast, good quality |
| **nvenc_h265_10bit** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | NVIDIA RTX | 10-bit HEVC |
| **nvenc_av1** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | NVIDIA RTX 40+ | Latest AV1 |
| **qsv_h264** | ⚡⚡⚡⚡ | ⭐⭐ | Intel CPU | Intel Quick Sync H.264 |
| **qsv_h265** | ⚡⚡⚡⚡ | ⭐⭐⭐ | Intel CPU | Intel Quick Sync HEVC |
| **qsv_h265_10bit** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Intel CPU | 10-bit Quick Sync |
| **qsv_vp9** | ⚡⚡⚡ | ⭐⭐⭐ | Intel CPU | VP9 hardware |
| **h264_amf** | ⚡⚡⚡⚡ | ⭐⭐ | AMD GPU | AMD H.264 |
| **hevc_amf** | ⚡⚡⚡⚡ | ⭐⭐⭐ | AMD GPU | AMD HEVC |
| **hevc_amf_10bit** | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | AMD GPU | 10-bit AMD HEVC |

#### How encoding runs

Every encoder runs inside TAS through [Nelux](https://github.com/NevermindNilas/Nelux), which ships its own FFmpeg libraries: no FFmpeg install is needed except for YouTube URL inputs (yt-dlp merges the downloaded streams with it). Each method keeps the settings it had when TAS piped frames to an FFmpeg subprocess. The output is converted to and tagged BT.709, or for a probed BT.2020 source converted and tagged bt2020nc with its own transfer copied. Audio and subtitles are stream-copied where the container takes them and converted where it does not (opus into `.mov` becomes AAC, subrip into `.mp4`/`.mov` becomes mov_text, into `.webm` WebVTT).

`--bit_depth 16bit` keeps uint16 frames at full precision into a 10-bit pixel format (`yuv444p10le`; `p010le` on HEVC/AV1 NVENC and HEVC AMF; `yuv420p10le` on SVT-AV1); `nvenc_h264` and `jpeg` stay 8-bit, as neither has a 10-bit mode. `--depth` encodes its grayscale maps into `yuv420p` (`yuv444p10le`/`p010le` at `--bit_depth 16bit`) whatever the method, and `--segment` always writes `prores_segment` (ProRes 4444 with alpha); neither applies the BT.709 conversion. `png`/`jpeg` write a numbered sequence (one file for a single-image input) and carry no audio. The AMF encoders (`h264_amf`, `hevc_amf`, `hevc_amf_10bit`) have not yet been run on an AMD GPU.

> **Note:** the `<method>_nelux` names (`x264_nelux`, `prores_nelux`, ...) from when the in-process encoders were opt-in are gone: use the plain name. TAS stops with that replacement if it is given one.

#### High-Quality Presets

| Preset | Encoding Time | Quality | File Size | Use Case |
|--------|---------------|---------|-----------|----------|
| **slow_x264** | ⚡ | ⭐⭐⭐⭐⭐ | Large | Archival quality |
| **slow_nvenc_h264** | ⚡⚡ | ⭐⭐⭐⭐ | Medium | Quality NVIDIA H.264 |
| **slow_x265** | ⚡ | ⭐⭐⭐⭐⭐ | Medium | Best compression |
| **slow_nvenc_h265** | ⚡⚡ | ⭐⭐⭐⭐ | Medium | Quality NVIDIA HEVC |
| **slow_av1** | ⚡ | ⭐⭐⭐⭐⭐ | Small | Future standard |
| **slow_nvenc_av1** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Small | Quality NVIDIA AV1 |

#### Special Output Formats

| Format | Speed | Quality | Use Case | Notes |
|--------|-------|---------|----------|-------|
| **prores** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Professional editing | Large files |
| **prores_segment** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Segmentation output | With alpha channel |
| **gif** | ⚡⚡⚡ | ⭐⭐ | Web/social media | Animated GIF |
| **png** | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ | Image sequence | Lossless frames |
| **jpeg** | ⚡⚡⚡ | ⭐⭐⭐⭐ | Image sequence | Much smaller frames, 8-bit lossy |
| **vp9** | ⚡⚡ | ⭐⭐⭐⭐ | Web delivery | Open codec |
| **lossless** | ⚡ | ⭐⭐⭐⭐⭐ | Archival | No compression |
| **lossless_nvenc** | ⚡⚡ | ⭐⭐⭐⭐⭐ | Fast lossless | Hardware lossless |

### 🎯 Encoder Recommendations

**For Anime Content:**
```bash
--encode_method x264_animation_10bit  # Best anime encoding
```

**For Speed:**
```bash
--encode_method nvenc_h265  # Hardware acceleration
```

**For File Size:**
```bash
--encode_method x265  # Best compression
```

**For Maximum Quality:**
```bash
--encode_method slow_x265  # Slow but excellent
```

---

## 🧭 Stages and values

The frame-loop stages are `--dedup`, `--restore`, `--upscale`, `--interpolate`, `--smooth_dedup` and `--resize`. They run in the order you type them. Every stage except `--smooth_dedup` may be typed any number of times, and each one takes its own settings as values right after the flag:

```bash
./python.exe ./main.py --input video.mp4 \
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
| `--restore` | one or more restore methods, run in the order given (one stage) | - | - | - | - | `method=` (repeatable) | - |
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
| `0.5`, `0.5x`, `50%`, `scale=0.5` | scale both sides; each side is rounded to an even number, at least 16 |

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
- A repeated `--restore` reuses the whole method list.
- `resample=` does not carry over: only the first interpolation may resample (`--interpolate rife4.26 resample=2 --interpolate 2x` resamples once, then interpolates twice).
- An `--upscale` that names its own method does not reuse a previous custom model.
- Each stage loads its own model, so VRAM adds up.
- Stages are named `upscale`, `upscale#2`, ... in the log; error messages say `upscale #2 (span)`.
- The output name repeats the kind's suffix in chain order: `--interpolate --interpolate 3x` gives `-Int2-Int3`, a resize adds its target (`-Resize1440p`) and a resampling stage its passes (`-Resample2`).

### Long flags

`--restore_method`, `--upscale_method`, `--upscale_factor`, `--upscale_batch`, `--custom_model`, `--interpolate_method`, `--interpolate_factor`, `--ensemble`, `--dynamic_scale`, `--static_step`, `--interpolate_resample` and `--smooth_dedup_method`/`_sens`/`_max_span`/`_max_diff` keep working:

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

- In a Windows `.bat`/`.cmd` file, `%` must be written `%%`: `--smooth_dedup 40%%`. `sens=40` needs no escaping and work in every shell.
- Quote values with spaces: `--upscale "D:/my models/4x_custom.pth"`.

### Removed flags

| Removed | Use instead |
|---------|-------------|
| `--resize --resize_factor 0.5` | `--resize 0.5`. Typed first, it is the same decoder resize, bit-identical. |
| `--output_scale 2560x1440` | `--resize 2560x1440` typed last. It resizes in the chain (bicubic) instead of in the encoder (bilinear). Standalone capabilities take one `--resize` at decode instead; they no longer scale in the encoder. |
| `--resize` with no value | `--resize <target>` |

Using a removed flag stops with a message naming its replacement. The JSON keys `output_scale`, `resize_factor`, `half` and `"resize": true/false` do the same.

### Examples

```bash
# Two upscalers, one after the other
./python.exe ./main.py --input in.mp4 --upscale span --upscale shufflecugan

# Downscale a 4K source before upscaling (done by the decoder)
./python.exe ./main.py --input in.mp4 --resize 1080p --upscale span

# Final size, the replacement for --output_scale
./python.exe ./main.py --input in.mp4 --upscale span --interpolate rife4.26 --resize 2560x1440

# Interpolate twice: 2x, then 3x on the result (6x in total)
./python.exe ./main.py --input in.mp4 --interpolate rife4.26 --interpolate 3x

# Re-time anime on twos without duplicate detection (resample only, same frame rate), then double it
./python.exe ./main.py --input in.mp4 --interpolate rife4.26 1x resample=2 --scenechange --interpolate 2x

# Smooth the motion of anime on twos (2x), then double it again: 4x the source frame rate
./python.exe ./main.py --input in.mp4 --smooth_dedup rife4.26 --interpolate 2x

# Restore before and after upscaling, three restore stages
./python.exe ./main.py --input in.mp4 --restore deh264_real --upscale span --restore scunet --restore anime1080fixer

# CPU restore, then a resize
./python.exe ./main.py --input in.mp4 --restore scunet-directml --resize 0.5

# key=value form, any order
./python.exe ./main.py --input in.mp4 --interpolate factor=2.5 method=rife4.26 ensemble

# A custom model, with a long flag as the default for every upscale
./python.exe ./main.py --input in.mp4 --upscale_factor 4 --upscale "D:/models/4x_custom.pth" --upscale maxine-high

# The long-flag spelling still works and means the same as before
./python.exe ./main.py --input in.mp4 --interpolate --interpolate_method rife4.26 --interpolate_factor 3
```

## 📄 JSON Config Files

`--json <path>` loads options from a JSON file instead of the command line. It must be supplied alone (no other CLI flags); the script refuses to mix JSON with other CLI arguments. Unknown keys are reported and ignored. The key order in the file is the processing order, the same rule as the command line. A key that carries its default value takes no place in the order.

`"chain"` describes the stages with the command line's value grammar, one string per stage, in processing order. The first word is the stage (`restore`, `upscale`, `interpolate`, `smooth_dedup`, `resize`; `dedup` is not a stage and is refused), the rest are its values. Entries are split like a shell line, so quote paths with spaces:

```json
{
  "input": "episode.mkv",
  "chain": ["resize 1440p", "upscale span", "interpolate rife4.26 3x", "upscale \"D:/my models/4x.pth\"", "restore scunet nafnet"],
  "encode_method": "x265_10bit"
}
```

- `"chain"` cannot be combined with a per-stage key (`upscale`, `upscale_method`, `upscale_factor`, `upscale_batch`, `custom_model`, `interpolate*`, `ensemble`, `dynamic_scale`, `static_step`, `smooth_dedup*`, `restore*`, `resize`); put those values on the entries instead. Global keys (`precision`, `slowmo`, `scenechange`, encode options, ...) are fine.
- An empty list means no frame-loop stages. A non-string or empty entry, or an unknown stage name, is an error naming the entry's index (`"chain"[2]`).
- `"interpolate_resample"` configures the first interpolation, the smooth-dedup one included, where it is an error. A front end must send `0` (or leave the key out) while `--smooth_dedup` is selected; with no interpolation at all a non-zero value only warns.
- Without `"chain"`, the key-order form below works as before: one stage per kind. `"resize": "1440p"` (or `0.5`) is a resize stage at that key's position; `"resize": true/false`, `"output_scale"`, `"resize_factor"` and `"half"` (now `"precision": "fp16"` or `"fp32"`) were removed and stop with a message.

> A JSON key only turns a capability on when its value **differs from the default**. `{"upscale_method": "span"}` enables upscaling; `{"upscale_method": "shufflecugan"}` (the default) does not — say `"upscale": true` for that. And a capability the file names explicitly wins: `"upscale": false` alongside `"upscale_method"` stays off. A `null` value keeps that option's default; on a switch (`"upscale"`, `"moblur"`, ...) it means off.

---

## ❓ Troubleshooting & FAQ

### 🔧 Common Issues

<details>
<summary><b>💾 Out of Memory Errors</b></summary>

**Symptoms:** CUDA/GPU memory errors during processing

**Solutions:**
1. **Reduce resolution:** Put `--resize 0.5` before `--upscale`
2. **Use FP16:** `--precision fp16` (default)
3. **Switch models:** Try "lite" variants (e.g., `rife4.22-lite`)
4. **Process shorter clips:** Use `--inpoint` and `--outpoint`

**Model Memory Requirements:**
- Lite models: 2-4GB VRAM
- Standard models: 4-8GB VRAM  
- Large models: 8-12GB VRAM
</details>

<details>
<summary><b>🐌 Slow Processing Speed</b></summary>

**Symptoms:** Very slow processing, low GPU utilization

**Solutions:**
1. **Use TensorRT:** Add `-tensorrt` to model names
2. **Enable compilation:** Use `--compile_mode max`
3. **Check GPU drivers:** Update to latest
4. **Verify CUDA:** Ensure CUDA 11.8+ installed
5. **Close other apps:** Free up GPU memory

**Performance Optimization:**
```bash
# Maximum speed configuration
--precision fp16 --static
--upscale_method shufflecugan-tensorrt
--interpolate_method rife4.22-lite-tensorrt
```
</details>

<details>
<summary><b>❌ Model Loading Failures</b></summary>

**Symptoms:** "Model not found" or loading errors

**Solutions:**
1. **Check internet:** Weights download on demand on first use; ensure a stable connection
2. **Clear cache:** Delete model cache and re-download
3. **Check disk space:** Ensure adequate free space (5GB+)
</details>

<details>
<summary><b>🎨 Quality Issues</b></summary>

**Symptoms:** Artifacts, blurriness, or poor quality

**Solutions:**
1. **Adjust encoding:** Try `--encode_method x264_animation_10bit`
2. **Reduce compression:** Try a `slow_*` or `lossless*` `--encode_method`
3. **Try different models:** Test `span-tensorrt` for upscaling
4. **Add restoration:** Use `--restore --restore_method nafnet`
5. **Check input quality:** Ensure source isn't heavily compressed

**Quality Settings:**
```bash
# Maximum quality processing
--upscale_method span-tensorrt
--interpolate_method rife4.25 --ensemble
--restore --restore_method nafnet
--encode_method slow_x265
--precision fp32
```
</details>

### 💡 Performance Tips

**🚀 Speed Optimization:**
- Use TensorRT models on RTX GPUs
- Enable `--compile_mode max` for CUDA
- Process shorter segments for testing
- Use "lite" model variants for low-end hardware

**🎨 Quality Optimization:**
- Use `--precision fp32` for maximum precision
- Use `--ensemble` for interpolation
- Add `--restore` for old or compressed content
- Use 10-bit encoding for better gradients

**💾 Memory Management:**
- Monitor GPU memory usage
- Put `--resize 0.5` first to reduce memory load
- Process in segments for long videos
- Close unnecessary applications

### 🔍 Debug Information

**Check System Compatibility:**
```bash
./python.exe ./main.py --benchmark  # Test performance without output
```

**Verify Model Installation:**
```bash
./python.exe ./main.py --list_methods  # Shows every model, grouped by capability
```

**Monitor Resource Usage:**
- Use Task Manager (Windows) or htop (Linux)
- Check GPU memory with nvidia-smi (NVIDIA)
- Monitor disk space during processing

---

## 💡 Complete Usage Examples

### 🎬 Workflow Examples

<details>
<summary><b>📺 Basic Anime Enhancement</b></summary>

```bash
# Simple 2x upscaling with motion smoothing
./python.exe ./main.py --input "anime_episode.mp4" \
  --upscale \
  --interpolate \
  --output "enhanced_anime.mp4"
```
**Processing:** 1080p → 2160p, 24fps → 48fps  
**Time:** ~2x video length  
**Quality:** Good for most anime content
</details>

<details>
<summary><b>🎨 High-Quality Anime Processing</b></summary>

```bash
# Professional-grade enhancement
./python.exe ./main.py --input "anime_movie.mkv" \
  --upscale --upscale_method span-tensorrt \
  --interpolate --interpolate_method rife4.25 --ensemble \
  --restore --restore_method nafnet \
  --encode_method x264_animation_10bit \
  --bit_depth 16bit
```
**Processing:** Maximum quality with all enhancements  
**Time:** ~5x video length  
**Quality:** Theatrical quality output
</details>

<details>
<summary><b>⚡ Fast Batch Processing</b></summary>

```bash
# Speed-optimized for multiple files
./python.exe ./main.py --input "batch_list.txt" \
  --upscale --upscale_method shufflecugan-tensorrt \
  --interpolate --interpolate_method rife4.22-lite-tensorrt \
  --encode_method nvenc_h265 \
```
**Processing:** Fast hardware encoding  
**Time:** ~1x video length  
**Quality:** Good with maximum speed
</details>

<details>
<summary><b>🎮 Gaming Content Enhancement</b></summary>

```bash
# Optimized for gaming footage
./python.exe ./main.py --input "gameplay.mp4" \
  --upscale --upscale_method open-proteus-tensorrt \
  --interpolate --interpolate_method rife4.20-tensorrt \
  --encode_method nvenc_h264
```
**Processing:** Optimized for gaming content  
**Time:** ~1.5x video length  
**Quality:** Optimized for gaming content
</details>

<details>
<summary><b>🎞️ Old Content Restoration</b></summary>

```bash
# Comprehensive restoration workflow
./python.exe ./main.py --input "old_video.avi" \
  --upscale --upscale_method span-tensorrt \
  --interpolate --interpolate_method rife4.25 \
  --restore --restore_method nafnet autocas \
  --encode_method slow_x265 \
  --bit_depth 16bit
```
**Processing:** Maximum restoration and enhancement  
**Time:** ~6x video length  
**Quality:** Restored vintage content
</details>

<details>
<summary><b>🌐 YouTube Processing</b></summary>

```bash
# Direct YouTube enhancement
./python.exe ./main.py --input "https://youtube.com/watch?v=VIDEO_ID" \
  --upscale --upscale_method shufflecugan-tensorrt \
  --interpolate --interpolate_method rife4.22-tensorrt \
  --inpoint 30 --outpoint 180 \
  --encode_method x264_animation
```
**Processing:** Downloads and enhances YouTube content  
**Time:** Download time + 2x clip length  
**Quality:** Good for YouTube source material
</details>

<details>
<summary><b>🎭 Segmentation & Depth</b></summary>

```bash
# Generate segmentation and depth maps
./python.exe ./main.py --input "anime_scene.mp4" \
  --upscale --upscale_method span-tensorrt \
  --segment --segment_method anime-tensorrt \
  --depth --depth_method small_v2-tensorrt --depth_quality low \
  --encode_method prores
```
**Processing:** Creates segmentation masks and depth maps  
**Time:** ~4x video length  
**Output:** Video + segmentation + depth data
</details>

### 🎯 Parameter Combinations

**Memory-Constrained Systems:**
```bash
--upscale_method rtmosr-tensorrt \  # Lightweight model
--interpolate_method rife4.22-lite-tensorrt \  # Lite variant
--precision fp16  # the default
```

**Maximum Quality (Slow):**
```bash
--upscale_method open-proteus-tensorrt \
--interpolate_method rife4.25 --ensemble \
--restore --restore_method anime1080fixer-tensorrt \
--encode_method slow_x265 \
```

**Balanced Performance:**
```bash
--upscale_method shufflecugan-tensorrt \
--interpolate_method rife4.22-tensorrt \
--encode_method x264_animation_10bit \
```

---

<div align="center">

### 🎯 Ready to enhance your videos?

[![Discord](https://img.shields.io/discord/1041502781808328704?style=for-the-badge&logo=discord&logoColor=white&label=Join%20Discord&color=5865F2)](https://discord.gg/hwGHXga8ck)
[![GitHub](https://img.shields.io/github/stars/NevermindNilas/TheAnimeScripter?style=for-the-badge&logo=github&label=Star%20on%20GitHub&color=yellow)](https://github.com/NevermindNilas/TheAnimeScripter)

</div>

---

> **📚 Need more help?** Join our [Discord community](https://discord.gg/hwGHXga8ck) for real-time support and examples!

*Last updated: January 2025 | TAS Version: Latest*
