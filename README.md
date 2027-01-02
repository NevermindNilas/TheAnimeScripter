<div align="center">

# 🎬 The Anime Scripter

**AI video enhancement for anime and beyond, on a free and open-source engine.**<br>
Upscale, interpolate and restore in a single GPU pass from the CLI, a Windows desktop app, or directly inside After Effects.

[![Latest release](https://img.shields.io/github/release/NevermindNilas/TheAnimeScripter.svg?style=flat-square&color=blue&label=Release)](https://github.com/NevermindNilas/TheAnimeScripter/releases/latest)
[![Stars](https://img.shields.io/github/stars/NevermindNilas/TheAnimeScripter?style=flat-square&color=yellow)](https://github.com/NevermindNilas/TheAnimeScripter)
[![Discord members](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FhwGHXga8ck%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&label=Discord%20members&style=flat-square&logo=discord&logoColor=white&color=5865F2)](https://discord.gg/hwGHXga8ck)
[![Sponsors](https://img.shields.io/github/sponsors/NevermindNilas?style=flat-square&logo=githubsponsors&label=Sponsors&color=ea4aaa)](https://github.com/sponsors/NevermindNilas)
[![Engine licence](https://img.shields.io/github/license/NevermindNilas/TheAnimeScripter?style=flat-square&color=orange&label=Engine%20licence)](LICENSE)

[![Download](https://img.shields.io/badge/Download-Desktop_app,_AE_panel,_CLI-0078D4?style=for-the-badge)](#-get-tas)
[![Watch the trailer](https://img.shields.io/badge/Watch-3.0_trailer-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/kn5nk5TYsNg)
[![Sponsor](https://img.shields.io/badge/Free_or_%243%2Fmonth-What_you_get-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](#-free-paid-and-closed-source)
[![Website](https://img.shields.io/badge/Website-tas.nevermindnilas.dev-2EA043?style=for-the-badge)](https://tas.nevermindnilas.dev)

<img src="https://tas.nevermindnilas.dev/assets/demo-adore-2x.webp" width="700" alt="TAS Adore 2x upscale demo">

*720p master → Adore 2x. [More demos](https://tas.nevermindnilas.dev)*

</div>

## ✨ Why TAS

- **Anime-first models.** Line-art-tuned upscalers (ShuffleCUGAN, Adore, Fallin, AniScale 2, Cyte), RIFE up to 4.26, anime depth (Limbo) and anime segmentation, plus general-purpose models for live action and games.
- **One pass, in memory.** Decode → restore → interpolate ↔ upscale → encode runs as one pipeline with no intermediate files. NVDEC decoding, hand-written CUDA kernels, TensorRT engines and CUDA graphs keep the GPU busy.
- **Built for animation.** `--smooth_dedup` detects frames held on twos and threes and interpolates across them while keeping the original length and audio. `--scenechange` holds the frame at hard cuts so nothing morphs between shots. `--mask` keeps HUDs and hardsubs from warping.
- **Fast on NVIDIA.** The `-kernel` backend runs almost every model on hand-written CUDA kernels, with no engine build: RIFE runs 1.8× to 4.1× the speed of its TensorRT engine at 1080p, DistilDRBA 4.4×.
- **Runs on most GPUs.** CUDA, TensorRT, DirectML, OpenVINO, NCNN/Vulkan, Apple Silicon (MPS) and AMD ROCm on Linux and Windows.
- **Works where you edit.** A native After Effects panel, a standalone desktop app and a scriptable CLI with batch input and YouTube URLs.

## 🧰 What it does

| Feature | Flag | Models | Backends |
|---|---|---|---|
| **Upscale** | `--upscale` | ShuffleCUGAN, Adore, Fallin Soft/Strong, Cyte, SPAN, Open-Proteus, AniScale 2, RTMoSR, Saryn, Gauss, SmoSR, FigSR, SMoVSR, AnimeSR, ArtCNN, NVIDIA Maxine VSR, your own Spandrel/ONNX model | CUDA · Kernel · TRT · DML · OpenVINO · NCNN · MPS · ROCm |
| **Interpolate** | `--interpolate` | RIFE 4.6 – 4.26 (lite / heavy / ultra), RIFE Elexor, DistilDRBA, GMFSS Fortuna, NeuFlow v2 (GMFSS, also an ultra mode), NVIDIA Maxine Frame Generation | CUDA · Kernel · TRT · DML · OpenVINO · NCNN · MPS · ROCm |
| **Restore** (chainable) | `--restore` | Anime1080Fixer, SCUNet, NAFNet, DPIR, DeJPEG, DeH264, GaterV3, HurrDeblur, DeHalo, deepDeband, FastLineDarken, LineThinner, AutoCAS, Maxine denoise/deblur | CUDA · Kernel · TRT · DML · OpenVINO · MPS · ROCm |
| **Dedup** | `--dedup` / `--smooth_dedup` | Block (default), DedupNet, SSIM, MSE, VMAF, FlowNetS | CPU · CUDA · Kernel · ROCm |
| **Depth maps** | `--depth` | Depth Anything V2 & 3, Video Depth Anything, Limbo V1/V2/V3 (anime), DA3 streaming, MoGe-3 | CUDA · Kernel · TRT · DML · OpenVINO · MPS · ROCm |
| **Segmentation** | `--segment` | Anime Segmentation, BiRefNet (anime) | CUDA · Kernel · TRT · DML · ROCm |
| **Object detection** | `--obj_detect` | YOLOv9 (MIT) S / M / L | Kernel · TRT · DML · OpenVINO |
| **Scene detection** | `--autoclip` / `--scenechange` | PySceneDetect, TransNetV2, OmniShotCut, MaxxViT, SSIM/MSE | CPU · CUDA · Kernel · TRT · DML · ROCm |
| **Stabilize** | `--stabilize` | Classic (feature tracking), DUT (deep mesh warp) | CPU · CUDA · Kernel · ROCm |
| **Motion blur** | `--moblur` | RIFE-driven shutter simulation | CUDA · Kernel · TRT · DML · MPS · ROCm |

Decoding and encoding run in-process through [Nelux](https://github.com/NevermindNilas/Nelux): x264/x265/AV1/VP9, NVENC, QSV, AMF, ProRes (with alpha), lossless, GIF and PNG/JPEG sequences.

**Kernel** is the `-kernel` backend: NVIDIA RTX 30 series or newer, or an AMD Radeon RX 7000 / RX 9000 with ROCm (experimental), on Windows and Linux. It runs the CUDA method's own weights on the `tas-kernels` package, installed by the NVIDIA and ROCm requirement profiles. `-kernel` methods are every CUDA method of the table above (dedup: `block`, `dedupnet` and `flownets`), Adore, ArtCNN, the MaxxViT scene detector and YOLOv9, plus GMFSS and NeuFlow, which have no other backend. On AMD the kernels cover RIFE, DistilDRBA, GMFSS, NeuFlow, Limbo and the Compact, SPAN, Real-CUGAN and RealPLKSR upscalers and restorers; every other `-kernel` method falls back there. On an older GPU, or without the package, the stage warns and runs the CUDA method (ArtCNN, Adore, MaxxViT and YOLOv9, which have none, another build of theirs; GMFSS and NeuFlow stop instead).

**[PARAMETERS.MD](PARAMETERS.MD)** has every flag, every model with its backends, and recommendations by content type.

## 💸 Free, paid and closed source

**The CLI is free with everything unlocked. The two apps are free too, but their faster GPU backends cost $3 a month.**

| | CLI | Standalone and After Effects panel |
|---|---|---|
| **Free** | Every model on every backend | Models on DirectML, NCNN and the CPU |
| **From $3 a month** | Nothing to unlock | CUDA, TensorRT, Kernel, Maxine, ROCm, OpenVINO and Apple MPS, plus NeuFlow, our best interpolation model, and the Limbo depth models¹ |
| **Source code** | Open, [AGPL-3.0](LICENSE) | Closed |

- **The Kernel backend is closed source everywhere.** The `-kernel` methods use a separate package, `tas-kernels`. It costs nothing in the CLI, but its license only allows use inside the official TAS: from the command line, by your own private scripts, or by our two apps. Modified TAS builds (except to test a change meant for TAS), other people's apps and scripts shared with others may not use it without our permission. Only GMFSS and NeuFlow need it; everything else runs without it.
- **On a Mac**, the free apps interpolate and upscale through NCNN. Most other steps need MPS, so they need the $3 tier.
- **NVENC encoding** is part of the $3 tier in the After Effects panel. In Standalone it is free.
- **How to pay:** [GitHub Sponsors](https://github.com/sponsors/NevermindNilas) or [Patreon](https://www.patreon.com/NevermindNilas), then link that account in the app. One subscription covers both apps.

¹ In the After Effects panel, Limbo V2 on DirectML is free.

## 📦 Get TAS

| Edition | Platform | What it is |
|---|---|---|
| **[TAS-Standalone](https://github.com/NevermindNilas/TheAnimeScripter/releases/latest)** | Windows, macOS (Apple Silicon), Linux x86_64 | Desktop app with its own backend: no Python, no terminal. Toggle steps into a chain, watch the live preview and save presets. |
| **[TAS-AdobeEdition](https://github.com/NevermindNilas/TheAnimeScripter/releases/latest)** | Windows, macOS | After Effects 2022+ panel. Follow the [installation guide](https://tas.nevermindnilas.dev/after-effects/) or the [video tutorial](https://youtu.be/JAdZ3z-os_A). |
| **[CLI](https://github.com/NevermindNilas/TheAnimeScripter/releases/latest)** | Windows, macOS 15+ (Apple Silicon), Linux x86_64 | Every option, scriptable. What changed in each release: [CHANGELOG.MD](CHANGELOG.MD). |

<table>
<tr>
<td align="center"><img src="docs/assets/standalone-gui.webp" width="480" alt="TAS-Standalone"><br><sub>TAS-Standalone</sub></td>
<td align="center"><img src="https://tas.nevermindnilas.dev/assets/adobe-gui.webp" width="220" alt="TAS in After Effects"><br><sub>After Effects panel</sub></td>
</tr>
</table>

Models download on first use, so the first run with a new model takes longer.

### Which backend fits your GPU

| Hardware | Use |
|---|---|
| NVIDIA RTX 30 – 50 | `-kernel` where the method has one (fastest, no engine build), otherwise `-tensorrt` or CUDA (default) |
| NVIDIA RTX 20 / GTX 16 | CUDA (default) or `-tensorrt` for maximum speed |
| NVIDIA GTX 10 and older | `-directml` |
| AMD / Intel on Windows | `-directml`, or `-openvino` on Intel |
| AMD / Intel on Linux | `-ncnn` for RIFE, `shufflecugan` and `span`, or `-rocm` on AMD. `-directml` and `-openvino` run on the CPU here |
| AMD on Linux or Windows | `-rocm`, or `-kernel` on an RX 7000 / RX 9000 (both experimental, need a ROCm profile) |
| Apple Silicon (M1+) | `-mps` |
| Anything with Vulkan | `-ncnn`: RIFE, `shufflecugan` and `span`, on AMD, Intel and NVIDIA GPUs |

NVIDIA Maxine methods need an RTX card (Frame Generation needs an RTX 40 or 50).

## 🚀 Quick start

Windows CLI one-liner. It installs into a `TheAnimeScripter` folder in the current directory and asks whether to add that folder to PATH:

```powershell
iwr -useb https://tas.nevermindnilas.dev/install.ps1 | iex
```

Then run it. Without the installer, use `python main.py` in place of `tas`:

```sh
# 2x interpolation, then 2x upscale, anime defaults
tas --input episode.mp4 --interpolate --upscale

# Values pick the model: RIFE 4.25 + ShuffleCUGAN on the CUDA kernels (RTX 30+), then resized to 4K
tas --input episode.mp4 --interpolate rife4.25-kernel --upscale shufflecugan-kernel --resize 4k

# Stages repeat, in the order typed: 720p → span → RIFE 4.26 2x → RIFE 4.26 3x (6x in total)
tas --input episode.mp4 --resize 720p --upscale span --interpolate rife4.26 --interpolate 3x

# Anime on twos → smooth motion, same length, cuts left untouched
tas --input episode.mp4 --smooth_dedup --scenechange

# Chain restorers, encode 10-bit
tas --input old_show.mkv --restore deh264_real anime1080fixer --encode_method x265_10bit

# Temporally stable depth map
tas --input clip.mp4 --depth_method video_small_v2
```

`--input` also takes folders, `;`-separated lists, `.txt` batch files and URLs. Run `tas --list_methods` to explore, or `tas -h` for every option. Stages run in the order you type them (`--upscale --interpolate` upscales first), any stage can be typed again, and each takes its settings as values (`--upscale span 2x`, `--interpolate rife4.26 3x`, `--resize 1440p`); the `--upscale_method`-style flags still work. See PARAMETERS.MD, Stages and values.

<details>
<summary><b>Run from source</b></summary>

TAS targets **Python 3.14**. Install the base requirements plus the profile for your platform:

```sh
python -m pip install -r requirements.txt -r extra-requirements-windows.txt
python main.py -h
```

| Profile | For |
|---|---|
| `extra-requirements-windows.txt` / `-linux.txt` | NVIDIA: CUDA, `-kernel` (`tas-kernels`), TensorRT, Maxine, plus everything in lite |
| `extra-requirements-windows-lite.txt` | No CUDA: DirectML/OpenVINO, NCNN, CPU |
| `extra-requirements-linux-lite.txt` | No CUDA: NCNN (Vulkan) and CPU |
| `extra-requirements-linux-rocm.txt` / `-windows-rocm.txt` | AMD ROCm (experimental), with `-kernel` (`tas-kernels`) for the RX 7000 and RX 9000. On Windows install it with `--download_requirements windows-rocm`, which adds the kernels for your GPU |
| `extra-requirements-macos.txt` | Apple Silicon (MPS, macOS 15 or newer) |
| `extra-requirements-macos-lite.txt` | macOS, CPU only (`macos-lite`; same packages, MPS left unused) |

Or let TAS install a profile for you: `python main.py --download_requirements` (it asks which to use, or picks one from your hardware when run without a terminal), or pass one by name, e.g. `--download_requirements linux-rocm`.

FFmpeg is only needed for YouTube URL inputs, where yt-dlp merges the downloaded video and audio with it. TAS downloads it the first time you give it a URL; on macOS it runs `brew install ffmpeg` instead ([Homebrew](https://brew.sh) itself must already be installed). FFmpeg is GPL, so TAS does not ship it.

Portable builds: see [BUILD.md](BUILD.md).

</details>

## 🙏 Credits

TAS builds on the work of many model authors and open-source projects. Third-party license notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<details>
<summary><b>Models & research</b></summary>

| Contributor | Contribution |
|---|---|
| [hzwer](https://github.com/hzwer) | [RIFE](https://github.com/hzwer/Practical-RIFE) interpolation |
| [Elexor](https://github.com/elexor) | Modified RIFE (RIFE Elexor) |
| [routineLife1](https://github.com/routineLife1) | [DistilDRBA](https://github.com/routineLife1/DistilDRBA) |
| [98mxr](https://github.com/98mxr) / [HolyWu](https://github.com/HolyWu) | GMFSS Fortuna, [vs-gmfss_fortuna](https://github.com/HolyWu/vs-gmfss_fortuna) |
| [HolyWu](https://github.com/HolyWu) | [vs-animesr](https://github.com/HolyWu/vs-animesr) |
| [TencentARC](https://github.com/TencentARC) | [AnimeSR](https://github.com/TencentARC/AnimeSR) |
| [styler00dollar (SUDO)](https://github.com/styler00dollar) | ShuffleCUGAN & ONNX models ([VSGAN-tensorrt-docker](https://github.com/styler00dollar/VSGAN-tensorrt-docker)) |
| [renarchi](https://github.com/renarchi) | Adore, Fallin Soft & Strong |
| [Sirosky](https://github.com/Sirosky) | Open-Proteus, AniScale 2 ([Upscale-Hub](https://github.com/Sirosky/Upscale-Hub)) |
| [umzi](https://github.com/umzi2) | RTMoSR, GaterV3, SMoVSR weights |
| [Kim2091](https://github.com/Kim2091) | [DIS](https://github.com/Kim2091/DIS) architecture (Gauss) |
| [Artoriuz](https://github.com/Artoriuz) | [ArtCNN](https://github.com/Artoriuz/ArtCNN) |
| [Phhofm](https://github.com/Phhofm/models) | DeJPEG & DeH264 restoration |
| [Zarxrax](https://github.com/Zarxrax) | Anime1080Fixer, [BiRefNet-Real_Anime](https://huggingface.co/Zarxrax/BiRefNet-Real_Anime) |
| [ZhengPeng7](https://github.com/ZhengPeng7) | [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) architecture |
| [SkyTNT](https://github.com/SkyTNT) | [Anime segmentation](https://github.com/SkyTNT/anime-segmentation) |
| [Raymond Zhou et al.](https://github.com/RaymondLZhou) | [deepDeband](https://github.com/RaymondLZhou/deepDeband) |
| [DepthAnything](https://github.com/DepthAnything) / ByteDance | [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything), Depth Anything 3 |
| [Annbless](https://github.com/Annbless) | [DUT](https://github.com/Annbless/DUTCode) video stabilization |
| [soCzech](https://github.com/soCzech) | [TransNetV2](https://github.com/soCzech/TransNetV2) shot detection |
| [MultimediaTechLab](https://github.com/MultimediaTechLab) / [ibaiGorordo](https://github.com/ibaiGorordo) | [YOLOv9 (MIT)](https://github.com/MultimediaTechLab/YOLO), [ONNX port](https://github.com/ibaiGorordo/ONNX-YOLOv9-MIT-Object-Detection) |
| [microsoft/MoGe](https://github.com/microsoft/MoGe) (Microsoft) | MoGe-3 depth |
| [UVA Computer Vision Lab](https://github.com/UVA-Computer-Vision-Lab) | [OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut) shot detection |
| [enhancr](https://github.com/enhancr) | [SMoVSR](https://github.com/enhancr/SMoVSR) architecture, SmoSR, FigSR |
| [pifroggi](https://github.com/pifroggi) | [TemporalFix](https://github.com/pifroggi/vs_temporalfix) temporal stabilisation (`--restore temporalfix`) |
| [herlegon](https://github.com/herlegon) (Jep Etau) | [py_temporalfix](https://github.com/herlegon/py_temporalfix): encode-once TemporalFix inference |
| [AMD GPUOpen](https://github.com/GPUOpen-Effects) | [FidelityFX CAS](https://github.com/GPUOpen-Effects/FidelityFX-CAS) (AutoCAS) |
| [NVIDIA](https://developer.nvidia.com/maxine) | Maxine Video Effects SDK (VSR, denoise/deblur, Frame Generation) via `nvidia-vfx` |

</details>

<details>
<summary><b>Frameworks & tools</b></summary>

| Project | Used for |
|---|---|
| [FFmpeg](https://github.com/FFmpeg/FFmpeg) | Codecs and containers (inside Nelux); URL download merging (yt-dlp) |
| [spandrel](https://github.com/chaiNNer-org/spandrel) (chaiNNer-org; vendored [TNTwise](https://github.com/TNTwise) fork) | Model architectures, custom models |
| [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) (nihui), [TNTwise fork](https://github.com/TNTwise/rife-ncnn-vulkan), [Python wrapper](https://github.com/media2x/rife-ncnn-vulkan-python) (media2x) | NCNN/Vulkan RIFE |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | URL input |
| [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) | Scene detection |
| [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) (JeffreyXiang) | MoGe-3 sparse refiner |
| [bolt-cep](https://github.com/hyperbrew/bolt-cep) (Hyperbrew) | After Effects panel framework |

</details>

**Collaborators:** [Trentonom0r3](https://github.com/Trentonom0r3) (TAS Adobe Edition) · [Adegerard](https://github.com/adegerard) (architecture & optimization suggestions)

> Missing someone? Email [nilascontact@gmail.com](mailto:nilascontact@gmail.com) or open an issue.

<div align="center">

<a href="https://github.com/NevermindNilas/TheAnimeScripter/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=NevermindNilas/TheAnimeScripter" alt="Code contributors" />
</a>

[![Star History Chart](https://star-history.dera.page/svg?repos=NevermindNilas/TheAnimeScripter&type=Date)](https://star-history.dera.page/#NevermindNilas/TheAnimeScripter&Date)

Licensed under [AGPL-3.0](LICENSE). Some model weights carry their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The apps and the `tas-kernels` package are closed source: see [Free, paid and closed source](#-free-paid-and-closed-source).

</div>
