# Build Instructions

## Prerequisites

- Python 3.14 installed and accessible from PATH
- Windows 11, Linux, or Apple Silicon macOS 15 or newer (PyTorch 2.15's MPS backend needs it)

The build does not need FFmpeg on the build machine, and deliberately does not bundle it: FFmpeg is GPL, so shipping it inside a release asset would make TAS a redistributor. TAS itself decodes and encodes through the `nelux` wheel, which carries its own FFmpeg libraries; only YouTube URL inputs need the FFmpeg executables (for yt-dlp), which TAS obtains on first use — Windows and Linux download them, macOS installs them via Homebrew.

## Build Process

### Quick Start
Run this from the repository root to build the portable bundle for the platform you are on:
```sh
python build.py
```

The build uses [requirements.txt](requirements.txt) plus the runtime-specific
requirements files as the source of truth for portable dependency installation.
On macOS the build produces an Apple Silicon (arm64) portable Python bundle. The macOS runtime dependencies are not installed at build time: the bundle is pre-seeded with the `macos-mps` profile, and TAS installs them on first run on the user's machine from
`extra-requirements-macos.txt`.

### Output Location
After successful compilation, the executable files will be located in:
```
dist-portable/main/
```

## Runtime Dependencies

TAS automatically downloads and installs additional dependencies as needed:
- Core dependencies are installed from `requirements.txt`
- Runtime profiles are installed from the matching `extra-requirements-*.txt` file with pip

All downloaded dependencies are placed in the same directory as the executable.

## Usage

For detailed usage instructions, refer to:
- [PARAMETERS.MD](PARAMETERS.MD) for comprehensive parameter documentation
- Or run the help command:
```sh
.\python.exe .\main.py -h
```

Linux and macOS portable builds are started through the bundled launcher script instead:

```sh
./run.sh -h
```

Linux x86_64 releases ship as `TAS-<version>-Linux-x86_64.tar.gz`, which holds the bundle's contents with no top-level folder and no dependency profile:

```sh
mkdir TAS && tar -xzf TAS-<version>-Linux-x86_64.tar.gz -C TAS && cd TAS
./run.sh --download_requirements linux-cuda   # or linux-lite, linux-rocm
```

For end users on Windows, the preferred install flow is the portable bootstrap script hosted on the project site:

```powershell
iwr -useb https://tas.nevermindnilas.dev/install.ps1 | iex
```

It installs the portable bundle into the directory where the script was invoked, creates `TheAnimeScripter.cmd` and `tas.cmd`, and can optionally add that directory to the user PATH with `-AddToPath`.

That form prompts for PATH registration during installation.

## Releases

A release is three archives (`TAS-<version>-Windows.zip`, `-macOS-arm64.zip`, `-Linux-x86_64.tar.gz`) on the GitHub release `v<version>`. That is the only place the engine is hosted: TAS-Standalone and the Adobe panel download it from there, by the tag of the version they pin.

The frontends themselves are hosted on the update host (`https://updates.nevermindnilas.dev`) and update from it. The engine decides when they must release: each frontend pins one exact engine version, so every engine release is followed by a release of both frontends pinned to it. The frontends keep their own version numbers and can also release on their own at any time; those releases go to the update host only and never touch GitHub.

To release an engine version:

1. Run `Build-All-Platforms`. It builds the archives and publishes the GitHub release as a **prerelease**, with its tag on the commit that was built.
2. Release both frontends pinned to the new version (from their own repositories). They can download the engine because the release is already public.
3. Run `Finalize release` with the tag. For each frontend it copies the newest build on the update host that pins this engine onto the release, then clears the prerelease flag and marks the release Latest. It also attaches TAS-Standalone's installers under names without a version, so these are fixed download links: `releases/latest/download/TAS-Standalone-Windows.exe`, `TAS-Standalone-macOS.dmg`, `TAS-Standalone-Linux.AppImage` and `TAS-Standalone-Linux.deb`.

The release is a prerelease until step 3 because everything that reads "the latest release" or lists stable releases, which is what installs of older frontends do, expects to find the frontends on it. Nothing runs on a schedule.

`Finalize release` only marks a release Latest when both frontends are attached and every update feed and every file a feed names is on the release. It refuses when a frontend has no build pinning that engine, and when the tag is older than the current Latest release unless "force latest" is ticked (that is how Latest is moved back after a frontend was rolled back to a build pinning an older engine). "Allow missing" attaches what exists and never marks Latest.

Once a release is public its archives must not change: the frontends check what they download against GitHub's record of it. Every job of `Build-All-Platforms` refuses to run for a version that is already public, including a re-run of an old failed run; release a new version instead. A draft left behind by a failed run is discarded by the next run.

On GitHub, `prune-releases.yml` runs when a release is published. It keeps the archives of the release marked Latest, of anything newer, of every prerelease, and of the two finalized releases before Latest, and removes the `.zip`, `.7z` and `.tar.gz` assets of older ones (the frontends' zips included). So an installed frontend pinned to an engine three or more finalized releases back can no longer reinstall it; it updates itself first, which is what it does on start anyway.

## Troubleshooting

- Ensure Python 3.14 is properly installed and added to your system PATH
- On Apple Silicon macOS, YouTube URL inputs need `ffmpeg` and `ffprobe` on PATH (TAS runs `brew install ffmpeg` if Homebrew is present)
- Verify you have sufficient disk space for the build process
