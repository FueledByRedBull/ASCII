# ASCII Engine

ASCII Engine is a deterministic, non-ML C++20 CLI and Windows desktop app that converts local images and video into ANSI/ASCII terminal playback, text frames, still images, encoded video, and replay files.

[![CI](https://github.com/FueledByRedBull/ASCII/actions/workflows/ci.yml/badge.svg)](https://github.com/FueledByRedBull/ASCII/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/FueledByRedBull/ASCII)](LICENSE)

<img src="assets/examples/studio-paper-compare.png" alt="ASCII Studio in Classic Paper mode splitting an original kitten photo on the left against contour-traced ASCII output on the right" width="900">

It runs classical image processing rather than neural networks, combining linear-light resampling, perceptual multi-scale contour tracing, orientation-aware glyph matching, sparse motion tracking, and temporal smoothing. The same input bytes and configuration produce identical cell choices across runs. Windows/MSVC with OpenCV disabled is the primary local baseline, while CI builds and tests Windows, Linux, and macOS.

- Renders live terminal playback or exports `.txt`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.mp4`, `.gif`, and compressed `.areplay` recordings.
- Includes a classic monochrome brightness-ramp mode (`--profile classic`) and light-paper inversion (`--invert`), alongside `16`, `256`, `truecolor`, and quadrant `blockart` color modes.
- Traces object outlines with `-`, `_`, `|`, `/`, `\`, `(`, `)`, `^`, and `+` using a perceptual multi-scale Scharr and structure-tensor contour pass.
- Dispatches AVX2 hot loops at runtime on x86/x64 CPUs with SSE2 and scalar fallback, and picks a default OpenMP thread count automatically when `OMP_NUM_THREADS` is unset.
- Ships with ASCII Studio (`gui/`), a Tauri v2 and React desktop frontend for Windows.

## Output examples

Rendered directly with `ascii-engine.exe` (`--cols 120 --rows 36 --scale fill`):

| Mode | Output |
|---|---|
| Classic (`--profile classic`) | <img src="assets/examples/kitten-classic.png" alt="Monochrome classic ASCII render on a dark background" width="520"> |
| Classic paper (`--profile classic --invert`) | <img src="assets/examples/kitten-classic-invert.png" alt="Inverted classic ASCII render with dark ink on white paper" width="520"> |
| Classic + contours (`--profile classic --invert --contours`) | <img src="assets/examples/kitten-classic-contours.png" alt="Inverted classic ASCII with directional contour lines tracing the kitten silhouette" width="520"> |
| Full color + contours (default) | <img src="assets/examples/kitten-color.png" alt="Truecolor ASCII render with contour outlines on a dark background" width="520"> |
| Block art (`--color blockart`) | <img src="assets/examples/kitten-blockart.png" alt="Quadrant block-art color reconstruction" width="520"> |

## Desktop app (ASCII Studio)

<img src="assets/examples/studio-dark.png" alt="ASCII Studio in dark mode showing a truecolor kitten render, preset cards, grid sliders, Discord character-limit toggle, and export controls" width="900">

ASCII Studio wraps `ascii-engine.exe` in a native Windows window (Tauri v2 with Microsoft Edge WebView2) for drag-and-drop previews, presets (`Classic`, `Classic Paper`, `Full Color`, `Block Art`, `Anime`, `UI / Crisp`), live grid and contour sliders, a Discord `<2,000`-character mode with one-click fenced copy, before/after comparison, plain-text copy, and export to `.png`, `.jpg`, `.bmp`, `.txt`, `.mp4`, `.gif`, and `.areplay`.

## Installation

### Download prebuilt Windows binaries

Prebuilt Windows x64 binaries are published on [GitHub Releases](https://github.com/FueledByRedBull/ASCII/releases):

- Single-file standalone desktop app (`ascii-studio-*-windows-x64.exe`): run directly from any folder with no side-by-side DLLs.
- Portable CLI archive (`ascii-engine-*-windows-x64.zip`): unpack and run `ascii-engine.exe` from PowerShell or Command Prompt.

Each release includes a `SHA256SUMS.txt` file for integrity checks.

### Prerequisites

- Windows (primary baseline): Windows 10 version 1903 or later (verified on Windows 11), Visual Studio 2022 with the C++ desktop workload, CMake, Ninja, and Git. MSVC executables embed a UTF-8 manifest so non-ASCII paths work without changing the system locale.
- Linux and macOS: a C++20 compiler, CMake, Ninja, and development packages for SDL2, FFmpeg (`libavcodec`, `libavformat`, `libavutil`, `libswscale`, `libswresample`), and zstd.
- Desktop GUI (`gui/`): Node.js, Rust (`cargo`), and Microsoft Edge WebView2 Runtime (preinstalled on Windows 11).

### Build the CLI on Windows

```bat
setup_windows_deps.cmd
build_noopencv_check.cmd
```

This installs SDL2, FFmpeg, and zstd into `.tools\vcpkg` and builds `build-noopencv\ascii-engine.exe`.

### Build the CLI on Linux or macOS

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DASCII_USE_OPENCV=OFF -DASCII_ENABLE_AVX2=OFF
cmake --build build --target ascii-engine -j
```

<details>
<summary>Optional CMake builds and Windows release ZIP</summary>

Build with optional OpenCV 4.x support (enables webcam input):

```bash
cmake -S . -B build-opencv -DCMAKE_BUILD_TYPE=Release -DASCII_USE_OPENCV=ON
cmake --build build-opencv --target ascii-engine -j
```

Compile the entire library with AVX2 instead of only the runtime-dispatched x86/x64 hot loops:

```bash
cmake -S . -B build-avx2 -DCMAKE_BUILD_TYPE=Release -DASCII_USE_OPENCV=OFF -DASCII_ENABLE_AVX2=ON
cmake --build build-avx2 --target ascii-engine -j
```

Package a standalone Windows x64 ZIP from a built tree:

```powershell
.\package_windows_release.ps1 -BuildDirectory build-noopencv -Version 1.1.0
```

</details>

<details>
<summary>Build and run ASCII Studio on Windows</summary>

Build a single-file standalone `dist\ascii-studio.exe` with the frontend, `ascii-engine.exe`, and runtime DLLs compressed inside using Brotli (requires a built `build-noopencv\ascii-engine.exe`):

```powershell
.\gui\build_standalone.ps1 -EngineDir build-noopencv
```

Run `.\dist\ascii-studio.exe` from any folder without side-by-side DLLs. On first launch it unpacks its private engine runtime once under `%LOCALAPPDATA%\ASCII Studio\runtime\`.

For development with live frontend reload, run `npm run tauri:dev` inside `gui\`, or build a thinner GUI binary that uses an external `ascii-engine.exe` with `cargo build --release --features custom-protocol` inside `gui\src-tauri\`. Set `ASCII_ENGINE_BIN` to override which `ascii-engine.exe` binary ASCII Studio invokes.

</details>

## Quick start

Render the repository's sample fixture to plain classic ASCII text:

```powershell
.\build-noopencv\ascii-engine.exe images\potsepis.png --profile classic --cols 64 --rows 24 -o out.txt
```

Excerpt from `out.txt`:

```text
####*######%%%%%%%%%%%%+-+=++::-+=====-+%%%%%%%%%%%%%%%%%%%%%%%%
#****##########%%%%%%%#:+***##########*+#%%%#%%%%%%%%%%%%%%%%%%%
#****##%%%%####%%%%%%%#+=***###########*##%%%%%%%%%%%%%%%%%%%%%%
###**###%%%%********##*==+::+:=##=+:**##*===++++++++++++++::::::
###**###%%%%******####=+*******#########*==+++++=+++++=++=+::=*+
##***###%%%%*==*###%####++======***####==*##*==*=*=+=*###**=+=**
*****###%%%%=+++*#####**=:::++++**#####**=====++===++=++++=++++=
#****#*#%%%%=::+*=+:-.....----::+=*=+-......-:++=###*++++*##**+=
```

## Usage

| Task | Command |
|---|---|
| Live terminal playback | `.\build-noopencv\ascii-engine.exe clip.mp4` |
| Classic ASCII still (dark) | `.\build-noopencv\ascii-engine.exe photo.jpg --profile classic --cols 120 --rows 36 -o classic.png` |
| Classic ASCII on white paper with contours | `.\build-noopencv\ascii-engine.exe photo.jpg --profile classic --invert --contours --cols 120 --rows 36 -o paper.png` |
| Discord-sized ASCII (`<2,000` chars) | `.\build-noopencv\ascii-engine.exe photo.jpg --profile classic --contours --discord -o discord.txt` |
| Quadrant block-art render | `.\build-noopencv\ascii-engine.exe photo.jpg --color blockart --cols 120 --rows 36 -o blockart.png` |
| Export MP4 or animated GIF | `.\build-noopencv\ascii-engine.exe clip.mp4 -o out.mp4` |
| Export numbered text frames | `.\build-noopencv\ascii-engine.exe clip.mp4 -o frames.txt` |
| Record, inspect, and play a replay | `.\build-noopencv\ascii-engine.exe clip.mp4 --replay run.areplay` |

Replay inspection and playback:

```powershell
.\build-noopencv\ascii-engine.exe --inspect-replay run.areplay
.\build-noopencv\ascii-engine.exe --play-replay run.areplay
.\build-noopencv\ascii-engine.exe --play-replay run.areplay -o replay.txt
```

Interactive playback controls: `Space` pauses or resumes, `q` or `Esc` quits, `c` cycles color modes, and `+` / `-` adjusts the edge threshold.

### Output matrix

| Source | Target | Behavior |
|---|---|---|
| image | none | render once to terminal |
| image | `.txt` | write one text file |
| image | video (`.mp4`, `.gif`, etc.) | encode a one-frame video or animation |
| image | still (`.png`, `.jpg`, `.jpeg`, `.bmp`) | write one rendered still image |
| video | none | live terminal playback |
| video | `.txt` | write numbered text frames |
| video | video (`.mp4`, `.gif`, etc.) | encode all rendered frames |
| video | still (`.png`, `.jpg`, `.jpeg`, `.bmp`) | write the first rendered frame only |
| any | unsupported extension | fail before processing with a clear error |

Video, still-image, and replay outputs write to temporary files and swap into place on finalization, so an earlier failure preserves any existing destination file. Each destination finalizes independently. Numbered `.txt` frames write incrementally, so a later failure can leave earlier frames on disk. Input, output, and replay paths must be distinct, and directory destinations are rejected.

## Configuration

Precedence is built-in defaults, then the TOML config file, then explicit CLI flags. Malformed, non-finite, out-of-range, and unsupported values are rejected with an error.

Default config paths:

- Windows: `%APPDATA%\ascii-engine\config.toml`
- Linux: `~/.config/ascii-engine/config.toml`
- macOS: `~/Library/Application Support/ascii-engine/config.toml`

Environment variables:

- `OMP_NUM_THREADS`: overrides automatic OpenMP thread sizing (defaults cap at 4 threads in `--fast` and `--profile classic`, and up to 12 in full quality).
- `ASCII_ENGINE_BIN`: points ASCII Studio to a custom `ascii-engine.exe` binary.

| Flag | Default | Description |
|---|---|---|
| `--profile` | none | Content preset: `natural`, `anime`, `ui`, or `classic` |
| `--char-set` | `basic` | Glyph set: `basic`, `traditional`, `blocks`, or `line-art` |
| `--color` | `truecolor` | Color mode: `none`, `16`, `256`, `truecolor`, or `blockart` |
| `--invert` | off | Reverse brightness ramp and render dark ink on white |
| `--cols`, `--rows` | auto | Output grid size (`1-500` cols, `1-200` rows) |
| `--discord` | off | Auto-fit grid to stay under Discord's 2,000-character limit (including triple-backtick fence) |
| `--text-out` | none | Write plain-text ASCII alongside an image or video `-o` output in one pass |
| `--fps` | `30` | Target playback and export frame rate (`1-120`) |
| `--contours`, `--no-contours` | on | Enable or disable ASCII contour outlines (`--contour-thresh`, default `0.055`) |
| `--scale` | `fit` | Aspect handling: `fit`, `fill`, or `stretch` |
| `--font` | system font | Explicit font file for glyph analysis and bitmap export |
| `--debug` | off | Render `grayscale`, `edges`, or `orientation` diagnostic view |
| `--strict-memory` | off | Reject jobs whose estimated render memory exceeds 512 MiB |
| `--fast` | off | Disable heavier analysis passes for faster previews |

See `ascii-engine --help` and [PROJECT.md](PROJECT.md) for motion-tuning flags, presets, and TOML keys.

## Architecture

```mermaid
flowchart LR
    In["Image / Video / GIF"] --> Decode["FFmpeg / stb_image Decode"]
    Decode --> Pipe["Linear-Light Resize, Edges, Contours"]
    Pipe --> Motion["Motion and Temporal Smoothing"]
    Motion --> Map["Glyph Selector and Color Mapper"]
    Map --> Out["Terminal / TXT / PNG / Video / Replay"]
    GUI["ASCII Studio (Tauri v2 + React)"] -. spawns .-> Decode
```

Key design trade-offs are recorded in [docs/decisions.md](docs/decisions.md), and the algorithm contract lives in [PROJECT.md](PROJECT.md).

## Benchmarks

On exit, the engine prints `[PERF]`, `[PERF_STAGES]`, and `[PERF_STAGES_PCT]` to `stderr`.

Measured on 2026-10-02 with 120 changing 1920x1080 frames at `120x40`, truecolor, no audio, offline `.txt` export, Windows 11, Ryzen 7 7800X3D, MSVC Release/OpenMP, OpenCV off, AVX2 off (medians of three runs; maximum sampled working set):

| Mode | Threads | Processing FPS | Wall FPS | Peak working set |
|---|---:|---:|---:|---:|
| Full quality | 12 | 27.40 | 26.60 | 113.51 MiB |
| `--fast --no-contours` | 4 | 56.34 | 53.44 | 93.95 MiB |

Full fixture tables, real-video measurements, 240x80 scaling numbers, and reproduction steps are in [tests/baseline/README.md](tests/baseline/README.md).

## Limitations

- Webcam input requires an optional OpenCV build (`-DASCII_USE_OPENCV=ON`) and is not part of the default Windows baseline.
- Video containers depend on software encoders built into the linked FFmpeg libraries. The default Windows vcpkg FFmpeg build lacks `libvpx` and `libaom`, so `.webm` fails cleanly without leaving a partial file.
- Audio playback is best-effort; automated tests exercise the dummy SDL audio driver rather than physical speakers.
- Terminal rendering draws codepoints with the terminal's own configured font, while `--font` controls analysis and bitmap/video rendering.
- `--strict-memory` is an allocation estimate, not a hard operating-system memory cap.

<details>
<summary>Troubleshooting</summary>

If Windows configure cannot find SDL2 or FFmpeg, run `setup_windows_deps.cmd` and then `build_noopencv_check.cmd`.

If photos or UI captures look too noisy, switch to `--profile classic` for clean ramp shading or `--profile ui` for screenshots, raise `--contour-thresh` or `--blur`, or pass `--no-contours`.

If terminal playback falls behind target FPS, reduce `--cols` and `--rows`, add `--fast`, or increase motion reuse (`--motion-solve-div 4 --motion-reuse 5 --phase-interval 8`).

</details>

## Development

Build and run the full CTest suite (matching [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
cmake -S . -B build -G Ninja -DASCII_USE_OPENCV=OFF -DASCII_ENABLE_AVX2=OFF -DBUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

See [CHANGELOG.md](CHANGELOG.md) for release history and [PROJECT.md](PROJECT.md) for internal contracts and contributor rules.

## License

[MIT License](LICENSE)
