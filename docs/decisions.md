# Engineering Decisions

Durable architecture and tooling choices recorded for ASCII Engine.

## 1. Windows Desktop GUI Stack: Tauri v2 + React + TypeScript

- **Pick:** Tauri v2 (Rust backend + native Windows WebView2) with Vite, React, TypeScript, and Motion (`motion/react`) in `gui/`.
- **Runner-up:** Electron (Chromium + Node.js runtime).
- **Why:** Windows 11 already includes Microsoft Edge WebView2, and this workspace has Rust and Node.js installed. Tauri keeps the desktop binary small (~10 MB instead of ~150 MB), launches quickly, invokes `ascii-engine.exe` safely via Rust commands without shell-string injection, and gives full CSS/Motion craft control for high-polish typography, springs, and live preview controls.

## 2. Native Zero-Dependency PNG Export

- **Pick:** In-tree standards-compliant PNG writer (`src/render/png_writer.cpp`) using RFC 1951 fixed-Huffman LZ77 deflate compression (Filter Type 0 None with RLE and prior-row match fast paths), CRC32, Adler-32, and atomic temp-file replacement.
- **Runner-up:** Stored-only PNG blocks (1.8-7.4 MB per frame) or adding `libpng`/`zlib` to vcpkg / rebuilding FFmpeg with `zlib`.
- **Why:** Respects the project's no-new-dependency baseline, avoids the FFmpeg PNG encoder crash that previously forced `.png` rejection, shrinks classic ASCII PNGs by ~34x (and truecolor 240x80 PNGs by ~3.2x) while encoding faster than stored-only blocks, and works identically on Windows, Linux, and macOS.

## 3. Runtime AVX2 Dispatch via Isolated Translation Unit

- **Pick:** Runtime CPUID + OSXSAVE/XGETBV detection (`src/core/cpu_features.cpp`) dispatching into a single AVX2-compiled translation unit (`src/core/avx2_kernels.cpp`, built with `/arch:AVX2` or `-mavx2` on x86/x64 targets only), while keeping `ASCII_ENABLE_AVX2=OFF` as the CMake default.
- **Runner-up:** Enabling `/arch:AVX2` globally by default.
- **Why:** Delivers AVX2 acceleration automatically on modern x86/x64 CPUs without breaking older CPUs or ARM64 macOS builds, and keeps bit-for-bit deterministic parity with SSE2/scalar paths.

## 4. Perceptual Multi-Scale Scharr + Structure-Tensor Contours

- **Pick:** Perceptual gamma lift (`sqrt(luminance)`), multi-scale Scharr gradients (`dog_sigma_inner` and `dog_sigma_outer`), single-pass NMS with global-percentile Canny hysteresis, doubled-angle structure-tensor orientation/coherence, sub-cell curve/peak/baseline glyphs (`-`, `_`, `|`, `/`, `\`, `(`, `)`, `^`, `+`), and cell-level contour linking with speckle pruning.
- **Runner-up:** Keeping `Sobel(DoG)` gated by `edges.is_edge()` with a 4-bin histogram.
- **Why:** Eliminates third-derivative edge doubling, 1-pixel double-NMS cancellation, bin-boundary `+` artifacts near 22.5 degrees, and dark-region contrast loss, while keeping contours deterministic and strictly bounded to pure ASCII glyphs pre-cached in `GlyphCache`.

## 5. Always-On Test Assertions (`ASCII_TEST_ASSERT`)

- **Pick:** `tests/test_assert.hpp` defining `ASCII_TEST_ASSERT` so Release builds can enable `/DNDEBUG` / `-DNDEBUG` without silently stripping test checks.
- **Runner-up:** Leaving `NDEBUG` disabled in Release builds permanently.
- **Why:** Gives Release binaries standard optimization behavior while guaranteeing test assertions can never be compiled out.

## 6. Single-File Standalone Windows GUI Packaging

- **Pick:** Enable Tauri v2's `custom-protocol` feature for embedded frontend assets and add an optional `embedded-engine` feature (`gui/src-tauri/build.rs`, `gui/src-tauri/src/embedded_engine.rs`, `gui/build_standalone.ps1`) that Brotli-compresses (quality 9, 4 MiB window) `ascii-engine.exe`, its 7 required FFmpeg/SDL2/zstd DLLs, and the 4 MSVC CRT/OpenMP redistributable DLLs directly into an `opt-level = "z"` `ascii-studio.exe` (~11.1 MB), unpacking once into a content-hashed directory under `%LOCALAPPDATA%\ASCII Studio\runtime\` on first launch.
- **Runner-up:** Rebuilding FFmpeg, SDL2, and zstd via `vcpkg` `x64-windows-static` and statically linking `ascii-engine.exe`, or using zlib (`flate2`, ~12.5 MB).
- **Why:** Reuses the verified `x64-windows` vcpkg baseline with zero new crates (`brotli`, `brotli-decompressor`, and `sha2` were already in `Cargo.lock`), saves ~1.45 MB over zlib while removing the duplicate `flate2` codec dependency, avoids a 10-15 minute static FFmpeg rebuild and LGPL static-linking relink requirements, strips 4 MB of unused `avdevice`/`avfilter` DLLs, and produces one self-contained `ascii-studio.exe` with no side-by-side DLLs.

## 7. Cross-Compiler Deterministic FP Contraction

- **Pick:** Apply `-ffp-contract=off` (`PUBLIC`) on `ascii-engine-core` for non-MSVC compilers (`CMakeLists.txt`).
- **Runner-up:** Loosening floating-point parity tolerances across SIMD/scalar regression tests.
- **Why:** GCC 15 on modern `amd64v3` runners enables FMA3 contraction (`-ffp-contract=fast`) by default, creating 0.5-1 ULP drift between scalar reference loops and explicit SSE2/AVX2 multiply+add intrinsics. Disabling contraction preserves bit-exact parity across Windows, Linux, and macOS.

## 8. Flamegraph-Guided Allocation Reuse & Single-Pass GUI Previews

- **Pick:** Reuse `thread_local` scratch buffers in `ContourExtractor` and `EdgeDetector` (automatically releasing buffers above 1M pixels so high-res `240x80` peak RSS stays below baseline), eliminate per-pixel `atan2`/`cos`/`sin` via algebraic doubled-angle identities, precompute static DCT/Gabor glyph bases, add `--text-out` for single-pass PNG+TXT GUI previews, and skip `EdgeDetector::detect()` in `ramp` / `--profile classic` mode.
- **Runner-up:** Dropping algorithm stages or weakening determinism/quality to hit higher FPS.
- **Why:** Profiling showed Windows large-block `VirtualAlloc` page faults, scalar `atan2`/trig inside contours, redundant glyph-table startup trig, and duplicate GUI subprocess spawns dominated wall time and CPU burn. Fixing those structural hotspots delivered 2x-8.4x gains while keeping output deterministic and all 74 CTests green.
