# Engineering Decisions

Durable architecture and tooling choices recorded for ASCII Engine.

## 1. Windows Desktop GUI Stack: Tauri v2 + React + TypeScript

- **Pick:** Tauri v2 (Rust backend + native Windows WebView2) with Vite, React, TypeScript, and Motion (`motion/react`) in `gui/`.
- **Runner-up:** Electron (Chromium + Node.js runtime).
- **Why:** Windows 11 already includes Microsoft Edge WebView2, and this workspace has Rust and Node.js installed. Tauri keeps the desktop binary small (~10 MB instead of ~150 MB), launches quickly, invokes `ascii-engine.exe` safely via Rust commands without shell-string injection, and gives full CSS/Motion craft control for high-polish typography, springs, and live preview controls.

## 2. Native Zero-Dependency PNG Export

- **Pick:** In-tree standards-compliant PNG writer (`src/render/png_writer.cpp`) using RFC 1951 stored deflate blocks, CRC32, Adler-32, and atomic temp-file replacement.
- **Runner-up:** Adding `libpng`/`zlib` to vcpkg or rebuilding FFmpeg with `zlib`.
- **Why:** Respects the project's no-new-dependency baseline, avoids the FFmpeg PNG encoder crash that previously forced `.png` rejection, works identically on Windows, Linux, and macOS, and stays small and deterministic.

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
