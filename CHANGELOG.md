# Changelog

All notable changes to ASCII Engine are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.1.0] - 2026-12-29

### Added

- Classic monochrome ASCII preset (`--profile classic`) mapping brightness across ` .:-=+*#%@` with contours disabled by default.
- Light-background inversion (`--invert`) rendering dark ink on a white background in both monochrome and color modes.
- Explicit `--contours` flag to layer contour outlines onto presets that leave them off by default.
- Native `.png` still-image export without extra dependencies, using deflate compression and atomic temporary files.
- Discord `<2,000`-character mode (`--discord` CLI flag plus the ASCII Studio toggle and `Copy Discord` action) that fits the grid inside Discord's message limit including code-block fences.
- `--text-out <FILE>` flag to write plain-text ASCII alongside a rendered image or video export in a single pass.
- Windows desktop GUI (ASCII Studio) with drag-and-drop preview, style presets, grid and contour controls, Discord mode, before/after split comparison, plain-text copy, direct export, and a single-file Brotli-compressed standalone build (`gui/build_standalone.ps1`) that bundles the UI and engine runtime into one executable.
- Runtime AVX2 dispatch on x86/x64 CPUs with automatic SSE2 and scalar fallback, plus automatic OpenMP thread sizing when `OMP_NUM_THREADS` is unset.

### Changed

- Upgraded contour extraction to perceptual multi-scale Scharr gradients and structure-tensor orientation, placing `-`, `_`, `|`, `/`, `\`, `(`, `)`, `^`, and `+` along curves, peaks, and baselines while pruning background speckle.
- Tracked active terminal foreground and background colors across unchanged cells to avoid emitting duplicate ANSI color escapes.
- Deferred replay header frame-count updates to file close instead of seeking back on every written frame.
- Probed software WebM encoders (`libvpx-vp9`, `libvpx`, `libaom-av1`, `libsvtav1`) first, skipped hardware-only encoders, and returned a clean error without leaving partial files when no software encoder is available.
- Reduced CPU time, memory footprint, and frame latency across contour extraction, edge detection, cell statistics, glyph selection, bitmap rendering, and single-pass desktop previews.

### Fixed

- Disabled implicit floating-point contraction on non-MSVC builds so GCC and Clang SIMD paths match scalar results deterministically.

## [1.0.0] - 2026-10-21

### Added

- Deterministic C++20 renderer converting local video, animated GIFs, and still images into terminal ANSI/ASCII output and exported files.
- Color modes (`none`, `16`, `256`, `truecolor`, `blockart`), content presets (`natural`, `anime`, `ui`), and character sets (`basic`, `traditional`, `blocks`, `line-art`).
- Output support for live terminal playback, `.txt` frames, still images (`.jpg`, `.jpeg`, `.bmp`), encoded video and animated GIFs, and compressed `.areplay` recordings (`--replay`, `--inspect-replay`, `--play-replay`).
- TOML configuration files with defaults-then-file-then-CLI precedence, interactive playback controls, debug views (`grayscale`, `edges`, `orientation`), `--strict-memory` budget checks, and `[PERF]` stage summaries.
- Sparse motion estimation with FFT phase correlation, temporal hysteresis, error-diffusion and blue-noise dithering, and cross-platform builds for Windows, Linux, and macOS.

### Fixed

- Strict CLI and config validation that rejects malformed, non-finite, out-of-range, and unsupported values instead of falling back silently.
- Linear-light resampling, bitmap alpha blending, full 16-mask quadrant block-art fitting, and aligned FFmpeg frame conversions.
- Atomic destination preservation on pre-finalization export errors, directory and path-collision rejection, and UTF-8 path handling on Windows.
