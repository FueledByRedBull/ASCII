#include "core/cpu_features.hpp"
#include "core/edge_detector.hpp"
#include "core/motion.hpp"
#include "core/pipeline.hpp"
#include "core/temporal.hpp"
#include "core/threading.hpp"
#include "glyph/char_sets.hpp"
#include "glyph/font_loader.hpp"
#include "glyph/glyph_cache.hpp"
#include "mapping/char_selector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef HAS_OPENMP
#include <omp.h>
#endif

using namespace ascii;

namespace {

int g_failures = 0;
size_t g_checks = 0;

void check(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) {
        if (++g_failures <= 15) {
            std::cerr << "FAIL: " << message << '\n';
        }
    }
}

struct Avx2OverrideGuard {
    explicit Avx2OverrideGuard(std::optional<bool> value) {
        set_avx2_override_for_tests(value);
    }
    ~Avx2OverrideGuard() {
        set_avx2_override_for_tests(std::nullopt);
    }
};

struct EnvGuard {
    const char* name;
    bool had_value = false;
    std::string old_value;

    explicit EnvGuard(const char* env_name) : name(env_name) {
        if (const char* current = std::getenv(name)) {
            had_value = true;
            old_value = current;
        }
    }

    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value && value[0] != '\0') {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
#endif
    }

    ~EnvGuard() {
        if (had_value) {
            set(old_value.c_str());
        } else {
            set(nullptr);
        }
    }
};

FloatImage make_float_pattern(int w, int h, uint32_t seed) {
    FloatImage img(w, h);
    uint32_t state = seed;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            state = state * 1664525u + 1013904223u;
            const float noise = static_cast<float>((state >> 24) & 255u) / 255.0f;
            const float wave = 0.5f + 0.5f * std::sin(x * 0.13f + y * 0.07f);
            img.set(x, y, std::clamp(0.6f * wave + 0.4f * noise, 0.0f, 1.0f));
        }
    }
    return img;
}

FrameBuffer make_rgba_pattern(int w, int h, uint32_t seed) {
    FrameBuffer frame(w, h);
    uint32_t state = seed;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            state = state * 1664525u + 1013904223u;
            const uint8_t n = static_cast<uint8_t>((state >> 24) & 255u);
            const uint8_t bar = ((x / 17 + y / 13) % 2 == 0) ? 220 : 35;
            const uint8_t r = static_cast<uint8_t>((bar * 3 + n) / 4);
            const uint8_t g = static_cast<uint8_t>((x * 255) / std::max(1, w - 1));
            const uint8_t b = static_cast<uint8_t>((y * 255) / std::max(1, h - 1));
            frame.set_pixel(x, y, Color(r, g, b, 255));
        }
    }
    return frame;
}

float max_abs_diff(const FloatImage& a, const FloatImage& b) {
    if (a.width() != b.width() || a.height() != b.height()) {
        return std::numeric_limits<float>::infinity();
    }
    float max_diff = 0.0f;
    const size_t n = a.size_in_elements();
    for (size_t i = 0; i < n; ++i) {
        const float va = a.data()[i];
        const float vb = b.data()[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            return std::numeric_limits<float>::infinity();
        }
        max_diff = std::max(max_diff, std::abs(va - vb));
    }
    return max_diff;
}

void test_cpu_detection() {
    set_avx2_override_for_tests(std::nullopt);
    const bool supported = cpu_supports_avx2();
    const bool auto_dispatch = avx2_dispatch_enabled();
    std::cout << "cpu_supports_avx2()=" << (supported ? "true" : "false")
              << " avx2_dispatch_enabled()=" << (auto_dispatch ? "true" : "false") << '\n';

    if (!supported) {
        check(!auto_dispatch, "avx2_dispatch_enabled must be false when CPU lacks AVX2");
    }

    {
        Avx2OverrideGuard guard(false);
        check(!avx2_dispatch_enabled(), "Override false disables AVX2 dispatch");
    }
    {
        Avx2OverrideGuard guard(true);
        check(avx2_dispatch_enabled() == supported,
              "Override true enables AVX2 dispatch iff CPU supports AVX2");
    }
    check(avx2_dispatch_enabled() == auto_dispatch,
          "Clearing override restores automatic dispatch");
}

void test_edge_detector_equivalence() {
    if (!cpu_supports_avx2()) {
        std::cout << "Skipping AVX2 vs SSE2 edge equivalence (CPU lacks AVX2)\n";
        return;
    }

    constexpr float kTol = 1e-5f;
    float global_max_diff = 0.0f;

    const std::array<std::pair<int, int>, 8> sizes{{
        {1, 1}, {7, 5}, {9, 7}, {17, 13}, {31, 19}, {65, 33}, {1919, 1079}, {1920, 1080}
    }};

    for (const auto [w, h] : sizes) {
        const FloatImage input = make_float_pattern(w, h, 0xA1B2C3u + static_cast<uint32_t>(w * 31 + h));
        const std::string dim = std::to_string(w) + "x" + std::to_string(h);

        // Gaussian blur (normal sigma)
        FloatImage blur_off, blur_on;
        {
            Avx2OverrideGuard g(false);
            blur_off = EdgeDetector::gaussian_blur(input, 1.2f);
        }
        {
            Avx2OverrideGuard g(true);
            blur_on = EdgeDetector::gaussian_blur(input, 1.2f);
        }
        const float blur_diff = max_abs_diff(blur_off, blur_on);
        global_max_diff = std::max(global_max_diff, blur_diff);
        check(blur_diff <= kTol, "gaussian_blur mismatch at " + dim + " diff=" + std::to_string(blur_diff));

        // Sobel
        FloatImage gx_off, gy_off, gx_on, gy_on;
        {
            Avx2OverrideGuard g(false);
            EdgeDetector::sobel(input, gx_off, gy_off);
        }
        {
            Avx2OverrideGuard g(true);
            EdgeDetector::sobel(input, gx_on, gy_on);
        }
        const float sobel_x_diff = max_abs_diff(gx_off, gx_on);
        const float sobel_y_diff = max_abs_diff(gy_off, gy_on);
        global_max_diff = std::max(global_max_diff, std::max(sobel_x_diff, sobel_y_diff));
        check(sobel_x_diff <= kTol && sobel_y_diff <= kTol,
              "sobel mismatch at " + dim);

        // Single-scale and multi-scale gradients
        for (bool multi_scale : {false, true}) {
            EdgeDetector::Config cfg;
            cfg.multi_scale = multi_scale;
            EdgeDetector detector(cfg);

            GradientData grad_off, grad_on;
            EdgeData edge_off, edge_on;
            {
                Avx2OverrideGuard g(false);
                edge_off = detector.detect(input, &grad_off);
            }
            {
                Avx2OverrideGuard g(true);
                edge_on = detector.detect(input, &grad_on);
            }
            const float mag_diff = max_abs_diff(edge_off.magnitude, edge_on.magnitude);
            const float ori_diff = max_abs_diff(edge_off.orientation, edge_on.orientation);
            const float gx_diff = max_abs_diff(grad_off.gx, grad_on.gx);
            const float gy_diff = max_abs_diff(grad_off.gy, grad_on.gy);
            global_max_diff = std::max({global_max_diff, mag_diff, ori_diff, gx_diff, gy_diff});
            check(mag_diff <= kTol && ori_diff <= kTol && gx_diff <= kTol && gy_diff <= kTol,
                  "detect gradients mismatch at " + dim + (multi_scale ? " (multi)" : " (single)"));
            check(edge_off.edge_mask == edge_on.edge_mask,
                  "edge_mask mismatch at " + dim + (multi_scale ? " (multi)" : " (single)"));
        }
    }

    // Large sigma to exercise heap_buf kernel broadcast path (ksize > 65).
    {
        const FloatImage input = make_float_pattern(97, 41, 0xDEAD1234u);
        FloatImage blur_off, blur_on;
        {
            Avx2OverrideGuard g(false);
            blur_off = EdgeDetector::gaussian_blur(input, 12.0f);
        }
        {
            Avx2OverrideGuard g(true);
            blur_on = EdgeDetector::gaussian_blur(input, 12.0f);
        }
        const float diff = max_abs_diff(blur_off, blur_on);
        global_max_diff = std::max(global_max_diff, diff);
        check(diff <= kTol, "large-sigma gaussian_blur mismatch diff=" + std::to_string(diff));
    }

    std::cout << "Edge AVX2 vs SSE2 max_abs_diff=" << global_max_diff << '\n';
}

void test_motion_equivalence() {
    if (!cpu_supports_avx2()) {
        std::cout << "Skipping AVX2 vs SSE2 motion equivalence (CPU lacks AVX2)\n";
        return;
    }

    constexpr float kTol = 1e-5f;
    float global_max_diff = 0.0f;

    MotionEstimator::Config cfg;
    cfg.solve_divisor = 1;
    cfg.max_reuse_frames = 0;
    cfg.still_scene_threshold = 0.0f;
    cfg.use_phase_correlation = true;
    cfg.phase_interval = 1;
    cfg.phase_search_radius = 6;

    const std::array<std::pair<int, int>, 4> sizes{{
        {64, 48}, {65, 49}, {127, 89}, {128, 96}
    }};

    for (const auto [w, h] : sizes) {
        const FloatImage prev = make_float_pattern(w, h, 0x123456u);
        const FloatImage curr = make_float_pattern(w, h, 0x123456u + 7u);
        MotionEstimator est_off(cfg);
        MotionEstimator est_on(cfg);

        {
            Avx2OverrideGuard g(false);
            est_off.compute_flow(prev, curr);
        }
        {
            Avx2OverrideGuard g(true);
            est_on.compute_flow(prev, curr);
        }

        float local_max = 0.0f;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const auto& a = est_off.get_motion(x, y);
                const auto& b = est_on.get_motion(x, y);
                local_max = std::max({local_max,
                                      std::abs(a.dx - b.dx),
                                      std::abs(a.dy - b.dy),
                                      std::abs(a.confidence - b.confidence)});
            }
        }
        global_max_diff = std::max(global_max_diff, local_max);
        check(local_max <= kTol,
              "motion/FFT mismatch at " + std::to_string(w) + "x" + std::to_string(h) +
                  " diff=" + std::to_string(local_max));
    }

    std::cout << "Motion/FFT AVX2 vs SSE2 max_abs_diff=" << global_max_diff << '\n';
}

void test_pipeline_glyph_equivalence() {
    if (!cpu_supports_avx2()) {
        std::cout << "Skipping pipeline glyph equivalence (CPU lacks AVX2)\n";
        return;
    }

    Pipeline::Config pcfg;
    pcfg.target_cols = 40;
    pcfg.target_rows = 20;
    pcfg.cell_width = 8;
    pcfg.cell_height = 16;

    FontLoader loader;
    const bool has_font = loader.load_system_fallback(static_cast<float>(pcfg.cell_height)).success();
    GlyphCache cache;
    bool has_cache = false;
    if (has_font) {
        Pipeline p_tmp(pcfg);
        has_cache = cache.initialize(&loader, CharSet::get_set("basic"),
                                     pcfg.cell_width, pcfg.cell_height, p_tmp.edge_config());
    }

    for (const auto [w, h] : {std::pair{320, 240}, std::pair{641, 361}}) {
        const FrameBuffer frame = make_rgba_pattern(w, h, 0xCAFEBABEu + static_cast<uint32_t>(w));
        Pipeline p_off(pcfg);
        Pipeline p_on(pcfg);
        Pipeline::Result r_off, r_on;

        {
            Avx2OverrideGuard g(false);
            r_off = p_off.process(frame);
        }
        {
            Avx2OverrideGuard g(true);
            r_on = p_on.process(frame);
        }

        check(r_off.grid_cols == r_on.grid_cols && r_off.grid_rows == r_on.grid_rows,
              "pipeline grid dimensions match");
        check(r_off.cell_stats.size() == r_on.cell_stats.size(),
              "pipeline cell_stats size matches");
        check(r_off.edges.edge_mask == r_on.edges.edge_mask,
              "pipeline edge mask matches exactly");

        float max_stat_diff = 0.0f;
        for (size_t i = 0; i < r_off.cell_stats.size(); ++i) {
            const auto& a = r_off.cell_stats[i];
            const auto& b = r_on.cell_stats[i];
            max_stat_diff = std::max({max_stat_diff,
                                      std::abs(a.mean_luminance - b.mean_luminance),
                                      std::abs(a.edge_strength - b.edge_strength),
                                      std::abs(a.cell_orientation - b.cell_orientation)});
        }
        check(max_stat_diff <= 1e-5f,
              "pipeline cell_stats agree within 1e-5f (diff=" + std::to_string(max_stat_diff) + ")");

        CharSelector::Config scfg;
        if (has_cache) {
            CharSelector sel_off(scfg), sel_on(scfg);
            sel_off.set_cache(&cache);
            sel_on.set_cache(&cache);
            TemporalSmoother sm_off, sm_on;
            for (size_t i = 0; i < r_off.cell_stats.size(); ++i) {
                const auto c_off = sel_off.select(r_off.cell_stats[i], sm_off, static_cast<int>(i));
                const auto c_on = sel_on.select(r_on.cell_stats[i], sm_on, static_cast<int>(i));
                check(c_off.codepoint == c_on.codepoint,
                      "glyph codepoint mismatch at cell " + std::to_string(i));
            }
        } else {
            scfg.use_simple_orientation = true;
            scfg.use_orientation_matching = false;
            CharSelector sel(scfg);
            for (size_t i = 0; i < r_off.cell_stats.size(); ++i) {
                const auto c_off = sel.select_edge_simple(r_off.cell_stats[i].cell_orientation);
                const auto c_on = sel.select_edge_simple(r_on.cell_stats[i].cell_orientation);
                check(c_off.codepoint == c_on.codepoint,
                      "simple orientation glyph mismatch at cell " + std::to_string(i));
            }
        }
    }
}

void test_openmp_thread_policy() {
    check(recommended_openmp_threads(false, 0) == 1, "full hw=0 -> 1");
    check(recommended_openmp_threads(true, 0) == 1, "fast hw=0 -> 1");

    check(recommended_openmp_threads(false, 1) == 1, "full hw=1 -> 1");
    check(recommended_openmp_threads(false, 2) == 2, "full hw=2 -> 2");
    check(recommended_openmp_threads(false, 4) == 4, "full hw=4 -> 4");
    check(recommended_openmp_threads(false, 8) == 6, "full hw=8 -> 6");
    check(recommended_openmp_threads(false, 16) == 12, "full hw=16 -> 12");
    check(recommended_openmp_threads(false, 32) == 12, "full hw=32 -> 12");

    check(recommended_openmp_threads(true, 1) == 1, "fast hw=1 -> 1");
    check(recommended_openmp_threads(true, 2) == 2, "fast hw=2 -> 2");
    check(recommended_openmp_threads(true, 4) == 4, "fast hw=4 -> 4");
    check(recommended_openmp_threads(true, 8) == 4, "fast hw=8 -> 4");
    check(recommended_openmp_threads(true, 16) == 4, "fast hw=16 -> 4");
    check(recommended_openmp_threads(true, 32) == 4, "fast hw=32 -> 4");

    EnvGuard env("OMP_NUM_THREADS");
#ifdef HAS_OPENMP
    const int original_max_threads = omp_get_max_threads();
#endif

    // Explicit OMP_NUM_THREADS must prevent override.
    env.set("3");
#ifdef HAS_OPENMP
    omp_set_num_threads(5);
#endif
    const int respected = configure_default_openmp_threads(false, 4000);
    check(respected == 0, "configure_default_openmp_threads returns 0 when OMP_NUM_THREADS is set");
#ifdef HAS_OPENMP
    check(omp_get_max_threads() == 5,
          "configure_default_openmp_threads does not mutate OpenMP thread count when OMP_NUM_THREADS is set");
#endif

    // When unset, chooses a valid capped count.
    env.set(nullptr);
    const int fast_chosen = configure_default_openmp_threads(true, 4000);
    check(fast_chosen >= 1 && fast_chosen <= 4, "fast mode thread count capped to [1, 4]");
    const int small_grid_chosen = configure_default_openmp_threads(false, 1200);
    check(small_grid_chosen >= 1 && small_grid_chosen <= 4,
          "small grid (<= 1200 cells) thread count capped to [1, 4]");
    const int full_chosen = configure_default_openmp_threads(false, 4000);
    check(full_chosen >= 1 && full_chosen <= 12, "full mode thread count capped to [1, 12]");

#ifdef HAS_OPENMP
    check(omp_get_max_threads() == full_chosen,
          "configure_default_openmp_threads applies chosen thread count to OpenMP");
    omp_set_num_threads(original_max_threads);
#endif
}

}  // namespace

int main() {
    try {
        test_cpu_detection();
        test_edge_detector_equivalence();
        test_motion_equivalence();
        test_pipeline_glyph_equivalence();
        test_openmp_thread_policy();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << '\n';
        return 1;
    }

    std::cout << "CHECKS=" << g_checks << " FAILURES=" << g_failures << '\n';
    return g_failures ? 1 : 0;
}
