#include <iostream>
#include "test_assert.hpp"
#include <fstream>
#include <algorithm>
#include <filesystem>
#include <limits>
#include "../src/core/output_utils.hpp"
#include "../src/core/temporal.hpp"
#include "../src/core/edge_detector.hpp"
#include "../src/core/types.hpp"
#include "../src/glyph/font_loader.hpp"
#include "../src/glyph/glyph_cache.hpp"
#include "../src/glyph/char_sets.hpp"
#include "../src/mapping/char_selector.hpp"
#include "../src/cli/args.hpp"
#include "../src/core/config.hpp"
#include "../src/render/dither.hpp"
#include "../src/core/frame_source.hpp"
#include "../src/core/motion.hpp"
#include "../src/core/pipeline.hpp"
#include "../src/core/pipeline_runtime_cache.hpp"
#include "../src/mapping/bilateral_grid.hpp"
#include "../src/render/bitmap_renderer.hpp"

using namespace ascii;

Args parse(std::initializer_list<const char*> values) {
    std::vector<std::string> storage;
    std::vector<char*> argv;
    storage.reserve(values.size());
    argv.reserve(values.size());
    for (const char* value : values) storage.emplace_back(value);
    for (auto& value : storage) argv.push_back(value.data());
    return parse_args(static_cast<int>(argv.size()), argv.data());
}

void test_cli_validation_and_precedence() {
    std::cout << "Testing CLI validation and config precedence...\n";
    ASCII_TEST_ASSERT(parse({"ascii-engine", "../media/clip..mp4", "-o", "../output/frame.txt"}).valid);

    ASCII_TEST_ASSERT(!parse({"ascii-engine", "--fps"}).valid);
    ASCII_TEST_ASSERT(!parse({"ascii-engine", "--fps", "abc"}).valid);
    ASCII_TEST_ASSERT(!parse({"ascii-engine", "--color", "invalid"}).valid);
    ASCII_TEST_ASSERT(!parse({"ascii-engine", "--unknown"}).valid);

    Config configured = Config::defaults();
    configured.selector.char_set = "line-art";
    configured.grid.scale_mode = "fill";
    configured.edge.use_hysteresis = false;
    configured.selector.use_orientation_matching = false;
    configured.no_audio = true;
    configured.debug.profile_live = true;
    configured.debug.strict_memory = true;

    Args absent = parse({"ascii-engine", "input.jpg"});
    ASCII_TEST_ASSERT(absent.valid);
    Config preserved = apply_cli_overrides(configured, absent);
    ASCII_TEST_ASSERT(preserved.selector.char_set == "line-art");
    ASCII_TEST_ASSERT(preserved.grid.scale_mode == "fill");
    ASCII_TEST_ASSERT(!preserved.edge.use_hysteresis);
    ASCII_TEST_ASSERT(!preserved.selector.use_orientation_matching);
    ASCII_TEST_ASSERT(preserved.no_audio);
    ASCII_TEST_ASSERT(preserved.debug.profile_live);
    ASCII_TEST_ASSERT(preserved.debug.strict_memory);

    Args explicit_args = parse({"ascii-engine", "input.jpg", "--char-set", "blocks", "--scale", "stretch", "--no-hysteresis", "--no-orientation", "--fps", "24"});
    ASCII_TEST_ASSERT(explicit_args.valid);
    Config overridden = apply_cli_overrides(Config::defaults(), explicit_args);
    ASCII_TEST_ASSERT(overridden.selector.char_set == "blocks");
    ASCII_TEST_ASSERT(overridden.grid.scale_mode == "stretch");
    ASCII_TEST_ASSERT(!overridden.edge.use_hysteresis);
    ASCII_TEST_ASSERT(!overridden.selector.use_orientation_matching);
    ASCII_TEST_ASSERT(overridden.fps == 24);

    const auto config_path = std::filesystem::temp_directory_path() / "ascii_engine_precedence.toml";
    {
        std::ofstream file(config_path);
        file << "profile = \"anime\"\n"
                "no_audio = true\n"
                "[grid]\nscale_mode = \"fill\"\n"
                "[edge]\nuse_hysteresis = false\n"
                "[selector]\nchar_set = \"line-art\"\n"
                "weight_brightness = 0.45\nuse_orientation_matching = false\n"
                "[debug]\nprofile_live = true\nstrict_memory = true\n";
    }
    const auto loaded = Config::load(config_path.string());
    ASCII_TEST_ASSERT(loaded);
    Config from_file = *loaded;
    from_file = apply_cli_overrides(from_file, absent);
    ASCII_TEST_ASSERT(from_file.selector.char_set == "line-art");
    ASCII_TEST_ASSERT(from_file.grid.scale_mode == "fill");
    ASCII_TEST_ASSERT(!from_file.edge.use_hysteresis);
    ASCII_TEST_ASSERT(!from_file.selector.use_orientation_matching);
    ASCII_TEST_ASSERT(std::abs(from_file.selector.weight_brightness - 0.45f) < 1e-6f);
    ASCII_TEST_ASSERT(from_file.no_audio);
    ASCII_TEST_ASSERT(from_file.debug.profile_live);
    ASCII_TEST_ASSERT(from_file.debug.strict_memory);
    std::filesystem::remove(config_path);

    std::cout << "[OK] CLI validation and config precedence test passed\n";
}

void test_config_numeric_validation() {
    Config config;
    std::string error;
    ASCII_TEST_ASSERT(config.validate(error));
    float* values[] = {
        &config.grid.char_aspect, &config.grid.quad_tree_variance_threshold,
        &config.edge.low_threshold, &config.edge.high_threshold, &config.edge.blur_sigma,
        &config.edge.scale_sigma_0, &config.edge.scale_sigma_1,
        &config.edge.scale_variance_floor, &config.edge.scale_variance_ceil,
        &config.edge.diffusion_kappa, &config.edge.diffusion_lambda,
        &config.edge.dark_scene_floor, &config.edge.global_percentile,
        &config.edge.contour_min_occupancy, &config.edge.contour_dominance_ratio,
        &config.edge.contour_intersection_ratio, &config.edge.contour_dog_sigma_inner,
        &config.edge.contour_dog_sigma_outer, &config.temporal.alpha,
        &config.temporal.transition_penalty, &config.temporal.edge_enter_threshold,
        &config.temporal.edge_exit_threshold, &config.temporal.motion_reuse_scene_threshold,
        &config.temporal.motion_reuse_confidence_decay, &config.temporal.motion_still_scene_threshold,
        &config.temporal.wavelet_strength, &config.temporal.phase_blend,
        &config.temporal.motion_phase_scene_trigger, &config.selector.weight_brightness,
        &config.selector.weight_orientation, &config.selector.weight_contrast,
        &config.selector.weight_frequency, &config.selector.weight_texture,
        &config.color.dither_error_clamp, &config.color.halftone_strength,
        &config.color.bilateral_spatial_sigma, &config.color.bilateral_range_sigma
    };
    for (float* value : values) {
        const float original = *value;
        for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
            *value = invalid;
            ASCII_TEST_ASSERT(!config.validate(error));
            ASCII_TEST_ASSERT(!error.empty());
        }
        *value = original;
    }
    ASCII_TEST_ASSERT(config.validate(error));

    config.edge.contour_dog_sigma_inner = 1.0e-30f;
    config.edge.contour_dog_sigma_outer = 2.0e-30f;
    ASCII_TEST_ASSERT(!config.validate(error));
    config = Config::defaults();
    for (float* sigma : {&config.edge.scale_sigma_0, &config.edge.scale_sigma_1,
                         &config.edge.contour_dog_sigma_inner, &config.edge.contour_dog_sigma_outer}) {
        const float original = *sigma;
        *sigma = 1.0e30f;
        ASCII_TEST_ASSERT(!config.validate(error));
        *sigma = original;
    }
    for (float aspect : {0.0f, -1.0f, 1.0e-30f, 1.0e30f}) {
        config.grid.char_aspect = aspect;
        ASCII_TEST_ASSERT(!config.validate(error));
    }
    config.grid.char_aspect = 1.0f / 32.0f;
    ASCII_TEST_ASSERT(config.validate(error));
    config.grid.char_aspect = 64.0f;
    ASCII_TEST_ASSERT(config.validate(error));
    config = Config::defaults();
    config.temporal.edge_exit_threshold = 0.8f;
    config.temporal.edge_enter_threshold = 0.2f;
    ASCII_TEST_ASSERT(!config.validate(error));
    config.temporal.edge_enter_threshold = 1.1f;
    ASCII_TEST_ASSERT(!config.validate(error));
    config = Config::defaults();
    config.temporal.motion_cap_pixels = std::numeric_limits<int>::max();
    ASCII_TEST_ASSERT(!config.validate(error));
    config = Config::defaults();
    config.selector.weight_brightness = std::numeric_limits<float>::max();
    config.selector.weight_orientation = std::numeric_limits<float>::max();
    ASCII_TEST_ASSERT(!config.validate(error));
}

void test_config_toml_validation() {
    const auto path = std::filesystem::temp_directory_path() / "ascii_engine_config_validation.toml";
    const auto load_text = [&](const char* text) {
        std::ofstream file(path);
        file << text;
        file.close();
        ASCII_TEST_ASSERT(file);
        return Config::load(path.string());
    };
    for (const char* invalid : {
             "fps = \"30\"\n", "fps = true\n", "fps = 30.0\n", "fps = 1e100\n",
             "fps = 4294967296\n", "config_version = \"1\"\n", "config_version = 2\n",
             "profile = false\n", "no_audio = 1\n", "font_path = false\n",
             "grid = 3\n", "[grid]\ncols = false\n", "[grid]\ncols = 4294967296\n",
             "[grid]\nchar_aspect = true\n", "[grid]\nchar_aspect = 1e100\n",
             "[edge]\nblur_sigma = nan\n", "[edge]\nscale_sigma_1 = inf\n",
             "[edge]\nuse_hysteresis = 0\n", "[temporal]\nalpha = \"0.3\"\n",
             "[selector]\nmode = \"unknown\"\n", "[color]\nmode = \"unknown\"\n",
             "[color]\nmode = false\n", "[color]\nbilateral_spatial_bins = 32.0\n",
             "[debug]\nstrict_memory = 1\n", "[input]\nsource = 4\n",
             "[output]\nreplay_path = true\n", "[input]\nmode = \"webcam\"\n",
             "[input]\nmode = \"\"\n", "[output]\nmode = \"video\"\n",
             "[output]\nmode = \"\"\n", "[color]\nquantization = \"rgb\"\n",
             "[color]\nquantization = \"\"\n"}) {
        ASCII_TEST_ASSERT(!load_text(invalid));
    }
    const auto loaded = load_text("config_version = 1\nfps = 24\nno_audio = true\n"
                                  "[grid]\ncols = 120\nrows = 40\nchar_aspect = 2\n"
                                  "[edge]\nblur_sigma = 1.5\n"
                                  "[selector]\nchar_set = \"traditional\"\n"
                                  "[input]\nmode = \"file\"\n"
                                  "[output]\nmode = \"terminal\"\n"
                                  "[color]\nmode = \"none\"\nquantization = \"oklab\"\n");
    ASCII_TEST_ASSERT(loaded);
    ASCII_TEST_ASSERT(loaded->fps == 24 && loaded->no_audio);
    ASCII_TEST_ASSERT(loaded->grid.cols == 120 && loaded->grid.char_aspect == 2.0f);
    ASCII_TEST_ASSERT(loaded->edge.blur_sigma == 1.5f);
    ASCII_TEST_ASSERT(loaded->selector.char_set == "traditional");
    ASCII_TEST_ASSERT(loaded->color.mode == ColorMode::None);
    std::filesystem::remove(path);
}

void test_orientation_preset_precedence_and_hash() {
    for (const Args args : {
             parse({"ascii-engine", "--fast", "--no-orientation"}),
             parse({"ascii-engine", "--no-orientation", "--fast"})}) {
        ASCII_TEST_ASSERT(args.valid);
        const auto config = apply_cli_overrides(Config::defaults(), args);
        ASCII_TEST_ASSERT(!config.selector.use_orientation_matching);
        ASCII_TEST_ASSERT(!config.selector.use_simple_orientation);
    }
    Config config;
    config.selector.use_orientation_matching = false;
    config.selector.mode = "simple";
    const auto fast = apply_cli_overrides(config, parse({"ascii-engine", "--fast"}));
    ASCII_TEST_ASSERT(!fast.selector.use_orientation_matching && !fast.selector.use_simple_orientation);
    const auto simple = apply_cli_overrides(config, parse({"ascii-engine", "--fast", "--simple-orientation"}));
    ASCII_TEST_ASSERT(simple.selector.use_simple_orientation);
    const auto original_hash = config.compute_hash();
    config.selector.use_simple_orientation = true;
    ASCII_TEST_ASSERT(config.compute_hash() != original_hash);
    config = Config::defaults();
    const auto standard_hash = config.compute_hash();
    config.debug.enabled = true;
    ASCII_TEST_ASSERT(config.compute_hash() != standard_hash);
    const auto debug_hash = config.compute_hash();
    config.debug.mode = "grayscale";
    ASCII_TEST_ASSERT(config.compute_hash() != debug_hash);
}

void test_classic_profile_and_invert() {
    std::cout << "Testing classic profile and invert flag...\n";

    // CLI parsing
    const Args classic_args = parse({"ascii-engine", "input.png", "--profile", "classic"});
    ASCII_TEST_ASSERT(classic_args.valid && classic_args.profile == "classic" && !classic_args.invert_set);

    const Args invert_args = parse({"ascii-engine", "input.png", "--invert"});
    ASCII_TEST_ASSERT(invert_args.valid && invert_args.invert_set && invert_args.invert);

    // Profile defaults
    Config classic = Config::defaults();
    classic.profile = "classic";
    apply_content_profile(classic);
    std::string error;
    ASCII_TEST_ASSERT(classic.validate(error));
    ASCII_TEST_ASSERT(classic.selector.char_set == "traditional");
    ASCII_TEST_ASSERT(classic.selector.mode == "ramp");
    ASCII_TEST_ASSERT(!classic.selector.use_orientation_matching);
    ASCII_TEST_ASSERT(!classic.selector.use_simple_orientation);
    ASCII_TEST_ASSERT(!classic.selector.enable_frequency_matching);
    ASCII_TEST_ASSERT(!classic.selector.enable_gabor_texture);
    ASCII_TEST_ASSERT(!classic.edge.contours_enabled);
    ASCII_TEST_ASSERT(!classic.edge.multi_scale);
    ASCII_TEST_ASSERT(!classic.edge.adaptive_scale_selection);
    ASCII_TEST_ASSERT(!classic.edge.use_anisotropic_diffusion);
    ASCII_TEST_ASSERT(classic.color.mode == ColorMode::None);
    ASCII_TEST_ASSERT(!classic.temporal.use_wavelet_flicker);
    ASCII_TEST_ASSERT(!classic.temporal.use_phase_correlation);
    ASCII_TEST_ASSERT(classic.temporal.motion_cap_pixels == 0);
    ASCII_TEST_ASSERT(!classic.grid.quad_tree_adaptive);
    ASCII_TEST_ASSERT(!classic.color.use_bilateral_grid);
    ASCII_TEST_ASSERT(classic.color.block_spectral_palette == 0);

    // Precedence: explicit CLI flags override profile; --fast preserves ramp mode
    const Args charset_override = parse({"ascii-engine", "input.png", "--profile", "classic", "--char-set", "basic"});
    ASCII_TEST_ASSERT(charset_override.valid);
    Config with_basic = apply_cli_overrides(classic, charset_override);
    ASCII_TEST_ASSERT(with_basic.selector.char_set == "basic");
    ASCII_TEST_ASSERT(with_basic.selector.mode == "ramp");

    const Args color_override = parse({"ascii-engine", "input.png", "--profile", "classic", "--color", "truecolor"});
    ASCII_TEST_ASSERT(color_override.valid);
    Config with_color = apply_cli_overrides(classic, color_override);
    ASCII_TEST_ASSERT(with_color.color.mode == ColorMode::Truecolor);
    ASCII_TEST_ASSERT(with_color.selector.mode == "ramp");

    const Args invert_override = parse({"ascii-engine", "input.png", "--profile", "classic", "--invert"});
    ASCII_TEST_ASSERT(invert_override.valid);
    Config with_invert = apply_cli_overrides(classic, invert_override);
    ASCII_TEST_ASSERT(with_invert.selector.invert);
    ASCII_TEST_ASSERT(with_invert.selector.mode == "ramp");
    ASCII_TEST_ASSERT(with_invert.color.mode == ColorMode::None);

    const Args fast_override = parse({"ascii-engine", "input.png", "--profile", "classic", "--fast"});
    ASCII_TEST_ASSERT(fast_override.valid);
    Config with_fast = apply_cli_overrides(classic, fast_override);
    ASCII_TEST_ASSERT(with_fast.selector.mode == "ramp");
    ASCII_TEST_ASSERT(!with_fast.selector.use_simple_orientation);

    // Hash sensitivity
    const auto default_hash = Config::defaults().compute_hash();
    const auto classic_hash = classic.compute_hash();
    ASCII_TEST_ASSERT(classic_hash != default_hash);
    ASCII_TEST_ASSERT(with_invert.compute_hash() != classic_hash);

    // TOML loading & strict validation
    const auto path = std::filesystem::temp_directory_path() / "ascii_engine_classic_config.toml";
    const auto load_text = [&](const char* text) {
        std::ofstream file(path);
        file << text;
        file.close();
        ASCII_TEST_ASSERT(file);
        return Config::load(path.string());
    };
    const auto loaded = load_text("profile = \"classic\"\n[selector]\nmode = \"ramp\"\ninvert = true\n");
    ASCII_TEST_ASSERT(loaded);
    ASCII_TEST_ASSERT(loaded->profile == "classic");
    ASCII_TEST_ASSERT(loaded->selector.mode == "ramp");
    ASCII_TEST_ASSERT(loaded->selector.invert);
    ASCII_TEST_ASSERT(loaded->selector.char_set == "traditional");
    ASCII_TEST_ASSERT(loaded->color.mode == ColorMode::None);
    ASCII_TEST_ASSERT(!loaded->edge.contours_enabled);

    ASCII_TEST_ASSERT(!load_text("[selector]\ninvert = 1\n"));
    ASCII_TEST_ASSERT(!load_text("[selector]\nmode = \"bogus\"\n"));
    ASCII_TEST_ASSERT(!load_text("profile = \"bogus\"\n"));
    std::filesystem::remove(path);

    std::cout << "[OK] Classic profile and invert test passed\n";
}

void test_temporal_initialization() {
    std::cout << "Testing temporal smoothing initialization...\n";
    
    TemporalSmoother smoother;
    smoother.initialize(2, 2);
    
    // Test that both smoothing methods set initialized flag properly
    float lum1 = smoother.smooth_luminance(0, 0.5f);
    ASCII_TEST_ASSERT(smoother.frame_state()[0].initialized);
    ASCII_TEST_ASSERT(lum1 == 0.5f);
    float edge_after_lum = smoother.smooth_edge_strength(0, 0.3f);
    float coherence_after_lum = smoother.smooth_coherence(0, 0.7f);
    ASCII_TEST_ASSERT(edge_after_lum == 0.3f);
    ASCII_TEST_ASSERT(coherence_after_lum == 0.7f);
    
    // Reset for edge test
    smoother.reset();
    float edge1 = smoother.smooth_edge_strength(0, 0.3f);
    ASCII_TEST_ASSERT(smoother.frame_state()[0].initialized);
    ASCII_TEST_ASSERT(edge1 == 0.3f);
    
    std::cout << "[OK] Temporal initialization test passed\n";
}

void test_current_frame_hysteresis_and_orientation_controls() {
    std::cout << "Testing current-frame hysteresis and orientation controls...\n";

    TemporalSmoother::Config temporal_config;
    temporal_config.hysteresis_margin = 0.1f;
    TemporalSmoother smoother(temporal_config);
    smoother.initialize(1, 1);
    smoother.update_glyph_with_loss(0, 'A', 0.9f, 0.1f);
    smoother.begin_frame();
    ASCII_TEST_ASSERT(smoother.should_change_glyph_with_loss(0, 'B', 0.2f, 0.8f, 0.05f));
    ASCII_TEST_ASSERT(!smoother.should_change_glyph_with_loss(0, 'B', 0.7f, 0.5f, 0.05f));

    CharSelector::Config selector_config;
    selector_config.loss_weights.brightness = 0.0f;
    selector_config.loss_weights.orientation = 1.0f;
    selector_config.loss_weights.contrast = 0.0f;
    selector_config.loss_weights.frequency = 0.0f;
    selector_config.loss_weights.texture = 0.0f;
    selector_config.enable_frequency_matching = false;
    selector_config.enable_texture_matching = false;
    CellStats cell_stats;
    cell_stats.orientation_histogram[0] = 1.0f;
    GlyphStats glyph_stats;
    glyph_stats.orientation_hist.assign(8, 0.0f);
    glyph_stats.orientation_hist[2] = 1.0f;
    CharSelector enabled(selector_config);
    ASCII_TEST_ASSERT(enabled.compute_loss(cell_stats, glyph_stats) > 0.9f);
    selector_config.use_orientation_matching = false;
    CharSelector disabled(selector_config);
    ASCII_TEST_ASSERT(disabled.compute_loss(cell_stats, glyph_stats) == 0.0f);

    FontLoader loader;
    ASCII_TEST_ASSERT(loader.load_system_fallback(16.0f).success());
    GlyphCache cache;
    const std::vector<uint32_t> requested_glyphs = {' ', '-', '|', '/', '\\'};
    ASCII_TEST_ASSERT(cache.initialize(&loader, requested_glyphs, 8, 16));
    const auto* space = cache.get_bitmap(' ');
    ASCII_TEST_ASSERT(space && space->width == 8 && space->height == 16);
    ASCII_TEST_ASSERT(std::all_of(space->pixels.begin(), space->pixels.end(), [](uint8_t v) { return v == 0; }));
    ASCII_TEST_ASSERT(cache.get_bitmap(0x2580));
    ASCII_TEST_ASSERT(cache.get_bitmap(0x2599));
    const auto selectable_glyphs = cache.get_by_brightness();
    ASCII_TEST_ASSERT(selectable_glyphs.size() == requested_glyphs.size());
    ASCII_TEST_ASSERT(std::all_of(selectable_glyphs.begin(), selectable_glyphs.end(), [&](uint32_t cp) {
        return std::find(requested_glyphs.begin(), requested_glyphs.end(), cp) != requested_glyphs.end();
    }));
    const auto edge_glyphs = cache.get_edge_glyphs();
    ASCII_TEST_ASSERT(std::all_of(edge_glyphs.begin(), edge_glyphs.end(), [&](uint32_t cp) {
        return std::find(requested_glyphs.begin(), requested_glyphs.end(), cp) != requested_glyphs.end();
    }));

    selector_config.use_simple_orientation = true;
    selector_config.use_orientation_matching = false;
    CharSelector simple(selector_config);
    simple.set_cache(&cache);
    ASCII_TEST_ASSERT(simple.select_edge_simple(0.0f).codepoint == static_cast<uint32_t>('|'));
    constexpr float kPi = 3.14159265358979323846f;
    ASCII_TEST_ASSERT(simple.select_edge_simple(0.5f * kPi).codepoint == static_cast<uint32_t>('-'));
    ASCII_TEST_ASSERT(simple.select_edge_simple(kPi).codepoint == static_cast<uint32_t>('|'));

    std::cout << "[OK] Current-frame hysteresis and orientation controls test passed\n";
}

void test_dither_error_propagation() {
    DitherBuffer buffer(3, 2);
    buffer.distribute_error_serpentine(1, 0, true, 0.16f, 0.0f, 0.0f);
    ASCII_TEST_ASSERT(std::abs(buffer.get_error_r(2, 0) - 0.07f) < 1e-6f);
    ASCII_TEST_ASSERT(std::abs(buffer.get_error_r(0, 1) - 0.03f) < 1e-6f);
    ASCII_TEST_ASSERT(std::abs(buffer.get_error_r(1, 1) - 0.05f) < 1e-6f);
    ASCII_TEST_ASSERT(std::abs(buffer.get_error_r(2, 1) - 0.01f) < 1e-6f);
}

class CountingSource final : public FrameSource {
public:
    bool open(const std::string&) override { return true; }
    FrameReadStatus read_next(FrameBuffer& out) override {
        ++read_count;
        out = FrameBuffer(1, 1);
        return FrameReadStatus::Frame;
    }
    double fps() const override { return 30.0; }
    Size frame_size() const override { return {1, 1}; }
    bool is_open() const override { return true; }
    void reset() override {}
    int read_count = 0;
};

void test_pause_does_not_advance_source() {
    CountingSource source;
    FrameBuffer frame;
    ASCII_TEST_ASSERT(read_frame_if_ready(source, true, frame) == FrameReadStatus::Paused);
    ASCII_TEST_ASSERT(source.read_count == 0);
    ASCII_TEST_ASSERT(read_frame_if_ready(source, false, frame) == FrameReadStatus::Frame);
    ASCII_TEST_ASSERT(source.read_count == 1);
}

void test_motion_confidence_decay_affects_reuse() {
    FloatImage previous(48, 48, 0.0f);
    FloatImage current(48, 48, 0.0f);
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 48; ++x) {
            previous.set(x, y, ((x / 3 + y / 3) % 2) ? 1.0f : 0.0f);
        }
    }
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 48; ++x) {
            current.set(x, y, previous.get_clamped(x - 2, y));
        }
    }

    MotionEstimator::Config config;
    config.solve_divisor = 1;
    config.motion_cap = 4.0f;
    config.use_phase_correlation = false;
    config.still_scene_threshold = 0.0f;
    config.reuse_scene_threshold = 1.0f;
    config.max_reuse_frames = 2;
    config.reuse_confidence_decay = 0.5f;
    MotionEstimator estimator(config);
    estimator.compute_flow(previous, current);

    float before = 0.0f;
    int best_x = 0;
    int best_y = 0;
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 48; ++x) {
            if (estimator.get_motion(x, y).confidence > before) {
                before = estimator.get_motion(x, y).confidence;
                best_x = x;
                best_y = y;
            }
        }
    }
    ASCII_TEST_ASSERT(before > 0.01f);
    estimator.compute_flow(previous, current);
    const float after = estimator.get_motion(best_x, best_y).confidence;
    ASCII_TEST_ASSERT(std::abs(after - before * 0.5f) < 1e-5f);
}

int edge_count(const EdgeData& edges) {
    return static_cast<int>(std::count(edges.edge_mask.begin(), edges.edge_mask.end(), true));
}

void test_edge_controls_are_effective() {
    FloatImage image(64, 64, 0.0f);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const float contrast = x < 32 ? 1.0f : 0.18f;
            image.set(x, y, ((x / 4 + y / 4) % 2) ? contrast : 0.0f);
        }
    }

    EdgeDetector::Config config;
    config.multi_scale = true;
    config.adaptive_mode = "local";
    config.high_threshold = 0.02f;
    config.low_threshold = 0.01f;
    config.blur_sigma = 0.1f;
    EdgeDetector detector(config);
    const EdgeData sharp = detector.detect(image);
    config.blur_sigma = 3.0f;
    detector.set_config(config);
    const EdgeData blurred = detector.detect(image);
    double sharp_sum = 0.0;
    double blurred_sum = 0.0;
    for (size_t i = 0; i < sharp.magnitude.size_in_elements(); ++i) {
        sharp_sum += sharp.magnitude.data()[i];
        blurred_sum += blurred.magnitude.data()[i];
    }
    ASCII_TEST_ASSERT(std::abs(sharp_sum - blurred_sum) > 1.0);

    config.blur_sigma = 0.1f;
    config.scale_variance_floor = 0.0f;
    config.scale_variance_ceil = 0.001f;
    detector.set_config(config);
    const EdgeData fine_scale = detector.detect(image);
    config.scale_variance_floor = 1.0f;
    config.scale_variance_ceil = 2.0f;
    detector.set_config(config);
    const EdgeData coarse_scale = detector.detect(image);
    double scale_difference = 0.0;
    for (size_t i = 0; i < fine_scale.magnitude.size_in_elements(); ++i) {
        scale_difference += std::abs(fine_scale.magnitude.data()[i] - coarse_scale.magnitude.data()[i]);
    }
    ASCII_TEST_ASSERT(scale_difference > 0.1);

    config.scale_variance_floor = 0.0005f;
    config.scale_variance_ceil = 0.02f;
    config.adaptive_mode = "local";
    config.high_threshold = 0.01f;
    detector.set_config(config);
    const int low_threshold_count = edge_count(detector.detect(image));
    config.high_threshold = 0.8f;
    detector.set_config(config);
    const int high_threshold_count = edge_count(detector.detect(image));
    ASCII_TEST_ASSERT(low_threshold_count > high_threshold_count);

    config.high_threshold = 0.001f;
    config.global_percentile = 0.9f;
    config.tile_size = 16;
    config.use_hysteresis = false;
    config.adaptive_mode = "local";
    detector.set_config(config);
    const int local_count = edge_count(detector.detect(image));
    config.adaptive_mode = "hybrid";
    detector.set_config(config);
    const int hybrid_count = edge_count(detector.detect(image));
    ASCII_TEST_ASSERT(local_count != hybrid_count);
}

void test_runtime_cache_local_motion_and_area_downsample() {
    FrameBuffer first(64, 64, Color(0, 0, 0));
    PipelineRuntimeCache cache;
    PipelineRuntimeCache::Query query;
    query.reuse_limit = 4;
    query.still_threshold = 1.0f;
    ASCII_TEST_ASSERT(!cache.begin_frame(first, query).reuse_pipeline_result);
    Pipeline::Result cached_result;
    cached_result.cell_stats.resize(1);
    cache.commit_processed_result(cached_result, true, true, false);
    ASCII_TEST_ASSERT(cache.begin_frame(first, query).reuse_pipeline_result);

    FrameBuffer localized = first;
    localized.set_pixel(63, 63, Color(255, 255, 255));
    const auto changed = cache.begin_frame(localized, query);
    ASCII_TEST_ASSERT(!changed.reuse_pipeline_result);
    ASCII_TEST_ASSERT(!changed.reuse_cell_stats);

    FrameBuffer checker(64, 64);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const uint8_t value = ((x + y) % 2) ? 255 : 0;
            checker.set_pixel(x, y, Color(value, value, value));
        }
    }
    Pipeline::Config pipeline_config;
    pipeline_config.target_cols = 1;
    pipeline_config.target_rows = 1;
    pipeline_config.cell_width = 8;
    pipeline_config.cell_height = 8;
    pipeline_config.scale_mode = "stretch";
    pipeline_config.multi_scale = false;
    Pipeline pipeline(pipeline_config);
    const auto result = pipeline.process(checker);
    for (size_t i = 0; i < result.luminance.size_in_elements(); ++i) {
        ASCII_TEST_ASSERT(std::abs(result.luminance.data()[i] - 0.5f) < 0.01f);
    }
}

void test_bilateral_spatial_resolution_and_checked_allocations() {
    std::vector<CellStats> cells(80 * 20);
    for (int y = 0; y < 20; ++y) {
        for (int x = 0; x < 80; ++x) {
            auto& cell = cells[y * 80 + x];
            cell.mean_luminance = static_cast<float>(x) / 79.0f;
            cell.mean_r = cell.mean_luminance;
        }
    }
    BilateralGrid::Config config;
    config.enabled = true;
    config.spatial_bins = 8;
    BilateralGrid coarse(config);
    coarse.build(cells, 80, 20);
    ASCII_TEST_ASSERT(coarse.valid());
    ASCII_TEST_ASSERT(coarse.grid_cols() == 8);
    ASCII_TEST_ASSERT(coarse.grid_rows() == 2);
    config.spatial_bins = 40;
    BilateralGrid fine(config);
    fine.build(cells, 80, 20);
    ASCII_TEST_ASSERT(fine.grid_cols() == 40);
    ASCII_TEST_ASSERT(fine.grid_rows() == 10);

    bool threw = false;
    try {
        FrameBuffer invalid(-1, 4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    ASCII_TEST_ASSERT(threw);
}

float temporal_step_after_one_second(float fps) {
    TemporalSmoother::Config config;
    config.alpha = 0.3f;
    config.frame_rate = fps;
    config.use_wavelet_flicker = false;
    TemporalSmoother smoother(config);
    smoother.initialize(1, 1);
    smoother.smooth_luminance(0, 0.0f);
    float value = 0.0f;
    for (int i = 0; i < static_cast<int>(fps); ++i) {
        value = smoother.smooth_luminance(0, 1.0f);
    }
    return value;
}

void test_frame_rate_invariant_temporal_and_motion_reference() {
    const float at_15 = temporal_step_after_one_second(15.0f);
    const float at_24 = temporal_step_after_one_second(24.0f);
    const float at_30 = temporal_step_after_one_second(30.0f);
    const float at_60 = temporal_step_after_one_second(60.0f);
    ASCII_TEST_ASSERT(std::abs(at_15 - at_24) < 1e-5f);
    ASCII_TEST_ASSERT(std::abs(at_24 - at_30) < 1e-5f);
    ASCII_TEST_ASSERT(std::abs(at_15 - at_30) < 1e-5f);
    ASCII_TEST_ASSERT(std::abs(at_30 - at_60) < 1e-5f);

    TemporalSmoother smoother;
    smoother.initialize(2, 1);
    smoother.update_glyph_with_loss(0, 'A', 1.0f, 0.0f);
    smoother.update_glyph_with_loss(1, 'B', 1.0f, 0.0f);
    smoother.begin_frame();
    smoother.set_motion_offset(1, 1.0f, 0.0f);
    smoother.update_glyph_with_loss(0, 'C', 1.0f, 0.0f);
    ASCII_TEST_ASSERT(smoother.reference_glyph(1) == static_cast<uint32_t>('A'));
}

void test_exhaustive_glyph_selection_scene_cut_and_render_tolerance() {
    FontLoader loader;
    ASCII_TEST_ASSERT(loader.load_system_fallback(16.0f).success());
    GlyphCache cache;
    const auto codepoints = CharSet::get_set("basic");
    ASCII_TEST_ASSERT(cache.initialize(&loader, codepoints, 8, 16));

    CharSelector::Config selector_config;
    selector_config.transition_penalty = 0.0f;
    CharSelector selector(selector_config);
    selector.set_cache(&cache);
    for (int step = 0; step <= 10; ++step) {
        CellStats stats;
        stats.mean_luminance = step / 10.0f;
        stats.adaptive_level = 1;
        const auto selected = selector.select_unified(stats, 0);
        float exhaustive_loss = std::numeric_limits<float>::infinity();
        uint32_t exhaustive_glyph = 0;
        for (uint32_t glyph : cache.get_by_brightness()) {
            const auto* glyph_stats = cache.get_stats(glyph);
            if (!glyph_stats) continue;
            const float loss = selector.compute_loss(stats, *glyph_stats);
            if (loss < exhaustive_loss) {
                exhaustive_loss = loss;
                exhaustive_glyph = glyph;
            }
        }
        ASCII_TEST_ASSERT(selected.codepoint == exhaustive_glyph);
        ASCII_TEST_ASSERT(std::abs(selected.loss - exhaustive_loss) < 1e-6f);
    }

    TemporalSmoother smoother;
    smoother.initialize(1, 1);
    smoother.update_glyph_with_loss(0, ' ', 1.0f, 0.0f);
    smoother.begin_frame();
    ASCII_TEST_ASSERT(smoother.should_change_glyph_with_loss(0, '#', 0.0f, 1.0f, 0.0f));
    smoother.update_glyph_with_loss(0, '#', 1.0f, 0.0f);
    ASCII_TEST_ASSERT(smoother.frame_state()[0].last_glyph == static_cast<uint32_t>('#'));

    BitmapRenderer renderer;
    renderer.set_cache(&cache);
    renderer.set_cell_size(8, 16);
    ASCIICell blank;
    blank.codepoint = ' ';
    blank.fg_r = blank.fg_g = blank.fg_b = 255;
    const FrameBuffer blank_image = renderer.render({blank}, 1, 1);
    for (int y = 0; y < blank_image.height(); ++y) {
        for (int x = 0; x < blank_image.width(); ++x) {
            const Color pixel = blank_image.get_pixel(x, y);
            ASCII_TEST_ASSERT(pixel.r == 0 && pixel.g == 0 && pixel.b == 0);
        }
    }

    ASCIICell block;
    block.codepoint = 0x2588;
    block.fg_r = 255;
    block.fg_g = 0;
    block.fg_b = 0;
    const FrameBuffer block_image = renderer.render({block}, 1, 1);
    int red_pixels = 0;
    for (int y = 0; y < block_image.height(); ++y) {
        for (int x = 0; x < block_image.width(); ++x) {
            const Color pixel = block_image.get_pixel(x, y);
            if (pixel.r > 180 && pixel.g < 40 && pixel.b < 40) ++red_pixels;
        }
    }
    ASCII_TEST_ASSERT(red_pixels >= block_image.width() * block_image.height() / 2);
}

void test_edge_bounds_checking() {
    std::cout << "Testing edge detection bounds checking...\n";
    
    // Create a small test image
    FloatImage test_img(3, 3);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            test_img.set(x, y, 0.5f);
        }
    }
    
    // Set center to higher value
    test_img.set(1, 1, 1.0f);
    
    EdgeDetector detector;
    EdgeDetector::Config config;
    config.blur_sigma = 1.0f;
    config.low_threshold = 0.1f;
    config.high_threshold = 0.3f;
    detector.set_config(config);
    
    auto edges = detector.detect(test_img);
    
    // Should not crash and should produce valid results
    ASCII_TEST_ASSERT(!edges.magnitude.empty());
    ASCII_TEST_ASSERT(edges.magnitude.width() == 3);
    ASCII_TEST_ASSERT(edges.magnitude.height() == 3);
    
    std::cout << "[OK] Edge bounds checking test passed\n";
}

void test_discord_and_text_out() {
    std::cout << "Testing --discord grid sizing and --text-out CLI parsing...\n";

    // Aspect-matched Discord grids across landscape, ultrawide, square, and portrait inputs
    // must always fit strictly under Discord's 2,000-character limit including ``` code fence.
    const std::pair<int, int> aspect_cases[] = {
        {1920, 1080}, {700, 350}, {1024, 1024}, {1080, 1920}, {400, 100}, {100, 400}, {0, 0}
    };
    for (const auto& [sw, sh] : aspect_cases) {
        int c = 0, r = 0;
        fit_discord_grid(sw, sh, 2.0f, 120, 60, c, r);
        ASCII_TEST_ASSERT(c >= 1 && c <= 120);
        ASCII_TEST_ASSERT(r >= 1 && r <= 60);
        const int total = discord_codeblock_char_count(c, r);
        ASCII_TEST_ASSERT(total < kDiscordMaxMessageChars);
        ASCII_TEST_ASSERT(total >= 1200);
    }

    // CLI parsing for --discord and --text-out
    char p0[] = "ascii-engine";
    char p1[] = "input.png";
    char p2[] = "--discord";
    char p3[] = "--text-out";
    char p4[] = "sidecar.txt";
    char* argv[] = {p0, p1, p2, p3, p4};
    Args parsed = parse_args(5, argv);
    ASCII_TEST_ASSERT(parsed.valid);
    ASCII_TEST_ASSERT(parsed.discord);
    ASCII_TEST_ASSERT(parsed.discord_set);
    ASCII_TEST_ASSERT(parsed.text_output == "sidecar.txt");

    // Missing value for --text-out must fail cleanly
    char* argv_bad[] = {p0, p1, p3};
    Args bad = parse_args(3, argv_bad);
    ASCII_TEST_ASSERT(!bad.valid);

    std::cout << "[OK] Discord sizing and --text-out tests passed\n";
}

void test_font_validation() {
    std::cout << "Testing font security validation...\n";
    
    // Test font loader with invalid file
    FontLoader loader;
    auto result = loader.load("nonexistent_font.ttf");
    ASCII_TEST_ASSERT(!result.success());
    
    // Test font loader with invalid data in memory (too small)
    uint8_t small_data[] = {0x00, 0x01, 0x00, 0x00}; // TrueType signature but tiny
    auto mem_result = loader.load_from_memory(small_data, 4);
    ASCII_TEST_ASSERT(!mem_result.success());
    
    std::cout << "[OK] Font validation test passed\n";
}

int main() {
    std::cout << "Running critical fixes validation tests...\n\n";
    
    try {
        test_temporal_initialization();
        test_current_frame_hysteresis_and_orientation_controls();
        test_dither_error_propagation();
        test_pause_does_not_advance_source();
        test_motion_confidence_decay_affects_reuse();
        test_edge_controls_are_effective();
        test_runtime_cache_local_motion_and_area_downsample();
        test_bilateral_spatial_resolution_and_checked_allocations();
        test_frame_rate_invariant_temporal_and_motion_reference();
        test_exhaustive_glyph_selection_scene_cut_and_render_tolerance();
        test_cli_validation_and_precedence();
        test_config_numeric_validation();
        test_config_toml_validation();
        test_orientation_preset_precedence_and_hash();
        test_classic_profile_and_invert();
        test_discord_and_text_out();
        test_edge_bounds_checking();
        test_font_validation();
        
        std::cout << "\n[OK] All critical fixes tests passed!\n";
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] Test failed with exception: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "[FAIL] Test failed with unknown exception\n";
        return 1;
    }
}
