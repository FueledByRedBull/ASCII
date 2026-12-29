#include "core/types.hpp"
#include "core/config.hpp"
#include "core/frame_source.hpp"
#include "core/pipeline.hpp"
#include "core/pipeline_runtime_cache.hpp"
#include "core/frame_composer.hpp"
#include "core/motion.hpp"
#include "core/output_utils.hpp"
#include "core/replay.hpp"
#include "core/temporal.hpp"
#include "core/threading.hpp"
#include "core/color_space.hpp"
#include "glyph/font_loader.hpp"
#include "glyph/glyph_cache.hpp"
#include "glyph/char_sets.hpp"
#include "mapping/char_selector.hpp"
#include "mapping/color_mapper.hpp"
#include "mapping/bilateral_grid.hpp"
#include "render/dither.hpp"
#include "render/terminal_renderer.hpp"
#include "render/block_renderer.hpp"
#include "render/bitmap_renderer.hpp"
#include "render/video_encoder.hpp"
#include "audio/audio_player.hpp"
#include "terminal/terminal.hpp"
#include "cli/args.hpp"
#include "cli/console_input.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

int run_main(int argc, char* argv[]) {
    ascii::Args args = ascii::parse_args(argc, argv);

    if (args.show_help) {
        ascii::print_help(argv[0]);
        return 0;
    }
    if (!args.valid) {
        std::cerr << "Error: " << args.error << "\n";
        return 1;
    }
    if (!args.inspect_replay_path.empty() && !args.play_replay_path.empty()) {
        std::cerr << "Error: --inspect-replay and --play-replay are mutually exclusive\n";
        return 1;
    }
    if (!args.inspect_replay_path.empty()) {
        return ascii::inspect_replay(args.inspect_replay_path);
    }
    if (!args.play_replay_path.empty()) {
        return ascii::play_replay(args.play_replay_path, args.output, args.color_mode);
    }

    ascii::Terminal terminal;
    auto term_info = terminal.get_info();

    ascii::Config config = ascii::Config::defaults();
    std::optional<ascii::Config> loaded_config;
    if (!args.config_path.empty()) {
        loaded_config = ascii::Config::load(args.config_path);
        if (!loaded_config) {
            std::cerr << "Error: Failed to load config file: " << args.config_path << "\n";
            return 1;
        }
    } else {
        loaded_config = ascii::Config::load_default();
    }

    if (loaded_config) {
        config = *loaded_config;
    }
    if (!args.profile.empty()) {
        config.profile = args.profile;
        ascii::apply_content_profile(config);
    }
    config = ascii::apply_cli_overrides(config, args);
    if (!args.replay_path.empty()) {
        config.output.replay_path = args.replay_path;
    }

    if (config.input.source.empty()) {
        std::cerr << "Error: No input specified\n";
        ascii::print_help(argv[0]);
        return 1;
    }

    std::string config_error;
    if (!config.validate(config_error)) {
        std::cerr << "Error: Invalid config: " << config_error << "\n";
        return 1;
    }

    const std::string output_target = config.output.target;
    const std::string text_sidecar = args.text_output;
    if (!text_sidecar.empty() && !ascii::ends_with_txt(text_sidecar)) {
        std::cerr << "Error: --text-out destination must use a .txt extension: " << text_sidecar << "\n";
        return 1;
    }
    if (!ascii::validate_output_destination(output_target) ||
        !ascii::validate_output_destination(text_sidecar) ||
        !ascii::validate_output_destination(config.output.replay_path)) return 1;
    if (ascii::same_local_path(config.input.source, output_target) ||
        ascii::same_local_path(config.input.source, text_sidecar) ||
        ascii::same_local_path(config.input.source, config.output.replay_path) ||
        ascii::same_local_path(output_target, text_sidecar) ||
        ascii::same_local_path(output_target, config.output.replay_path) ||
        ascii::same_local_path(text_sidecar, config.output.replay_path)) {
        std::cerr << "Error: Input, output, and replay paths must be distinct\n";
        return 1;
    }
    const ascii::OutputKind output_kind = ascii::classify_output_target(output_target);
    if (output_kind == ascii::OutputKind::Unsupported) {
        std::cerr << "Error: Unsupported output extension for target: " << output_target << "\n";
        return 1;
    }

    int cols = config.grid.cols > 0 ? config.grid.cols : term_info.cols;
    int rows = config.grid.rows > 0 ? config.grid.rows : term_info.rows;
    const bool ramp_mode = config.selector.mode == "ramp";
    uint64_t source_memory_budget = 512ull * 1024ull * 1024ull;
    const size_t audio_memory_limit = (config.debug.strict_memory ? 32ull : 256ull) * 1024ull * 1024ull;
    auto check_strict_memory = [&](int check_cols, int check_rows) -> bool {
        if (!config.debug.strict_memory) return true;
        constexpr size_t kStrictMemoryBudgetBytes = 512ull * 1024ull * 1024ull;
        const size_t pixel_width = static_cast<size_t>(check_cols) * static_cast<size_t>(config.grid.cell_width);
        const size_t pixel_height = static_cast<size_t>(check_rows) * static_cast<size_t>(config.grid.cell_height);
        const size_t pixels = pixel_width * pixel_height;
        const size_t cells = static_cast<size_t>(check_cols) * static_cast<size_t>(check_rows);
        const size_t audio_reserve = !config.no_audio && output_kind == ascii::OutputKind::Terminal
            ? audio_memory_limit * 3 : 0;
        const size_t bilateral_reserve = config.color.use_bilateral_grid
            ? static_cast<size_t>(std::min(check_cols, config.color.bilateral_spatial_bins)) *
              std::min(check_rows, config.color.bilateral_spatial_bins) *
              config.color.bilateral_range_bins * 5ull * sizeof(float)
            : 0;
        const size_t estimated_bytes = pixels * 96ull + cells * 256ull + audio_reserve + bilateral_reserve +
            32ull * 1024ull * 1024ull;
        if (estimated_bytes > kStrictMemoryBudgetBytes) {
            std::cerr << "Error: Strict memory estimate exceeds 512 MiB budget (estimated "
                      << (estimated_bytes / (1024ull * 1024ull)) << " MiB)\n";
            return false;
        }
        source_memory_budget = kStrictMemoryBudgetBytes - estimated_bytes;
        return true;
    };
    if (!args.discord && !check_strict_memory(cols, rows)) {
        return 1;
    }

    auto source = ascii::create_source(config.input.source);
    if (config.debug.strict_memory) source->set_pixel_limit(source_memory_budget / 32ull);
    if (!source->open(config.input.source)) {
        std::cerr << "Error: Failed to open input: " << config.input.source << "\n";
        return 1;
    }
    const auto* sequence = dynamic_cast<const ascii::ImageSequenceSource*>(source.get());
    const auto input_uses_path = [&](const std::string& path) {
        if (path.empty()) return false;
        if (!sequence) return ascii::same_local_path(config.input.source, path);
        for (const auto& input : sequence->input_files()) {
            if (ascii::same_local_path(input, path)) return true;
        }
        return false;
    };
    if (input_uses_path(output_target) ||
        input_uses_path(text_sidecar) ||
        input_uses_path(config.output.replay_path)) {
        std::cerr << "Error: Input, output, and replay paths must be distinct\n";
        return 1;
    }

    if (args.discord) {
        const auto src_size = source->frame_size();
        const int cap_cols = args.cols_set ? args.cols : 120;
        const int cap_rows = args.rows_set ? args.rows : 60;
        if (args.cols_set && args.rows_set &&
            ascii::discord_codeblock_char_count(args.cols, args.rows) < ascii::kDiscordMaxMessageChars) {
            cols = args.cols;
            rows = args.rows;
        } else {
            ascii::fit_discord_grid(src_size.width, src_size.height, config.grid.char_aspect,
                                    cap_cols, cap_rows, cols, rows);
        }
        config.grid.cols = cols;
        config.grid.rows = rows;
        if (!check_strict_memory(cols, rows)) {
            return 1;
        }
    }

    if (config.debug.strict_memory) {
        const auto source_size = source->frame_size();
        const uint64_t source_pixels = static_cast<uint64_t>(std::max(0, source_size.width)) *
                                       static_cast<uint64_t>(std::max(0, source_size.height));
        if (source_pixels > source_memory_budget / 32ull) {
            std::cerr << "Error: Source dimensions exceed strict memory budget\n";
            return 1;
        }
    }

    const int grid_cells = (cols > 0 && rows > 0)
        ? static_cast<int>(std::min<int64_t>(static_cast<int64_t>(cols) * rows,
                                              std::numeric_limits<int>::max()))
        : 0;
    ascii::configure_default_openmp_threads(args.fast_mode || ramp_mode, grid_cells);
    ascii::ColorMode color_mode = config.color.mode;
    ascii::ColorSpace::init();

    ascii::FontLoader font_loader;
    if (!config.font_path.empty()) {
        auto font_result = font_loader.load(config.font_path, static_cast<float>(config.grid.cell_height));
        if (!font_result.success()) {
            std::cerr << "Error: Failed to load font: " << config.font_path << " - " << font_result.message << "\n";
            return 1;
        }
    }

    if (!font_loader.is_loaded()) {
        auto fallback_result = font_loader.load_system_fallback(static_cast<float>(config.grid.cell_height));
        if (!fallback_result.success()) {
            std::cerr << "Error: " << fallback_result.message << "\n";
            return 1;
        }
    }

    ascii::Pipeline::Config pipeline_cfg;
    pipeline_cfg.target_cols = cols;
    pipeline_cfg.target_rows = rows;
    pipeline_cfg.cell_width = config.grid.cell_width;
    pipeline_cfg.cell_height = config.grid.cell_height;
    pipeline_cfg.char_aspect = config.grid.char_aspect;
    pipeline_cfg.blur_sigma = config.edge.blur_sigma;
    pipeline_cfg.edge_low = config.edge.low_threshold;
    pipeline_cfg.edge_high = config.edge.high_threshold;
    pipeline_cfg.use_hysteresis = config.edge.use_hysteresis;
    pipeline_cfg.scale_mode = config.grid.scale_mode;
    pipeline_cfg.quad_tree_adaptive = config.grid.quad_tree_adaptive;
    pipeline_cfg.quad_tree_max_depth = config.grid.quad_tree_max_depth;
    pipeline_cfg.quad_tree_variance_threshold = config.grid.quad_tree_variance_threshold;
    pipeline_cfg.multi_scale = config.edge.multi_scale;
    pipeline_cfg.scale_sigma_0 = config.edge.scale_sigma_0;
    pipeline_cfg.scale_sigma_1 = config.edge.scale_sigma_1;
    pipeline_cfg.adaptive_scale_selection = config.edge.adaptive_scale_selection;
    pipeline_cfg.scale_variance_floor = config.edge.scale_variance_floor;
    pipeline_cfg.scale_variance_ceil = config.edge.scale_variance_ceil;
    pipeline_cfg.use_anisotropic_diffusion = config.edge.use_anisotropic_diffusion;
    pipeline_cfg.diffusion_iterations = config.edge.diffusion_iterations;
    pipeline_cfg.diffusion_kappa = config.edge.diffusion_kappa;
    pipeline_cfg.diffusion_lambda = config.edge.diffusion_lambda;
    pipeline_cfg.adaptive_mode = config.edge.adaptive_mode;
    pipeline_cfg.tile_size = config.edge.tile_size;
    pipeline_cfg.dark_scene_floor = config.edge.dark_scene_floor;
    pipeline_cfg.global_percentile = config.edge.global_percentile;
    pipeline_cfg.contours_enabled = config.edge.contours_enabled;
    pipeline_cfg.contour_min_occupancy = config.edge.contour_min_occupancy;
    pipeline_cfg.contour_min_pixels = config.edge.contour_min_pixels;
    pipeline_cfg.contour_dominance_ratio = config.edge.contour_dominance_ratio;
    pipeline_cfg.contour_intersection_ratio = config.edge.contour_intersection_ratio;
    pipeline_cfg.contour_dog_sigma_inner = config.edge.contour_dog_sigma_inner;
    pipeline_cfg.contour_dog_sigma_outer = config.edge.contour_dog_sigma_outer;
    const bool simple_orientation = !ramp_mode && (config.selector.use_simple_orientation ||
        (config.selector.use_orientation_matching && config.selector.mode == "simple"));
    pipeline_cfg.enable_orientation_histogram = !ramp_mode && config.selector.use_orientation_matching && !simple_orientation;
    pipeline_cfg.enable_frequency_signature = !ramp_mode && config.selector.enable_frequency_matching;
    pipeline_cfg.enable_texture_signature = !ramp_mode && config.selector.enable_gabor_texture;
    ascii::Pipeline pipeline(pipeline_cfg);

    ascii::GlyphCache glyph_cache;
    auto codepoints = ascii::CharSet::get_set(config.selector.char_set);
    if (!glyph_cache.initialize(&font_loader, codepoints, config.grid.cell_width,
                                config.grid.cell_height, pipeline.edge_config())) {
        std::cerr << "Error: Failed to initialize glyph cache\n";
        return 1;
    }

    ascii::TemporalSmoother::Config temporal_cfg;
    temporal_cfg.alpha = config.temporal.alpha;
    temporal_cfg.transition_penalty = config.temporal.transition_penalty;
    temporal_cfg.edge_enter_threshold = config.temporal.edge_enter_threshold;
    temporal_cfg.edge_exit_threshold = config.temporal.edge_exit_threshold;
    temporal_cfg.use_wavelet_flicker = config.temporal.use_wavelet_flicker;
    temporal_cfg.wavelet_strength = config.temporal.wavelet_strength;
    temporal_cfg.wavelet_window = config.temporal.wavelet_window;
    temporal_cfg.frame_rate = static_cast<float>(config.fps);
    ascii::TemporalSmoother smoother(temporal_cfg);

    ascii::CharSelector::Config selector_cfg;
    selector_cfg.edge_threshold = config.edge.high_threshold;
    selector_cfg.use_brightness_ramp = ramp_mode;
    selector_cfg.invert_brightness = config.selector.invert;
    selector_cfg.use_orientation_matching =
        !ramp_mode && config.selector.use_orientation_matching && config.selector.mode == "histogram";
    selector_cfg.use_simple_orientation = simple_orientation;
    selector_cfg.use_unified_loss = config.selector.mode == "histogram" && !selector_cfg.use_simple_orientation;
    selector_cfg.loss_weights.brightness = config.selector.weight_brightness;
    selector_cfg.loss_weights.orientation = config.selector.weight_orientation;
    selector_cfg.loss_weights.contrast = config.selector.weight_contrast;
    selector_cfg.loss_weights.frequency = config.selector.weight_frequency;
    selector_cfg.loss_weights.texture = config.selector.weight_texture;
    selector_cfg.enable_frequency_matching = config.selector.enable_frequency_matching;
    selector_cfg.enable_texture_matching = config.selector.enable_gabor_texture;
    selector_cfg.transition_penalty = config.temporal.transition_penalty;
    ascii::CharSelector selector(selector_cfg);
    selector.set_cache(&glyph_cache);

    ascii::Ditherer::Config dither_cfg;
    dither_cfg.enabled = (color_mode == ascii::ColorMode::Ansi16 || color_mode == ascii::ColorMode::Ansi256);
    dither_cfg.error_clamp = config.color.dither_error_clamp;
    dither_cfg.use_blue_noise_halftone = config.color.use_blue_noise_halftone;
    dither_cfg.halftone_strength = config.color.halftone_strength;
    dither_cfg.halftone_cell_size = config.color.halftone_cell_size;
    ascii::Ditherer ditherer(dither_cfg);

    ascii::ColorMapper color_mapper(color_mode);
    color_mapper.set_ditherer(&ditherer);

    ascii::BilateralGrid::Config bilateral_cfg;
    bilateral_cfg.enabled = config.color.use_bilateral_grid;
    bilateral_cfg.spatial_bins = config.color.bilateral_spatial_bins;
    bilateral_cfg.range_bins = config.color.bilateral_range_bins;
    bilateral_cfg.spatial_sigma = config.color.bilateral_spatial_sigma;
    bilateral_cfg.range_sigma = config.color.bilateral_range_sigma;
    ascii::BilateralGrid bilateral_grid(bilateral_cfg);

    ascii::MotionEstimator::Config motion_cfg;
    motion_cfg.motion_cap = static_cast<float>(config.temporal.motion_cap_pixels);
    motion_cfg.solve_divisor = config.temporal.motion_solve_divisor;
    const float frame_rate_scale = std::max(config.fps, 1) / 30.0f;
    motion_cfg.max_reuse_frames = std::max(0, static_cast<int>(std::lround(
        config.temporal.motion_max_reuse_frames * frame_rate_scale)));
    motion_cfg.reuse_scene_threshold = config.temporal.motion_reuse_scene_threshold;
    motion_cfg.reuse_confidence_decay = config.temporal.motion_reuse_confidence_decay;
    motion_cfg.still_scene_threshold = config.temporal.motion_still_scene_threshold;
    motion_cfg.use_phase_correlation = config.temporal.use_phase_correlation;
    motion_cfg.phase_search_radius = config.temporal.phase_search_radius;
    motion_cfg.phase_blend = config.temporal.phase_blend;
    motion_cfg.phase_interval = std::max(1, static_cast<int>(std::lround(
        config.temporal.motion_phase_interval * frame_rate_scale)));
    motion_cfg.phase_scene_trigger = config.temporal.motion_phase_scene_trigger;
    ascii::MotionEstimator motion(motion_cfg);

    ascii::AudioPlayer audio;
    audio.set_memory_limit(audio_memory_limit);
    bool has_audio = false;
    if (!config.no_audio && config.output.target.empty()) {
        has_audio = audio.open(config.input.source);
    }

    ascii::VideoEncoder video_encoder;
    ascii::BitmapRenderer bitmap_renderer;
    bitmap_renderer.set_cache(&glyph_cache);
    bitmap_renderer.set_cell_size(config.grid.cell_width, config.grid.cell_height);

    const bool has_output = output_kind == ascii::OutputKind::EncodedVideo ||
                            output_kind == ascii::OutputKind::StillImage;
    if (has_output) {
        ascii::VideoEncoder::Config enc_cfg;
        enc_cfg.width = cols * config.grid.cell_width;
        enc_cfg.height = rows * config.grid.cell_height;
        enc_cfg.fps = config.fps;
        if (!video_encoder.open(output_target, enc_cfg)) {
            std::cerr << "Error: Failed to open output: " << output_target;
            if (!video_encoder.last_error().empty()) {
                std::cerr << " (" << video_encoder.last_error() << ")";
            }
            std::cerr << "\n";
            return 1;
        }
        std::cerr << "[OUTPUT] encoding to " << output_target << "\n";
    }

    ascii::TerminalRenderer term_renderer(terminal, color_mode);
    term_renderer.set_grid_size(cols, rows);

    ascii::BlockRenderer block_renderer;
    block_renderer.set_grid_size(cols, rows);

    ascii::ReplayWriter replay_writer;
    std::vector<ascii::ASCIICell> replay_prev_cells;
    bool replay_enabled = false;
    if (!config.output.replay_path.empty()) {
        replay_enabled = replay_writer.open(
            config.output.replay_path, cols, rows, config.fps, config.compute_hash());
        if (!replay_enabled) {
            std::cerr << "Error: Failed to open replay output: " << config.output.replay_path << "\n";
            video_encoder.close();
            return 1;
        }
    }

    const double source_fps = source->fps();
    const bool is_single_image = (source_fps == 0.0);
    const bool interactive = output_kind == ascii::OutputKind::Terminal &&
        config.input.source.rfind("pipe:", 0) != 0 && ascii::input::is_interactive();
    ascii::input::StdinGuard stdin_guard(interactive && !is_single_image);

    if (interactive && !is_single_image) {
        terminal.enter_alt_screen();
        terminal.hide_cursor();
        terminal.clear_screen();
    }

    if (has_audio) {
        audio.play();
    }

    const double target_fps = config.fps > 0 ? config.fps : (source_fps > 0.0 ? source_fps : 30.0);
    const auto frame_duration = std::chrono::duration<double>(1.0 / target_fps);
    const auto session_start = std::chrono::steady_clock::now();

    ascii::FrameBuffer frame;
    int frame_count = 0;
    double processing_seconds_total = 0.0;
    double stage_pipeline_seconds = 0.0;
    double stage_motion_seconds = 0.0;
    double stage_select_seconds = 0.0;
    double stage_render_seconds = 0.0;
    double stage_encode_seconds = 0.0;
    int encoded_frame_count = 0;
    bool encode_failed = false;
    bool decode_failed = false;
    bool replay_failed = false;
    bool text_failed = false;
    std::atomic<bool> paused{false};
    std::atomic<bool> running{true};
    float edge_threshold = config.edge.high_threshold;
    ascii::FloatImage prev_luminance;
    bool have_prev_luminance = false;
    ascii::PipelineRuntimeCache pipeline_runtime_cache;
    ascii::FrameComposer frame_composer;

    while (running) {
        const auto start = std::chrono::high_resolution_clock::now();

        if (interactive) {
            const int key = ascii::input::read_key();
            if (key == 'q' || key == 27) {
                running = false;
                break;
            } else if (key == ' ') {
                paused = !paused;
                if (paused) {
                    audio.pause();
                } else if (has_audio) {
                    audio.play();
                }
            } else if (key == 'c') {
                int mode_int = static_cast<int>(color_mode);
                mode_int = (mode_int + 1) % 5;
                color_mode = static_cast<ascii::ColorMode>(mode_int);
                color_mapper.set_mode(color_mode);
                term_renderer.set_color_mode(color_mode);
                auto dc = ditherer.config();
                dc.enabled = (color_mode == ascii::ColorMode::Ansi16 || color_mode == ascii::ColorMode::Ansi256);
                ditherer.set_config(dc);
                pipeline_runtime_cache.invalidate();
            } else if (key == '+' || key == '=') {
                edge_threshold = std::min(1.0f, edge_threshold + 0.05f);
                pipeline_cfg.edge_low = edge_threshold * 0.5f;
                pipeline_cfg.edge_high = edge_threshold;
                pipeline.set_config(pipeline_cfg);
                pipeline_runtime_cache.invalidate();
            } else if (key == '-') {
                edge_threshold = std::max(0.0f, edge_threshold - 0.05f);
                pipeline_cfg.edge_low = edge_threshold * 0.5f;
                pipeline_cfg.edge_high = edge_threshold;
                pipeline.set_config(pipeline_cfg);
                pipeline_runtime_cache.invalidate();
            }
        }

        if (paused) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        const auto read_status = ascii::read_frame_if_ready(*source, paused, frame);
        if (read_status == ascii::FrameReadStatus::Paused) {
            continue;
        }
        if (read_status == ascii::FrameReadStatus::End) {
            break;
        }
        if (read_status == ascii::FrameReadStatus::Error) {
            std::cerr << "Error: Input decode failed before clean end of stream: "
                      << config.input.source << "\n";
            decode_failed = true;
            break;
        }

        auto stage_start = std::chrono::high_resolution_clock::now();
        ascii::Pipeline::Result computed_result;
        const ascii::Pipeline::Result* result_ptr = nullptr;

        const bool need_color_buffer = color_mode == ascii::ColorMode::BlockArt;
        const bool need_color_stats = need_color_buffer ||
                                      color_mode != ascii::ColorMode::None ||
                                      config.color.use_bilateral_grid;
        const bool need_edges = !ramp_mode ||
                                (config.debug.enabled &&
                                 (config.debug.mode == "edges" || config.debug.mode == "orientation"));
        ascii::PipelineRuntimeCache::Query cache_query;
        cache_query.reuse_limit = std::max(0, config.temporal.motion_max_reuse_frames);
        cache_query.still_threshold = std::max(0.0f, config.temporal.motion_still_scene_threshold);
        cache_query.need_color_buffer = need_color_buffer;
        cache_query.need_color_stats = need_color_stats;
        cache_query.need_edges = need_edges;

        auto cache_decision = pipeline_runtime_cache.begin_frame(frame, cache_query);
        if (cache_decision.reuse_pipeline_result) {
            result_ptr = cache_decision.reused_result;
        } else {
            computed_result = pipeline.process(frame, cache_decision.process_options);
            pipeline_runtime_cache.commit_processed_result(
                std::move(computed_result), need_color_buffer, need_color_stats,
                cache_decision.reuse_cell_stats, need_edges);
            result_ptr = &pipeline_runtime_cache.cached_result();
        }

        const ascii::Pipeline::Result& result = *result_ptr;
        stage_pipeline_seconds += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - stage_start).count();

        stage_start = std::chrono::high_resolution_clock::now();
        if (config.color.use_bilateral_grid) {
            bilateral_grid.build(result.cell_stats, result.grid_cols, result.grid_rows);
        }

        if (config.temporal.motion_cap_pixels > 0 &&
            have_prev_luminance &&
            prev_luminance.width() == result.luminance.width() &&
            prev_luminance.height() == result.luminance.height()) {
            motion.compute_flow(prev_luminance, result.luminance);
        } else {
            motion.reset();
        }
        stage_motion_seconds += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - stage_start).count();

        ditherer.begin_frame(result.grid_cols, result.grid_rows);

        if (has_audio && !paused) {
            audio.sync_to_frame(frame_count, target_fps);
        }

        std::vector<ascii::ASCIICell> cells;
        if (config.debug.enabled && !config.debug.mode.empty()) {
            cells.resize(result.cell_stats.size());
            if (config.debug.mode == "grayscale") {
                constexpr char ramp[] = " .:-=+*#%@";
                for (size_t i = 0; i < cells.size(); ++i) {
                    const float lum = std::clamp(result.cell_stats[i].mean_luminance, 0.0f, 1.0f);
                    auto& cell = cells[i];
                    cell.codepoint = color_mode == ascii::ColorMode::None
                        ? static_cast<uint32_t>(ramp[static_cast<size_t>(lum * 9.0f)]) : 0x2588;
                    cell.fg_r = cell.fg_g = cell.fg_b = ascii::ColorSpace::linear_to_srgb(lum);
                }
            } else if (config.debug.mode == "edges") {
                for (size_t i = 0; i < cells.size(); ++i) {
                    const auto& stats = result.cell_stats[i];
                    auto& cell = cells[i];
                    cell.codepoint = static_cast<uint32_t>(stats.is_edge_cell ? '#' : ' ');
                    cell.fg_r = cell.fg_g = cell.fg_b = static_cast<uint8_t>(
                        std::clamp(stats.edge_strength * 255.0f * 4.0f, 0.0f, 255.0f));
                }
            } else if (config.debug.mode == "orientation") {
                constexpr float kPi = 3.14159265358979323846f;
                for (size_t i = 0; i < cells.size(); ++i) {
                    const auto& stats = result.cell_stats[i];
                    auto& cell = cells[i];
                    const float angle = stats.cell_orientation;
                    const float hue = (angle + kPi) / (2.0f * kPi);
                    cell.fg_r = static_cast<uint8_t>(std::abs(std::sin(hue * 6.28f)) * 255);
                    cell.fg_g = static_cast<uint8_t>(std::abs(std::sin((hue + 0.33f) * 6.28f)) * 255);
                    cell.fg_b = static_cast<uint8_t>(std::abs(std::sin((hue + 0.66f) * 6.28f)) * 255);
                    cell.codepoint = static_cast<uint32_t>(stats.is_edge_cell ? 'O' : '.');
                }
            }
            if (color_mode == ascii::ColorMode::None || color_mode == ascii::ColorMode::Ansi16 ||
                color_mode == ascii::ColorMode::Ansi256) {
                for (size_t i = 0; i < cells.size(); ++i) {
                    auto& cell = cells[i];
                    const auto mapped = color_mapper.map_with_dither(
                        static_cast<int>(i % result.grid_cols), static_cast<int>(i / result.grid_cols), 1,
                        cell.fg_r / 255.0f, cell.fg_g / 255.0f, cell.fg_b / 255.0f,
                        result.cell_stats[i].is_edge_cell);
                    cell.fg_r = mapped.r; cell.fg_g = mapped.g; cell.fg_b = mapped.b;
                }
            }
        } else {
            stage_start = std::chrono::high_resolution_clock::now();
            ascii::FrameComposer::Context compose_context{
                smoother,
                selector,
                color_mapper,
                bilateral_grid,
                motion,
                block_renderer,
                config,
                color_mode,
                edge_threshold
            };
            auto composed = frame_composer.compose(result, compose_context);
            cells = std::move(composed.cells);
            stage_select_seconds += std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - stage_start).count();
        }

        if (has_output) {
            const auto encode_start = std::chrono::high_resolution_clock::now();
            auto bitmap = bitmap_renderer.render(cells, result.grid_cols, result.grid_rows);
            if (!video_encoder.write_frame(bitmap)) {
                std::cerr << "Error: Failed to encode frame " << frame_count
                          << " to output: " << output_target;
                if (!video_encoder.last_error().empty()) {
                    std::cerr << " (" << video_encoder.last_error() << ")";
                }
                std::cerr << "\n";
                encode_failed = true;
                running = false;
            } else if (video_encoder.last_frame_was_written()) {
                ++encoded_frame_count;
            }
            stage_encode_seconds += std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - encode_start).count();
        }

        if (replay_enabled) {
            const bool replay_ok = replay_prev_cells.empty()
                ? replay_writer.write_frame(static_cast<uint32_t>(frame_count), cells)
                : replay_writer.write_frame_delta(
                    static_cast<uint32_t>(frame_count), cells, replay_prev_cells);
            if (!replay_ok) {
                std::cerr << "Error: Replay write failed at frame " << frame_count << "\n";
                replay_enabled = false;
                replay_failed = true;
                running = false;
            } else {
                replay_prev_cells = cells;
            }
        }

        if (!output_target.empty() && ascii::ends_with_txt(output_target)) {
            const std::string frame_path = ascii::text_frame_path(
                output_target,
                static_cast<uint32_t>(frame_count),
                is_single_image);
            if (input_uses_path(frame_path) ||
                ascii::same_local_path(config.output.replay_path, frame_path)) {
                std::cerr << "Error: Input, output, and replay paths must be distinct\n";
                text_failed = true;
                break;
            }
            if (!ascii::write_ascii_to_file(
                    frame_path, cells, result.grid_cols, result.grid_rows)) {
                std::cerr << "Error: Failed to write text output: " << frame_path << "\n";
                text_failed = true;
                running = false;
            }
        }

        if (!text_sidecar.empty()) {
            const std::string sidecar_path = ascii::text_frame_path(
                text_sidecar,
                static_cast<uint32_t>(frame_count),
                is_single_image || output_kind == ascii::OutputKind::StillImage);
            if (input_uses_path(sidecar_path) ||
                ascii::same_local_path(output_target, sidecar_path) ||
                ascii::same_local_path(config.output.replay_path, sidecar_path)) {
                std::cerr << "Error: Input, output, and replay paths must be distinct\n";
                text_failed = true;
                break;
            }
            if (!ascii::write_ascii_to_file(
                    sidecar_path, cells, result.grid_cols, result.grid_rows)) {
                std::cerr << "Error: Failed to write text output: " << sidecar_path << "\n";
                text_failed = true;
                running = false;
            }
        }

        if (output_kind == ascii::OutputKind::Terminal) {
            const auto render_start = std::chrono::high_resolution_clock::now();
            term_renderer.render(cells);
            terminal.flush();
            if (is_single_image) {
                terminal.write("\n");
            }
            stage_render_seconds += std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - render_start).count();
        }

        if (output_kind == ascii::OutputKind::StillImage && encoded_frame_count > 0) {
            running = false;
        }

        const auto elapsed = std::chrono::high_resolution_clock::now() - start;
        processing_seconds_total += std::chrono::duration<double>(elapsed).count();
        if (config.debug.profile_live) {
            const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
            std::cerr << "{\"frame\":" << frame_count
                      << ",\"ms\":" << ms
                      << ",\"fps\":" << (ms > 0.0 ? 1000.0 / ms : 0.0)
                      << "}\n";
        }
        if (output_kind == ascii::OutputKind::Terminal && !is_single_image) {
            const auto remaining = frame_duration - elapsed;
            if (remaining > std::chrono::nanoseconds(0)) {
                std::this_thread::sleep_for(remaining);
            }
        }
        if (!is_single_image && config.temporal.motion_cap_pixels > 0) {
            prev_luminance = result.luminance;
            have_prev_luminance = true;
        }

        frame_count++;
    }

    if (output_kind == ascii::OutputKind::Terminal) {
        ascii::input::restore_stdin();
        if (is_single_image && interactive) {
            terminal.write("\n\nPress Enter to exit...");
            terminal.flush();
            std::cin.get();
        }
        terminal.show_cursor();
        terminal.exit_alt_screen();
    }

    const bool processing_failed = decode_failed || encode_failed || replay_failed || text_failed;
    if (processing_failed) {
        video_encoder.abort();
        replay_writer.abort();
    }
    const bool encoder_closed_ok = !processing_failed && video_encoder.close();
    if (!encoder_closed_ok) replay_writer.abort();
    const bool replay_closed_ok = !processing_failed && encoder_closed_ok && replay_writer.close();
    if (!config.output.replay_path.empty() && !replay_closed_ok) {
        std::cerr << "Error: Failed to finalize replay output: " << config.output.replay_path << "\n";
        replay_failed = true;
    }
    audio.close();

    if (has_output) {
        if (processing_failed || !encoder_closed_ok || encoded_frame_count == 0) {
            std::cerr << "[OUTPUT] failed: " << output_target << "\n";
            if (!encoder_closed_ok && !video_encoder.last_error().empty()) {
                std::cerr << "[OUTPUT] close error: " << video_encoder.last_error() << "\n";
            }
            if (encoded_frame_count == 0) {
                std::cerr << "[OUTPUT] no frames were written.\n";
            }
        } else {
            std::cerr << "[OUTPUT] wrote " << output_target
                      << " (frames=" << encoded_frame_count << ")\n";
        }
    }

    const auto session_end = std::chrono::steady_clock::now();
    const double wall_seconds = std::chrono::duration<double>(session_end - session_start).count();
    if (frame_count > 0 && wall_seconds > 0.0) {
        const double effective_fps = static_cast<double>(frame_count) / wall_seconds;
        const double processing_fps = static_cast<double>(frame_count) / std::max(processing_seconds_total, 1e-9);
        const double known_stage_seconds = stage_pipeline_seconds + stage_motion_seconds +
                                           stage_select_seconds + stage_render_seconds +
                                           stage_encode_seconds;
        const double stage_misc_seconds = std::max(0.0, processing_seconds_total - known_stage_seconds);
        auto stage_pct = [&](double seconds) -> double {
            return (processing_seconds_total > 0.0)
                ? (100.0 * seconds / processing_seconds_total)
                : 0.0;
        };
        std::cerr << std::fixed << std::setprecision(2)
                  << "[PERF] frames=" << frame_count
                  << ", wall_s=" << wall_seconds
                  << ", effective_fps=" << effective_fps
                  << ", processing_fps=" << processing_fps
                  << "\n";
        std::cerr << std::fixed << std::setprecision(2)
                  << "[PERF_STAGES] pipeline_s=" << stage_pipeline_seconds
                  << ", motion_s=" << stage_motion_seconds
                  << ", select_s=" << stage_select_seconds
                  << ", render_s=" << stage_render_seconds
                  << ", encode_s=" << stage_encode_seconds
                  << ", misc_s=" << stage_misc_seconds
                  << "\n";
        std::cerr << std::fixed << std::setprecision(1)
                  << "[PERF_STAGES_PCT] pipeline=" << stage_pct(stage_pipeline_seconds) << "%"
                  << ", motion=" << stage_pct(stage_motion_seconds) << "%"
                  << ", select=" << stage_pct(stage_select_seconds) << "%"
                  << ", render=" << stage_pct(stage_render_seconds) << "%"
                  << ", encode=" << stage_pct(stage_encode_seconds) << "%"
                  << ", misc=" << stage_pct(stage_misc_seconds) << "%"
                  << "\n";
    } else {
        std::cerr << "[PERF] no frames processed.\n";
    }

    if (has_output && (encode_failed || !encoder_closed_ok || encoded_frame_count == 0)) {
        return 1;
    }
    if (decode_failed || replay_failed || text_failed) {
        return 1;
    }
    return 0;
}

int main(int argc, char* argv[]) {
    try {
        return run_main(argc, argv);
    } catch (const std::bad_alloc&) {
        std::cerr << "Error: Memory allocation failed\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
    }
    return 1;
}
