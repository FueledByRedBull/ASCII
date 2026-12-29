#pragma once

#include "core/types.hpp"
#include "cell_stats.hpp"
#include "contour_extractor.hpp"
#include "edge_detector.hpp"
#include <array>
#include <functional>
#include <string>

namespace ascii {

class Pipeline {
public:
    struct Config {
        int target_cols = 80;
        int target_rows = 24;
        int cell_width = 8;
        int cell_height = 16;
        float char_aspect = 2.0f;
        float blur_sigma = 1.0f;
        float edge_low = 0.05f;
        float edge_high = 0.15f;
        bool use_hysteresis = true;
        std::string scale_mode = "fit";
        bool quad_tree_adaptive = false;
        int quad_tree_max_depth = 2;
        float quad_tree_variance_threshold = 0.01f;
        
        bool multi_scale = true;
        float scale_sigma_0 = 0.8f;
        float scale_sigma_1 = 1.6f;
        bool adaptive_scale_selection = true;
        float scale_variance_floor = 0.0005f;
        float scale_variance_ceil = 0.02f;
        bool use_anisotropic_diffusion = false;
        int diffusion_iterations = 4;
        float diffusion_kappa = 0.08f;
        float diffusion_lambda = 0.2f;
        
        std::string adaptive_mode = "hybrid";
        int tile_size = 16;
        float dark_scene_floor = 0.02f;
        float global_percentile = 0.7f;
        bool enable_orientation_histogram = true;
        bool enable_frequency_signature = true;
        bool enable_texture_signature = true;
        bool contours_enabled = true;
        float contour_min_occupancy = 0.055f;
        int contour_min_pixels = 4;
        float contour_dominance_ratio = 1.35f;
        float contour_intersection_ratio = 1.25f;
        float contour_dog_sigma_inner = 0.8f;
        float contour_dog_sigma_outer = 1.6f;
    };
    
    Pipeline() : Pipeline(Config{}) {}
    explicit Pipeline(const Config& config);
    
    void set_config(const Config& config);
    const Config& config() const { return config_; }
    const EdgeDetector::Config& edge_config() const { return edge_detector_.config(); }
    
    struct Result {
        FloatImage luminance;
        EdgeData edges;
        std::vector<CellStats> cell_stats;
        int grid_cols = 0;
        int grid_rows = 0;
        FrameBuffer color_buffer;
        GradientData gradients;
    };

    struct ProcessOptions {
        bool need_color_buffer = true;
        bool need_color_stats = true;
        bool need_edges = true;
        const std::vector<CellStats>* reuse_cell_stats = nullptr;
    };
    
    static ProcessOptions default_process_options();
    Result process(const FrameBuffer& input, const ProcessOptions& options = default_process_options());
    
private:
    struct ResizePlan {
        int target_w = 0;
        int target_h = 0;
        int scale_w = 0;
        int scale_h = 0;
        int offset_x = 0;
        int offset_y = 0;
    };
    
    Config config_;
    EdgeDetector edge_detector_;
    CellStatsAggregator cell_aggregator_;
    ContourExtractor contour_extractor_;
    FloatImage gray_buffer_;
    std::array<float, 256> linear_lut_{};
    std::array<float, 256> lum_r_lut_{};
    std::array<float, 256> lum_g_lut_{};
    std::array<float, 256> lum_b_lut_{};
    
    void init_luminance_lut();
    void to_grayscale(const FrameBuffer& input, FloatImage& output) const;
    ResizePlan compute_resize_plan(int src_w, int src_h) const;
    void resize_for_cells(const FloatImage& input, FloatImage& output) const;
    void resize_color_for_cells(const FrameBuffer& input, int target_w, int target_h, FrameBuffer& output) const;
    void compute_cell_mean_colors(const FrameBuffer& input,
                                  int target_w, int target_h,
                                  int grid_cols, int grid_rows,
                                  std::vector<std::array<float, 3>>& means) const;
};

}
