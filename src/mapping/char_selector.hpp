#pragma once

#include "core/types.hpp"
#include "glyph/glyph_cache.hpp"
#include "core/temporal.hpp"
#include <array>
#include <vector>
#include <cstdint>

namespace ascii {

struct UnifiedLossWeights {
    float brightness = 0.45f;
    float orientation = 0.40f;
    float contrast = 0.15f;
    float frequency = 0.20f;
    float texture = 0.15f;
    
    float normalize() const {
        return brightness + orientation + contrast + frequency + texture;
    }
};

class CharSelector {
public:
    struct Config {
        float edge_threshold = 0.1f;
        bool use_orientation_matching = true;
        bool use_simple_orientation = false;
        int orientation_bins = 8;
        
        UnifiedLossWeights loss_weights;
        float transition_penalty = 0.15f;
        bool use_unified_loss = true;
        bool enable_frequency_matching = true;
        bool enable_texture_matching = true;
        bool use_brightness_ramp = false;
        bool invert_brightness = false;
    };
    
    CharSelector() = default;
    explicit CharSelector(const Config& config);
    
    void set_cache(GlyphCache* cache);
    void set_config(const Config& config) { config_ = config; }
    const Config& config() const { return config_; }
    
    struct Selection {
        uint32_t codepoint;
        float score;
        float loss;
    };
    
    Selection select(const CellStats& stats, const TemporalSmoother& smoother, int idx);
    Selection select_ramp(float linear_luminance) const;
    Selection select_fill(float luminance);
    Selection select_edge(float orientation);
    Selection select_edge_simple(float orientation) const;
    
    Selection select_unified(const CellStats& stats, uint32_t prev_glyph);
    
    float compute_loss(const CellStats& cell, const GlyphStats& glyph) const;
    float compute_loss_for_glyph(const CellStats& cell, uint32_t glyph) const;
    float compute_transition_cost(uint32_t from_glyph, uint32_t to_glyph) const;
    
private:
    struct PreparedGlyph {
        uint32_t codepoint = 0;
        float brightness = 0.0f;
        float contrast = 0.0f;
        std::array<float, 4> ori_folded{};
        float ori_folded_norm_sq = 0.0f;
        uint8_t ori_folded_bins = 0;
        std::array<float, 8> ori_raw{};
        float ori_raw_norm_sq = 0.0f;
        uint8_t ori_raw_bins = 0;
        std::array<float, 8> freq{};
        uint8_t freq_bins = 0;
        std::array<float, 8> tex{};
        uint8_t tex_bins = 0;
        bool is_good_edge = false;
    };

    Config config_;
    GlyphCache* cache_ = nullptr;
    std::vector<PreparedGlyph> prepared_all_;
    std::vector<int> prepared_edge_indices_;
    std::array<int, 128> ascii_prepared_idx_{};

    void rebuild_prepared_table();
    const PreparedGlyph* find_prepared(uint32_t codepoint) const;
    float transition_cost_prepared(const PreparedGlyph* from_g, const PreparedGlyph& to_g) const;
    
    std::vector<float> compute_orientation_hist(float orientation, int bins) const;
    float orientation_hist_distance(const std::vector<float>& a, const std::vector<float>& b) const;
};

}
