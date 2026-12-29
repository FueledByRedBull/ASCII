#pragma once

#include "font_loader.hpp"
#include "glyph_stats.hpp"
#include "core/edge_detector.hpp"
#include <array>
#include <vector>
#include <string>
#include <unordered_map>
#include <memory>

namespace ascii {

class GlyphCache {
public:
    GlyphCache();
    
    bool initialize(FontLoader* loader, const std::vector<uint32_t>& codepoints, int target_width, int target_height,
                    const EdgeDetector::Config& orientation_config = {});
    
    const GlyphStats* get_stats(uint32_t codepoint) const;
    const GlyphBitmap* get_bitmap(uint32_t codepoint) const;
    
    const std::vector<uint32_t>& get_by_brightness() const;
    const std::vector<uint32_t>& get_edge_glyphs() const;
    
    int cell_width() const { return cell_width_; }
    int cell_height() const { return cell_height_; }
    
private:
    void render_and_analyze(uint32_t codepoint);
    void rebuild_ascii_fast_tables();
    
    FontLoader* loader_ = nullptr;
    int cell_width_ = 8;
    int cell_height_ = 16;
    EdgeDetector::Config orientation_config_;
    
    std::unordered_map<uint32_t, GlyphBitmap> bitmaps_;
    std::unordered_map<uint32_t, GlyphStats> stats_;
    std::array<const GlyphBitmap*, 128> ascii_bitmaps_{};
    std::array<const GlyphStats*, 128> ascii_stats_{};
    
    std::vector<uint32_t> brightness_sorted_;
    std::vector<uint32_t> edge_glyphs_;
};

}
