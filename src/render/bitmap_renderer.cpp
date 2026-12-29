#include "bitmap_renderer.hpp"
#include "core/color_space.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ascii {

namespace {
Size bitmap_size(int cols, int rows, int cell_width, int cell_height) {
    if (cols < 0 || rows < 0 || cell_width <= 0 || cell_height <= 0) {
        throw std::invalid_argument("Invalid bitmap grid or cell dimensions");
    }
    if (cols == 0 || rows == 0) return {};
    const int64_t width = static_cast<int64_t>(cols) * cell_width;
    const int64_t height = static_cast<int64_t>(rows) * cell_height;
    // Match the public configuration's analysis/output raster limit.
    if (width > std::numeric_limits<int>::max() || height > std::numeric_limits<int>::max() ||
        width > 100000000 / height) {
        throw std::length_error("Bitmap dimensions are too large");
    }
    return {static_cast<int>(width), static_cast<int>(height)};
}
}

BitmapRenderer::BitmapRenderer() = default;

void BitmapRenderer::set_cache(GlyphCache* cache) {
    cache_ = cache;
}

void BitmapRenderer::set_cell_size(int width, int height) {
    (void)bitmap_size(1, 1, width, height);
    cell_width_ = width;
    cell_height_ = height;
}

FrameBuffer BitmapRenderer::render(const std::vector<uint32_t>& codepoints, int cols, int rows) {
    const auto size = bitmap_size(cols, rows, cell_width_, cell_height_);
    FrameBuffer result(size.width, size.height, Color(0, 0, 0, 255));
    if (result.empty()) return result;

    uint8_t* dst = result.data();
    const int dst_w = result.width();
    const int dst_h = result.height();
    const int cw = cell_width_;
    const int ch = cell_height_;
    const size_t total_cells = codepoints.size();

#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < rows; ++row) {
        const int y0 = row * ch;
        for (int col = 0; col < cols; ++col) {
            const size_t idx = static_cast<size_t>(row) * cols + col;
            if (idx >= total_cells) continue;

            const uint32_t cp = codepoints[idx];
            if (cp == 0x0020u) continue;
            const GlyphBitmap* glyph = cache_ ? cache_->get_bitmap(cp) : nullptr;
            if (!glyph || glyph->empty()) continue;

            const int x0 = col * cw;
            const int y_lim = std::min({glyph->height, ch, dst_h - y0});
            const int x_lim = std::min({glyph->width, cw, dst_w - x0});
            const int gw = glyph->width;
            const uint8_t* gpix = glyph->pixels.data();
            constexpr float kInv255 = 1.0f / 255.0f;

            for (int gy = 0; gy < y_lim; ++gy) {
                uint8_t* out = dst + (static_cast<size_t>(y0 + gy) * dst_w + x0) * 4;
                const uint8_t* grow = gpix + static_cast<size_t>(gy) * gw;
                for (int gx = 0; gx < x_lim; ++gx) {
                    const uint8_t alpha = grow[gx];
                    if (alpha > 0) {
                        const uint8_t value = ColorSpace::linear_to_srgb(alpha * kInv255);
                        out[0] = value;
                        out[1] = value;
                        out[2] = value;
                        out[3] = 255;
                    }
                    out += 4;
                }
            }
        }
    }

    return result;
}

FrameBuffer BitmapRenderer::render(const std::vector<ASCIICell>& cells, int cols, int rows) {
    const auto size = bitmap_size(cols, rows, cell_width_, cell_height_);
    FrameBuffer result(size.width, size.height, Color(0, 0, 0, 255));
    if (result.empty()) return result;
    uint8_t* dst = result.data();
    const int dst_w = result.width();
    const int dst_h = result.height();
    const int cw = cell_width_;
    const int ch = cell_height_;
    const size_t total_cells = cells.size();

#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < rows; ++row) {
        const int y0 = row * ch;
        const int y_lim = std::min(ch, dst_h - y0);
        for (int col = 0; col < cols; ++col) {
            const size_t idx = static_cast<size_t>(row) * cols + col;
            if (idx >= total_cells) continue;

            const ASCIICell& cell = cells[idx];
            const int x0 = col * cw;
            const int x_lim = std::min(cw, dst_w - x0);
            const GlyphBitmap* glyph = cache_ ? cache_->get_bitmap(cell.codepoint) : nullptr;

            // Fast solid-background path for spaces and missing/empty glyphs.
            if (!glyph || glyph->empty() || cell.codepoint == 0x0020u) {
                for (int gy = 0; gy < y_lim; ++gy) {
                    uint8_t* out = dst + (static_cast<size_t>(y0 + gy) * dst_w + x0) * 4;
                    for (int gx = 0; gx < x_lim; ++gx) {
                        out[0] = cell.bg_r;
                        out[1] = cell.bg_g;
                        out[2] = cell.bg_b;
                        out[3] = 255;
                        out += 4;
                    }
                }
                continue;
            }

            const auto foreground = ColorSpace::srgb_to_linear(cell.fg_r, cell.fg_g, cell.fg_b);
            const auto background = ColorSpace::srgb_to_linear(cell.bg_r, cell.bg_g, cell.bg_b);
            const int gw = glyph->width;
            const int gh = glyph->height;
            const uint8_t* gpix = glyph->pixels.data();
            constexpr float kInv255 = 1.0f / 255.0f;

            for (int gy = 0; gy < y_lim; ++gy) {
                uint8_t* out = dst + (static_cast<size_t>(y0 + gy) * dst_w + x0) * 4;
                const uint8_t* grow = (gy < gh) ? (gpix + static_cast<size_t>(gy) * gw) : nullptr;
                for (int gx = 0; gx < x_lim; ++gx) {
                    const uint8_t alpha = (grow && gx < gw) ? grow[gx] : 0;
                    if (alpha == 0) {
                        out[0] = cell.bg_r;
                        out[1] = cell.bg_g;
                        out[2] = cell.bg_b;
                    } else if (alpha == 255) {
                        out[0] = cell.fg_r;
                        out[1] = cell.fg_g;
                        out[2] = cell.fg_b;
                    } else {
                        const float a = alpha * kInv255;
                        ColorSpace::linear_to_srgb(background * (1.0f - a) + foreground * a,
                                                  out[0], out[1], out[2]);
                    }
                    out[3] = 255;
                    out += 4;
                }
            }
        }
    }

    return result;
}

}
