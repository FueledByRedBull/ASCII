#include "contour_extractor.hpp"

#include "edge_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ascii {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float wrap_pi(float angle) {
    while (angle < 0.0f) angle += kPi;
    while (angle >= kPi) angle -= kPi;
    return angle;
}

float tangent_from_gradient(float gradient_angle) {
    return wrap_pi(gradient_angle + 0.5f * kPi);
}

int bin_from_tangent_deg(float deg) {
    if (deg < 22.5f || deg >= 157.5f) return 0;  // '-'
    if (deg < 67.5f) return 1;                   // '\\'
    if (deg < 112.5f) return 2;                  // '|'
    return 3;                                    // '/'
}

uint32_t glyph_for_bin(int bin) {
    switch (bin) {
    case 0: return static_cast<uint32_t>('-');
    case 1: return static_cast<uint32_t>('\\');
    case 2: return static_cast<uint32_t>('|');
    default: return static_cast<uint32_t>('/');
    }
}

void compute_scharr_gradients(const FloatImage& src, FloatImage& gx, FloatImage& gy) {
    const int w = src.width();
    const int h = src.height();
    gx = FloatImage(w, h, 0.0f);
    gy = FloatImage(w, h, 0.0f);
    if (w < 3 || h < 3) return;

    constexpr float kInv32 = 1.0f / 32.0f;
#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 1; y < h - 1; ++y) {
        const float* r0 = src.data() + static_cast<size_t>(y - 1) * w;
        const float* r1 = src.data() + static_cast<size_t>(y) * w;
        const float* r2 = src.data() + static_cast<size_t>(y + 1) * w;
        float* ox = gx.data() + static_cast<size_t>(y) * w;
        float* oy = gy.data() + static_cast<size_t>(y) * w;
        for (int x = 1; x < w - 1; ++x) {
            const float dx =
                (-3.0f * r0[x - 1] + 3.0f * r0[x + 1]) +
                (-10.0f * r1[x - 1] + 10.0f * r1[x + 1]) +
                (-3.0f * r2[x - 1] + 3.0f * r2[x + 1]);
            const float dy =
                (-3.0f * r0[x - 1] - 10.0f * r0[x] - 3.0f * r0[x + 1]) +
                (3.0f * r2[x - 1] + 10.0f * r2[x] + 3.0f * r2[x + 1]);
            ox[x] = dx * kInv32;
            oy[x] = dy * kInv32;
        }
    }
}

bool compute_half_angle_deg(float cos2, float sin2, float weight, int count, float& out_deg) {
    if (count < 2 || weight <= 1e-6f) return false;
    const float coherence = std::hypot(cos2, sin2) / weight;
    if (coherence < 0.45f) return false;
    const float theta = wrap_pi(0.5f * std::atan2(sin2, cos2));
    out_deg = theta * 180.0f / kPi;
    return true;
}

float angle_diff_pi(float a, float b) {
    const float d = std::abs(wrap_pi(a) - wrap_pi(b));
    return std::min(d, kPi - d);
}

struct CellCandidate {
    bool strong = false;
    bool weak = false;
    uint32_t glyph = 0;
    float tangent = 0.0f;
    float occupancy = 0.0f;
    float strength = 0.0f;
};

}  // namespace

void ContourExtractor::apply(const FloatImage& luminance,
                             const EdgeData& edges,
                             int cell_width,
                             int cell_height,
                             int grid_cols,
                             int grid_rows,
                             std::vector<CellStats>& cells) const {
    if (grid_cols < 0 || grid_rows < 0 || cell_width < 0 || cell_height < 0) {
        throw std::invalid_argument("Contour geometry must be non-negative");
    }
    const bool active = config_.enabled && !luminance.empty() && grid_cols > 0 && grid_rows > 0;
    if (active) {
        if (cell_width == 0 || cell_height == 0 ||
            grid_cols > 1 + (luminance.width() - 1) / cell_width ||
            grid_rows > 1 + (luminance.height() - 1) / cell_height ||
            cells.size() < checked_image_size(grid_cols, grid_rows)) {
            throw std::invalid_argument("Contour grid does not match its cells");
        }
        if (!edges.empty() && (edges.size() != luminance.size() ||
            edges.edge_mask.size() != luminance.size_in_elements())) {
            throw std::invalid_argument("Contour edge mask does not match the image");
        }
    }
    for (auto& cell : cells) {
        cell.has_contour = false;
        cell.contour_codepoint = 0;
        cell.contour_strength = 0.0f;
    }
    if (!active) return;

    const int w = luminance.width();
    const int h = luminance.height();

    // Perceptual gamma lift so dark and bright boundaries carry equal contour weight.
    FloatImage perceptual(w, h, 0.0f);
#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const float* src_row = luminance.data() + static_cast<size_t>(y) * w;
        float* dst_row = perceptual.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const float v = std::clamp(src_row[x], 0.0f, 1.0f);
            dst_row[x] = std::sqrt(v);
        }
    }

    const FloatImage blurred_fine = EdgeDetector::gaussian_blur(perceptual, config_.dog_sigma_inner);
    const FloatImage blurred_coarse = EdgeDetector::gaussian_blur(perceptual, config_.dog_sigma_outer);

    FloatImage gxf, gyf, gxc, gyc;
    compute_scharr_gradients(blurred_fine, gxf, gyf);
    compute_scharr_gradients(blurred_coarse, gxc, gyc);

    FloatImage magnitude(w, h, 0.0f);
    FloatImage orientation(w, h, 0.0f);
#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const size_t row_off = static_cast<size_t>(y) * w;
        const float* fx = gxf.data() + row_off;
        const float* fy = gyf.data() + row_off;
        const float* cx = gxc.data() + row_off;
        const float* cy = gyc.data() + row_off;
        float* mag_row = magnitude.data() + row_off;
        float* ori_row = orientation.data() + row_off;
        for (int x = 0; x < w; ++x) {
            const float mf = std::hypot(fx[x], fy[x]);
            // Scale-compensate coarse gradients so macro silhouettes stay unbroken over fine noise.
            const float mc = std::hypot(cx[x], cy[x]) * 1.25f;
            if (mc >= mf) {
                mag_row[x] = mc;
                ori_row[x] = std::atan2(cy[x], cx[x]);
            } else {
                mag_row[x] = mf;
                ori_row[x] = std::atan2(fy[x], fx[x]);
            }
        }
    }

    const FloatImage nms = EdgeDetector::non_maximum_suppression(magnitude, orientation);

    // Deterministic global magnitude histogram for Canny-style dual hysteresis thresholds.
    constexpr int kHistBins = 512;
    std::array<uint64_t, kHistBins> mag_hist{};
    uint64_t nonzero_count = 0;
    float max_mag = 0.0f;
    const size_t total_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    const float* nms_data = nms.data();
    for (size_t i = 0; i < total_pixels; ++i) {
        const float m = nms_data[i];
        if (m > 1e-4f) {
            max_mag = std::max(max_mag, m);
            const int bin = std::clamp(static_cast<int>(m * static_cast<float>(kHistBins - 1)), 0, kHistBins - 1);
            mag_hist[static_cast<size_t>(bin)]++;
            nonzero_count++;
        }
    }

    if (nonzero_count == 0 || max_mag < 0.015f) {
        return;
    }

    const uint64_t target_rank = (nonzero_count * 88u) / 100u;
    uint64_t cumulative = 0;
    float p88 = max_mag;
    for (int b = 0; b < kHistBins; ++b) {
        cumulative += mag_hist[static_cast<size_t>(b)];
        if (cumulative >= target_rank) {
            p88 = static_cast<float>(b) / static_cast<float>(kHistBins - 1);
            break;
        }
    }

    const float high_thresh = std::clamp(p88 * 0.72f, 0.085f, 0.38f);
    const float low_thresh = std::max(0.040f, high_thresh * 0.45f);

    // 8-connected hysteresis trace links weak contour segments attached to strong edges.
    std::vector<uint8_t> contour_mask(total_pixels, 0);
    std::vector<int> stack;
    stack.reserve(std::min<size_t>(total_pixels / 8 + 16, 65536));
    for (int y = 0; y < h; ++y) {
        const size_t row_off = static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const size_t idx = row_off + x;
            if (nms_data[idx] >= high_thresh) {
                contour_mask[idx] = 1;
                stack.push_back(static_cast<int>(idx));
            }
        }
    }
    while (!stack.empty()) {
        const int idx = stack.back();
        stack.pop_back();
        const int cx = idx % w;
        const int cy = idx / w;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = cy + dy;
            if (ny < 0 || ny >= h) continue;
            const size_t nrow = static_cast<size_t>(ny) * w;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int nx = cx + dx;
                if (nx < 0 || nx >= w) continue;
                const size_t nidx = nrow + nx;
                if (!contour_mask[nidx] && nms_data[nidx] >= low_thresh) {
                    contour_mask[nidx] = 1;
                    stack.push_back(static_cast<int>(nidx));
                }
            }
        }
    }

    const size_t cell_count = static_cast<size_t>(grid_cols) * static_cast<size_t>(grid_rows);
    std::vector<CellCandidate> candidates(cell_count);

#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < grid_rows; ++row) {
        for (int col = 0; col < grid_cols; ++col) {
            const int x0 = col * cell_width;
            const int y0 = row * cell_height;
            const int x1 = x0 + std::min(cell_width, w - x0);
            const int y1 = y0 + std::min(cell_height, h - y0);
            const int cw = x1 - x0;
            const int ch = y1 - y0;
            const double area = static_cast<double>(cw) * static_cast<double>(ch);
            if (area <= 0.0) continue;

            const float x_mid = static_cast<float>(x0) + 0.5f * static_cast<float>(cw);
            const float y_mid = static_cast<float>(y0) + 0.5f * static_cast<float>(ch);

            std::array<float, 4> hist{0.0f, 0.0f, 0.0f, 0.0f};
            int contour_pixels = 0;
            float sum_w = 0.0f;
            float sum_cos2 = 0.0f;
            float sum_sin2 = 0.0f;
            float sum_y_rel = 0.0f;

            float top_c = 0.0f, top_s = 0.0f, top_w = 0.0f;
            float bot_c = 0.0f, bot_s = 0.0f, bot_w = 0.0f;
            int top_n = 0, bot_n = 0;

            float left_c = 0.0f, left_s = 0.0f, left_w = 0.0f;
            float right_c = 0.0f, right_s = 0.0f, right_w = 0.0f;
            int left_n = 0, right_n = 0;

            for (int y = y0; y < y1; ++y) {
                const size_t row_off = static_cast<size_t>(y) * w;
                const float y_rel = (static_cast<float>(y - y0) + 0.5f) / static_cast<float>(ch);
                const bool is_top = (static_cast<float>(y) + 0.5f) < y_mid;
                for (int x = x0; x < x1; ++x) {
                    const size_t idx = row_off + x;
                    if (!contour_mask[idx]) continue;

                    const float mag = nms_data[idx];
                    const float tangent = tangent_from_gradient(orientation.get(x, y));
                    const float c2 = std::cos(2.0f * tangent);
                    const float s2 = std::sin(2.0f * tangent);

                    sum_w += mag;
                    sum_cos2 += mag * c2;
                    sum_sin2 += mag * s2;
                    sum_y_rel += mag * y_rel;

                    const int bin = bin_from_tangent_deg(tangent * 180.0f / kPi);
                    hist[static_cast<size_t>(bin)] += mag;
                    contour_pixels++;

                    if (is_top) {
                        top_c += mag * c2;
                        top_s += mag * s2;
                        top_w += mag;
                        top_n++;
                    } else {
                        bot_c += mag * c2;
                        bot_s += mag * s2;
                        bot_w += mag;
                        bot_n++;
                    }

                    if ((static_cast<float>(x) + 0.5f) < x_mid) {
                        left_c += mag * c2;
                        left_s += mag * s2;
                        left_w += mag;
                        left_n++;
                    } else {
                        right_c += mag * c2;
                        right_s += mag * s2;
                        right_w += mag;
                        right_n++;
                    }
                }
            }

            if (contour_pixels == 0 || sum_w <= 1e-6f) continue;

            const float mean_tangent = wrap_pi(0.5f * std::atan2(sum_sin2, sum_cos2));
            const float coherence = std::hypot(sum_cos2, sum_sin2) / sum_w;
            const float mean_deg = mean_tangent * 180.0f / kPi;
            const float y_rel_mean = sum_y_rel / sum_w;

            // Aspect-aware occupancy so horizontal lines in 8x16 cells match vertical sensitivity.
            float aspect_boost = 1.0f;
            if (cw != ch) {
                const float ct = std::max(std::abs(std::cos(mean_tangent)), 1e-4f);
                const float st = std::max(std::abs(std::sin(mean_tangent)), 1e-4f);
                const float line_span = std::min(static_cast<float>(cw) / ct, static_cast<float>(ch) / st);
                aspect_boost = std::clamp(
                    static_cast<float>(std::max(cw, ch)) / std::max(line_span, 1.0f), 1.0f, 2.0f);
            }
            const float effective_occupancy =
                (static_cast<float>(contour_pixels) / static_cast<float>(area)) * aspect_boost;

            const bool is_strong = contour_pixels >= config_.min_pixels &&
                                   effective_occupancy >= config_.min_occupancy;
            const bool is_weak = !is_strong &&
                                 contour_pixels >= std::max(2, config_.min_pixels - 1) &&
                                 effective_occupancy >= config_.min_occupancy * 0.65f;
            if (!is_strong && !is_weak) continue;

            float top_deg = 0.0f, bot_deg = 0.0f;
            const bool have_tb = compute_half_angle_deg(top_c, top_s, top_w, top_n, top_deg) &&
                                 compute_half_angle_deg(bot_c, bot_s, bot_w, bot_n, bot_deg);
            float left_deg = 0.0f, right_deg = 0.0f;
            const bool have_lr = compute_half_angle_deg(left_c, left_s, left_w, left_n, left_deg) &&
                                 compute_half_angle_deg(right_c, right_s, right_w, right_n, right_deg);

            auto is_rising = [](float d) { return d >= 106.0f && d <= 165.0f; };
            auto is_falling = [](float d) { return d >= 15.0f && d <= 74.0f; };

            const float hv_min = std::min(hist[0], hist[2]);
            const float hv_max = std::max(hist[0], hist[2]);
            const bool hv_cross = hv_max > 0.0f &&
                                  (hv_max / std::max(hv_min, 1e-6f)) < config_.intersection_ratio &&
                                  (hist[0] + hist[2]) >= 0.50f * sum_w;

            const float diag_min = std::min(hist[1], hist[3]);
            const float diag_max = std::max(hist[1], hist[3]);
            const bool diag_cross = diag_max > 0.0f &&
                                    (diag_max / std::max(diag_min, 1e-6f)) < config_.intersection_ratio &&
                                    (hist[1] + hist[3]) >= 0.50f * sum_w;

            uint32_t glyph = 0;
            if (hv_cross && coherence < 0.55f) {
                glyph = static_cast<uint32_t>('+');
            } else if (have_lr && is_rising(left_deg) && is_falling(right_deg) &&
                       y_rel_mean <= 0.68f && coherence < 0.80f) {
                glyph = static_cast<uint32_t>('^');
            } else if (have_tb && is_rising(top_deg) && is_falling(bot_deg) &&
                       mean_deg >= 52.0f && mean_deg <= 128.0f) {
                glyph = static_cast<uint32_t>('(');
            } else if (have_tb && is_falling(top_deg) && is_rising(bot_deg) &&
                       mean_deg >= 52.0f && mean_deg <= 128.0f) {
                glyph = static_cast<uint32_t>(')');
            } else if (diag_cross && coherence < 0.32f) {
                glyph = static_cast<uint32_t>('+');
            } else if (coherence < 0.25f) {
                glyph = static_cast<uint32_t>('+');
            } else {
                const int bin = bin_from_tangent_deg(mean_deg);
                if (bin == 0 && y_rel_mean >= 0.72f) {
                    glyph = static_cast<uint32_t>('_');
                } else {
                    glyph = glyph_for_bin(bin);
                }
            }

            CellCandidate& cand = candidates[static_cast<size_t>(row) * grid_cols + col];
            cand.strong = is_strong;
            cand.weak = is_weak;
            cand.glyph = glyph;
            cand.tangent = mean_tangent;
            cand.occupancy = effective_occupancy;
            cand.strength = sum_w / static_cast<float>(contour_pixels);
        }
    }

    // Pass 2: Cell-level contour linking & isolated speckle pruning on multi-cell grids.
    const bool multi_cell = grid_cols >= 3 || grid_rows >= 3;
    std::vector<uint8_t> final_active(cell_count, 0);
    for (size_t i = 0; i < cell_count; ++i) {
        final_active[i] = candidates[i].strong ? 1 : 0;
    }

    if (multi_cell) {
        // Promote weak cells that smoothly continue an adjacent strong contour cell.
        for (int row = 0; row < grid_rows; ++row) {
            for (int col = 0; col < grid_cols; ++col) {
                const size_t idx = static_cast<size_t>(row) * grid_cols + col;
                if (!candidates[idx].weak) continue;
                int compat_strong = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int nr = row + dy;
                    if (nr < 0 || nr >= grid_rows) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nc = col + dx;
                        if (nc < 0 || nc >= grid_cols) continue;
                        const size_t nidx = static_cast<size_t>(nr) * grid_cols + nc;
                        if (!candidates[nidx].strong) continue;
                        if (angle_diff_pi(candidates[idx].tangent, candidates[nidx].tangent) <= 0.65f) {
                            compat_strong++;
                        }
                    }
                }
                if (compat_strong >= 1) {
                    final_active[idx] = 1;
                }
            }
        }

        // Prune isolated weak single-cell speckles with zero active 8-neighbors.
        std::vector<uint8_t> pruned = final_active;
        for (int row = 0; row < grid_rows; ++row) {
            for (int col = 0; col < grid_cols; ++col) {
                const size_t idx = static_cast<size_t>(row) * grid_cols + col;
                if (!final_active[idx]) continue;
                bool has_neighbor = false;
                for (int dy = -1; dy <= 1 && !has_neighbor; ++dy) {
                    const int nr = row + dy;
                    if (nr < 0 || nr >= grid_rows) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nc = col + dx;
                        if (nc < 0 || nc >= grid_cols) continue;
                        if (final_active[static_cast<size_t>(nr) * grid_cols + nc]) {
                            has_neighbor = true;
                            break;
                        }
                    }
                }
                if (!has_neighbor &&
                    !(candidates[idx].occupancy >= config_.min_occupancy * 2.2f &&
                      candidates[idx].strength >= high_thresh * 1.4f)) {
                    pruned[idx] = 0;
                }
            }
        }
        final_active = std::move(pruned);
    }

    for (size_t i = 0; i < cell_count; ++i) {
        if (!final_active[i]) continue;
        cells[i].has_contour = true;
        cells[i].contour_codepoint = candidates[i].glyph;
        cells[i].contour_strength = candidates[i].strength;
    }
}

}  // namespace ascii
