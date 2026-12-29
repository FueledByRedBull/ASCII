#include "contour_extractor.hpp"

#include "avx2_kernels.hpp"
#include "cpu_features.hpp"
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
constexpr float kTan225 = 0.4142135623730950488f;
constexpr float kTan675 = 2.4142135623730950488f;

float wrap_pi(float angle) {
    while (angle < 0.0f) angle += kPi;
    while (angle >= kPi) angle -= kPi;
    return angle;
}

int bin_from_tangent_deg(float deg) {
    if (deg < 22.5f || deg >= 157.5f) return 0;  // '-'
    if (deg < 67.5f) return 1;                   // '\\'
    if (deg < 112.5f) return 2;                  // '|'
    return 3;                                    // '/'
}

// Quantizes tangent = gradient + pi/2 directly from (gx, gy) without atan2.
// Matches bin_from_tangent_deg(wrap_pi(atan2(gy, gx) + pi/2) * 180 / pi).
inline int bin_from_gradient_vec(float gx, float gy) {
    const float ax = std::abs(gx);
    const float ay = std::abs(gy);
    // Gradient near vertical (|gy| > tan(67.5) * |gx|) => tangent near horizontal ('-').
    if (ay > kTan675 * ax) return 0;
    // Gradient near horizontal (|gy| <= tan(22.5) * |gx|) => tangent near vertical ('|').
    if (ay <= kTan225 * ax) return 2;
    // Diagonal: gradient in Q1/Q3 (gx*gy > 0) => tangent in [112.5, 157.5) ('/', bin 3).
    // Gradient in Q2/Q4 (gx*gy < 0) => tangent in [22.5, 67.5) ('\\', bin 1).
    return (gx * gy > 0.0f) ? 3 : 1;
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
    if (w < 3 || h < 3) {
        gx.resize_zero(w, h);
        gy.resize_zero(w, h);
        return;
    }

    gx.resize_reuse(w, h);
    gy.resize_reuse(w, h);
    float* gx_all = gx.data();
    float* gy_all = gy.data();
    std::memset(gx_all, 0, static_cast<size_t>(w) * sizeof(float));
    std::memset(gy_all, 0, static_cast<size_t>(w) * sizeof(float));
    std::memset(gx_all + static_cast<size_t>(h - 1) * w, 0, static_cast<size_t>(w) * sizeof(float));
    std::memset(gy_all + static_cast<size_t>(h - 1) * w, 0, static_cast<size_t>(w) * sizeof(float));

    const bool use_avx2 = avx2_dispatch_enabled();
    constexpr float kInv32 = 1.0f / 32.0f;
    const float* src_all = src.data();
#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 1; y < h - 1; ++y) {
        const float* r0 = src_all + static_cast<size_t>(y - 1) * w;
        const float* r1 = src_all + static_cast<size_t>(y) * w;
        const float* r2 = src_all + static_cast<size_t>(y + 1) * w;
        float* ox = gx_all + static_cast<size_t>(y) * w;
        float* oy = gy_all + static_cast<size_t>(y) * w;
        ox[0] = 0.0f;
        ox[w - 1] = 0.0f;
        oy[0] = 0.0f;
        oy[w - 1] = 0.0f;
        int x = 1;
        if (use_avx2) {
            x = avx2::scharr_row(r0, r1, r2, ox, oy, x, w - 1);
        }
        for (; x < w - 1; ++x) {
            const float dx =
                (3.0f * (r0[x + 1] - r0[x - 1])) +
                (10.0f * (r1[x + 1] - r1[x - 1])) +
                (3.0f * (r2[x + 1] - r2[x - 1]));
            const float dy =
                (3.0f * (r2[x - 1] - r0[x - 1])) +
                (10.0f * (r2[x] - r0[x])) +
                (3.0f * (r2[x + 1] - r0[x + 1]));
            ox[x] = dx * kInv32;
            oy[x] = dy * kInv32;
        }
    }
}

void contour_nms_into(const FloatImage& magnitude, const FloatImage& gx_img,
                      const FloatImage& gy_img, FloatImage& result) {
    const int w = magnitude.width();
    const int h = magnitude.height();
    if (w < 3 || h < 3) {
        result.resize_zero(w, h);
        return;
    }

    result.resize_reuse(w, h);
    const float* mag = magnitude.data();
    const float* gxd = gx_img.data();
    const float* gyd = gy_img.data();
    float* dst = result.data();
    std::memset(dst, 0, static_cast<size_t>(w) * sizeof(float));
    std::memset(dst + static_cast<size_t>(h - 1) * w, 0, static_cast<size_t>(w) * sizeof(float));

#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 1; y < h - 1; ++y) {
        const size_t row = static_cast<size_t>(y) * w;
        const float* m_prev = mag + row - w;
        const float* m_cur = mag + row;
        const float* m_next = mag + row + w;
        const float* gx_row = gxd + row;
        const float* gy_row = gyd + row;
        float* out_row = dst + row;
        out_row[0] = 0.0f;
        out_row[w - 1] = 0.0f;

        for (int x = 1; x < w - 1; ++x) {
            const float m = m_cur[x];
            if (m <= 1e-4f) {
                out_row[x] = 0.0f;
                continue;
            }

            const float gx = gx_row[x];
            const float gy = gy_row[x];
            const float ax = std::abs(gx);
            const float ay = std::abs(gy);

            float m1 = 0.0f;
            float m2 = 0.0f;
            if (ay < kTan225 * ax) {
                m1 = m_cur[x - 1];
                m2 = m_cur[x + 1];
            } else if (ay >= kTan675 * ax) {
                m1 = m_prev[x];
                m2 = m_next[x];
            } else if (gx * gy >= 0.0f) {
                m1 = m_prev[x - 1];
                m2 = m_next[x + 1];
            } else {
                m1 = m_prev[x + 1];
                m2 = m_next[x - 1];
            }

            out_row[x] = (m >= m1 && m >= m2) ? m : 0.0f;
        }
    }
}

bool compute_half_angle_deg(float cos2, float sin2, float weight, int count, float& out_deg) {
    if (count < 2 || weight <= 1e-6f) return false;
    const float coherence = std::sqrt(cos2 * cos2 + sin2 * sin2) / weight;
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

struct ContourScratch {
    FloatImage perceptual;
    FloatImage blurred;
    std::vector<float> blur_tmp;
    FloatImage gx_tmp;
    FloatImage gy_tmp;
    FloatImage magnitude;
    FloatImage sel_gx;
    FloatImage sel_gy;
    std::vector<uint8_t> contour_mask;
    std::vector<int> stack;
    std::vector<CellCandidate> candidates;
    std::vector<uint8_t> final_active;
    std::vector<uint8_t> pruned;

    void release_large() {
        perceptual = FloatImage();
        blurred = FloatImage();
        std::vector<float>().swap(blur_tmp);
        gx_tmp = FloatImage();
        gy_tmp = FloatImage();
        magnitude = FloatImage();
        sel_gx = FloatImage();
        sel_gy = FloatImage();
        std::vector<uint8_t>().swap(contour_mask);
        std::vector<int>().swap(stack);
    }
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

    thread_local ContourScratch tls_scratch;
    ContourScratch* const sc = &tls_scratch;

    // Perceptual gamma lift so dark and bright boundaries carry equal contour weight.
    const bool use_avx2 = avx2_dispatch_enabled();
    sc->perceptual.resize_reuse(w, h);
    const float* const lum_base = luminance.data();
    float* const perc_base = sc->perceptual.data();
#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const float* src_row = lum_base + static_cast<size_t>(y) * w;
        float* dst_row = perc_base + static_cast<size_t>(y) * w;
        int x = 0;
        if (use_avx2) {
            x = avx2::perceptual_sqrt_row(src_row, dst_row, w);
        }
        for (; x < w; ++x) {
            const float v = std::clamp(src_row[x], 0.0f, 1.0f);
            dst_row[x] = std::sqrt(v);
        }
    }

    // Fine Scharr directly into sel_gx / sel_gy; coarse Scharr into gx_tmp / gy_tmp,
    // avoiding two extra full-frame buffers.
    EdgeDetector::gaussian_blur_into(sc->perceptual, config_.dog_sigma_inner, sc->blurred, sc->blur_tmp);
    compute_scharr_gradients(sc->blurred, sc->sel_gx, sc->sel_gy);

    EdgeDetector::gaussian_blur_into(sc->perceptual, config_.dog_sigma_outer, sc->blurred, sc->blur_tmp);
    compute_scharr_gradients(sc->blurred, sc->gx_tmp, sc->gy_tmp);

    sc->magnitude.resize_reuse(w, h);

    // Scale-compensate coarse gradients so macro silhouettes stay unbroken over fine noise.
    constexpr float kCoarseScale = 1.25f;
    const float* const gxc_base = sc->gx_tmp.data();
    const float* const gyc_base = sc->gy_tmp.data();
    float* const mag_base = sc->magnitude.data();
    float* const sel_gx_base = sc->sel_gx.data();
    float* const sel_gy_base = sc->sel_gy.data();
#ifdef HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const size_t row_off = static_cast<size_t>(y) * w;
        float* fx = sel_gx_base + row_off;
        float* fy = sel_gy_base + row_off;
        const float* cx = gxc_base + row_off;
        const float* cy = gyc_base + row_off;
        float* mag_row = mag_base + row_off;
        int x = 0;
        if (use_avx2) {
            x = avx2::combine_scharr_mag_grad_row(
                fx, fy, cx, cy, mag_row, fx, fy, w, kCoarseScale);
        }
        for (; x < w; ++x) {
            const float mf = std::sqrt(fx[x] * fx[x] + fy[x] * fy[x]);
            const float mc = std::sqrt(cx[x] * cx[x] + cy[x] * cy[x]) * kCoarseScale;
            if (mc >= mf) {
                mag_row[x] = mc;
                fx[x] = cx[x];
                fy[x] = cy[x];
            } else {
                mag_row[x] = mf;
            }
        }
    }

    // Reuse sc->perceptual (no longer needed after coarse blur) as the NMS output buffer.
    contour_nms_into(sc->magnitude, sc->sel_gx, sc->sel_gy, sc->perceptual);
    const FloatImage& nms = sc->perceptual;
    const FloatImage& sel_gx = sc->sel_gx;
    const FloatImage& sel_gy = sc->sel_gy;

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
    auto& contour_mask = sc->contour_mask;
    contour_mask.assign(total_pixels, 0);
    auto& stack = sc->stack;
    stack.clear();
    if (stack.capacity() < std::min<size_t>(total_pixels / 8 + 16, 65536)) {
        stack.reserve(std::min<size_t>(total_pixels / 8 + 16, 65536));
    }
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
    auto& candidates = sc->candidates;
    candidates.assign(cell_count, CellCandidate{});
    const uint8_t* const contour_mask_data = contour_mask.data();
    CellCandidate* const candidates_data = candidates.data();
    const float* const sel_gx_all = sel_gx.data();
    const float* const sel_gy_all = sel_gy.data();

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

            const float* sel_gx_data = sel_gx_all;
            const float* sel_gy_data = sel_gy_all;

            for (int y = y0; y < y1; ++y) {
                const size_t row_off = static_cast<size_t>(y) * w;
                const float y_rel = (static_cast<float>(y - y0) + 0.5f) / static_cast<float>(ch);
                const bool is_top = (static_cast<float>(y) + 0.5f) < y_mid;
                for (int x = x0; x < x1; ++x) {
                    const size_t idx = row_off + x;
                    if (!contour_mask_data[idx]) continue;

                    const float mag = nms_data[idx];
                    const float gx_v = sel_gx_data[idx];
                    const float gy_v = sel_gy_data[idx];
                    const float m2 = gx_v * gx_v + gy_v * gy_v;
                    if (m2 <= 1e-12f) continue;
                    const float inv_m2 = 1.0f / m2;
                    // Algebraic doubled-angle tangent (tangent = gradient + pi/2):
                    // cos(2*tangent) = (gy^2 - gx^2) / m^2, sin(2*tangent) = -2*gx*gy / m^2.
                    const float c2 = (gy_v * gy_v - gx_v * gx_v) * inv_m2;
                    const float s2 = (-2.0f * gx_v * gy_v) * inv_m2;

                    sum_w += mag;
                    sum_cos2 += mag * c2;
                    sum_sin2 += mag * s2;
                    sum_y_rel += mag * y_rel;

                    const int bin = bin_from_gradient_vec(gx_v, gy_v);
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
            const float coherence = std::sqrt(sum_cos2 * sum_cos2 + sum_sin2 * sum_sin2) / sum_w;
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

            CellCandidate& cand = candidates_data[static_cast<size_t>(row) * grid_cols + col];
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
    auto& final_active = sc->final_active;
    final_active.assign(cell_count, 0);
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
        auto& pruned = sc->pruned;
        pruned.assign(final_active.begin(), final_active.end());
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

    // Avoid retaining multi-megabyte scratch buffers across giant still exports.
    if (total_pixels > 1000000u) {
        sc->release_large();
    }
}

}  // namespace ascii
