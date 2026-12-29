#include "char_selector.hpp"
#include "core/color_space.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace ascii {

namespace {

float perceptual_ramp_position(float linear_luminance, bool invert) {
    const float clamped = std::isfinite(linear_luminance)
        ? std::clamp(linear_luminance, 0.0f, 1.0f)
        : 0.0f;
    const float perceptual = ColorSpace::linear_to_srgb(clamped) / 255.0f;
    return invert ? (1.0f - perceptual) : perceptual;
}

}  // namespace

CharSelector::CharSelector(const Config& config) : config_(config) {
    ascii_prepared_idx_.fill(-1);
}

void CharSelector::set_cache(GlyphCache* cache) {
    cache_ = cache;
    rebuild_prepared_table();
}

void CharSelector::rebuild_prepared_table() {
    prepared_all_.clear();
    prepared_edge_indices_.clear();
    ascii_prepared_idx_.fill(-1);
    if (!cache_) return;

    const auto& sorted = cache_->get_by_brightness();
    prepared_all_.reserve(sorted.size());
    for (uint32_t cp : sorted) {
        const auto* st = cache_->get_stats(cp);
        if (!st) continue;
        PreparedGlyph pg;
        pg.codepoint = cp;
        pg.brightness = st->brightness;
        pg.contrast = st->contrast;
        pg.is_good_edge = st->is_good_edge_glyph();

        const int obins = std::min(static_cast<int>(st->orientation_hist.size()), 8);
        pg.ori_raw_bins = static_cast<uint8_t>(obins);
        float raw_sq = 0.0f;
        for (int i = 0; i < obins; ++i) {
            const float v = st->orientation_hist[static_cast<size_t>(i)];
            pg.ori_raw[static_cast<size_t>(i)] = v;
            raw_sq += v * v;
        }
        pg.ori_raw_norm_sq = raw_sq;

        const int fbins_ori = obins >= 2 ? obins / 2 : obins;
        pg.ori_folded_bins = static_cast<uint8_t>(fbins_ori);
        float folded_sq = 0.0f;
        for (int i = 0; i < fbins_ori; ++i) {
            float v = st->orientation_hist[static_cast<size_t>(i)];
            if (i + fbins_ori < obins) {
                v += st->orientation_hist[static_cast<size_t>(i + fbins_ori)];
            }
            pg.ori_folded[static_cast<size_t>(i)] = v;
            folded_sq += v * v;
        }
        pg.ori_folded_norm_sq = folded_sq;

        const int fbins = std::min(static_cast<int>(st->frequency_signature.size()), 8);
        pg.freq_bins = static_cast<uint8_t>(fbins);
        for (int i = 0; i < fbins; ++i) {
            pg.freq[static_cast<size_t>(i)] = st->frequency_signature[static_cast<size_t>(i)];
        }

        const int tbins = std::min(static_cast<int>(st->texture_signature.size()), 8);
        pg.tex_bins = static_cast<uint8_t>(tbins);
        for (int i = 0; i < tbins; ++i) {
            pg.tex[static_cast<size_t>(i)] = st->texture_signature[static_cast<size_t>(i)];
        }

        const int idx = static_cast<int>(prepared_all_.size());
        prepared_all_.push_back(pg);
        if (cp < 128u) {
            ascii_prepared_idx_[cp] = idx;
        }
    }

    const auto& edge_glyphs = cache_->get_edge_glyphs();
    prepared_edge_indices_.reserve(edge_glyphs.size());
    for (uint32_t cp : edge_glyphs) {
        if (cp < 128u && ascii_prepared_idx_[cp] >= 0) {
            prepared_edge_indices_.push_back(ascii_prepared_idx_[cp]);
            continue;
        }
        for (size_t i = 0; i < prepared_all_.size(); ++i) {
            if (prepared_all_[i].codepoint == cp) {
                prepared_edge_indices_.push_back(static_cast<int>(i));
                break;
            }
        }
    }
}

const CharSelector::PreparedGlyph* CharSelector::find_prepared(uint32_t codepoint) const {
    if (codepoint == 0) return nullptr;
    if (codepoint < 128u) {
        const int idx = ascii_prepared_idx_[codepoint];
        return idx >= 0 ? &prepared_all_[static_cast<size_t>(idx)] : nullptr;
    }
    for (const auto& pg : prepared_all_) {
        if (pg.codepoint == codepoint) return &pg;
    }
    return nullptr;
}

float CharSelector::transition_cost_prepared(const PreparedGlyph* from_g, const PreparedGlyph& to_g) const {
    if (!from_g) return 0.0f;
    if (from_g->codepoint == to_g.codepoint) return 0.0f;
    const float brightness_diff = std::abs(from_g->brightness - to_g.brightness);
    float orientation_diff = 0.0f;
    if (from_g->ori_raw_bins > 0 && to_g.ori_raw_bins > 0) {
        if (from_g->ori_raw_bins != to_g.ori_raw_bins) {
            orientation_diff = 1.0f;
        } else {
            float dot = 0.0f;
            for (int i = 0; i < from_g->ori_raw_bins; ++i) {
                dot += from_g->ori_raw[static_cast<size_t>(i)] * to_g.ori_raw[static_cast<size_t>(i)];
            }
            const float denom = std::sqrt(from_g->ori_raw_norm_sq * to_g.ori_raw_norm_sq);
            orientation_diff = (denom < 0.001f) ? 1.0f : (1.0f - dot / denom);
        }
    }
    return config_.transition_penalty * (0.3f + 0.5f * brightness_diff + 0.2f * orientation_diff);
}

float CharSelector::compute_loss(const CellStats& cell, const GlyphStats& glyph) const {
    float norm = config_.loss_weights.normalize();
    if (norm < 0.001f) norm = 1.0f;
    
    float brightness_err = std::abs(cell.mean_luminance - glyph.brightness);
    
    float orientation_err = 0.0f;
    if (config_.use_orientation_matching && !glyph.orientation_hist.empty()) {
        int bins = std::min(static_cast<int>(glyph.orientation_hist.size()), 8);
        float dot = 0.0f;
        float norm_cell = 0.0f;
        float norm_glyph = 0.0f;
        const int folded_bins = bins >= 2 ? bins / 2 : bins;
        for (int i = 0; i < folded_bins; ++i) {
            float cv = cell.orientation_histogram[i];
            float gv = glyph.orientation_hist[i];
            if (i + folded_bins < bins) {
                cv += cell.orientation_histogram[i + folded_bins];
                gv += glyph.orientation_hist[i + folded_bins];
            }
            dot += cv * gv;
            norm_cell += cv * cv;
            norm_glyph += gv * gv;
        }
        float denom = std::sqrt(norm_cell * norm_glyph);
        if (denom > 1e-6f) {
            float similarity = std::clamp(dot / denom, -1.0f, 1.0f);
            orientation_err = 1.0f - similarity;
        } else {
            orientation_err = 1.0f;
        }
    }
    
    float contrast_err = std::abs(std::sqrt(cell.luminance_variance) - glyph.contrast);
    float frequency_err = 0.0f;
    if (config_.enable_frequency_matching && !glyph.frequency_signature.empty()) {
        int bins = std::min(static_cast<int>(glyph.frequency_signature.size()), 8);
        for (int i = 0; i < bins; ++i) {
            float d = cell.frequency_signature[i] - glyph.frequency_signature[i];
            frequency_err += d * d;
        }
        frequency_err = std::sqrt(frequency_err / std::max(1, bins));
    }

    float texture_err = 0.0f;
    if (config_.enable_texture_matching && !glyph.texture_signature.empty()) {
        int bins = std::min(static_cast<int>(glyph.texture_signature.size()), 8);
        for (int i = 0; i < bins; ++i) {
            float d = cell.texture_signature[i] - glyph.texture_signature[i];
            texture_err += d * d;
        }
        texture_err = std::sqrt(texture_err / std::max(1, bins));
    }
    
    float loss = (config_.loss_weights.brightness * brightness_err +
                  config_.loss_weights.orientation * orientation_err +
                  config_.loss_weights.contrast * contrast_err +
                  config_.loss_weights.frequency * frequency_err +
                  config_.loss_weights.texture * texture_err) / norm;
    
    return loss;
}

float CharSelector::compute_loss_for_glyph(const CellStats& cell, uint32_t glyph) const {
    if (!cache_ || glyph == 0) return 1.0f;
    if (config_.use_brightness_ramp) {
        const auto& sorted = cache_->get_by_brightness();
        if (sorted.empty()) return 1.0f;
        const auto it = std::find(sorted.begin(), sorted.end(), glyph);
        if (it == sorted.end()) return 1.0f;
        const size_t idx = static_cast<size_t>(it - sorted.begin());
        const size_t max_idx = sorted.size() - 1;
        const float rank_norm = max_idx > 0
            ? static_cast<float>(idx) / static_cast<float>(max_idx)
            : 0.0f;
        const float t = perceptual_ramp_position(cell.mean_luminance, config_.invert_brightness);
        return std::abs(t - rank_norm);
    }
    if (config_.use_unified_loss) {
        if (const PreparedGlyph* pg = find_prepared(glyph)) {
            float eff_lum = cell.mean_luminance;
            if (config_.invert_brightness) {
                const float clamped = std::isfinite(eff_lum) ? std::clamp(eff_lum, 0.0f, 1.0f) : 0.0f;
                eff_lum = 1.0f - clamped;
            }
            float norm = config_.loss_weights.normalize();
            if (norm < 0.001f) norm = 1.0f;
            const float bright_err = std::abs(eff_lum - pg->brightness);
            float ori_err = 0.0f;
            if (config_.use_orientation_matching && pg->ori_folded_bins > 0) {
                float dot = 0.0f;
                float norm_cell = 0.0f;
                const int fb = pg->ori_folded_bins;
                const int rb = pg->ori_raw_bins;
                for (int i = 0; i < fb; ++i) {
                    float cv = cell.orientation_histogram[i];
                    if (i + fb < rb) cv += cell.orientation_histogram[i + fb];
                    dot += cv * pg->ori_folded[static_cast<size_t>(i)];
                    norm_cell += cv * cv;
                }
                const float denom = std::sqrt(norm_cell * pg->ori_folded_norm_sq);
                ori_err = (denom > 1e-6f) ? (1.0f - std::clamp(dot / denom, -1.0f, 1.0f)) : 1.0f;
            }
            const float contrast_err = std::abs(std::sqrt(cell.luminance_variance) - pg->contrast);
            float freq_err = 0.0f;
            if (config_.enable_frequency_matching && pg->freq_bins > 0) {
                float acc = 0.0f;
                for (int i = 0; i < pg->freq_bins; ++i) {
                    const float d = cell.frequency_signature[i] - pg->freq[static_cast<size_t>(i)];
                    acc += d * d;
                }
                freq_err = std::sqrt(acc / static_cast<float>(pg->freq_bins));
            }
            float tex_err = 0.0f;
            if (config_.enable_texture_matching && pg->tex_bins > 0) {
                float acc = 0.0f;
                for (int i = 0; i < pg->tex_bins; ++i) {
                    const float d = cell.texture_signature[i] - pg->tex[static_cast<size_t>(i)];
                    acc += d * d;
                }
                tex_err = std::sqrt(acc / static_cast<float>(pg->tex_bins));
            }
            return (config_.loss_weights.brightness * bright_err +
                    config_.loss_weights.orientation * ori_err +
                    config_.loss_weights.contrast * contrast_err +
                    config_.loss_weights.frequency * freq_err +
                    config_.loss_weights.texture * tex_err) / norm;
        }
    }
    const auto* stats = cache_->get_stats(glyph);
    if (!stats) return 1.0f;
    CellStats effective_cell = cell;
    if (config_.invert_brightness) {
        const float clamped = std::isfinite(effective_cell.mean_luminance)
            ? std::clamp(effective_cell.mean_luminance, 0.0f, 1.0f)
            : 0.0f;
        effective_cell.mean_luminance = 1.0f - clamped;
    }
    if (config_.use_unified_loss) return compute_loss(effective_cell, *stats);
    if (effective_cell.is_edge_cell && config_.use_simple_orientation) {
        return glyph == select_edge_simple(effective_cell.cell_orientation).codepoint ? 0.0f : 1.0f;
    }
    if (effective_cell.is_edge_cell && config_.use_orientation_matching && !cache_->get_edge_glyphs().empty()) {
        return 1.0f - stats->orientation_similarity(
            compute_orientation_hist(effective_cell.cell_orientation, config_.orientation_bins));
    }
    return std::abs(effective_cell.mean_luminance - stats->brightness);
}

float CharSelector::compute_transition_cost(uint32_t from_glyph, uint32_t to_glyph) const {
    if (from_glyph == 0 || to_glyph == 0) return 0.0f;
    if (from_glyph == to_glyph) return 0.0f;
    
    if (!cache_) return config_.transition_penalty;

    if (const PreparedGlyph* from_p = find_prepared(from_glyph)) {
        if (const PreparedGlyph* to_p = find_prepared(to_glyph)) {
            return transition_cost_prepared(from_p, *to_p);
        }
    }
    
    auto* from_stats = cache_->get_stats(from_glyph);
    auto* to_stats = cache_->get_stats(to_glyph);
    
    if (!from_stats || !to_stats) return config_.transition_penalty;
    
    float brightness_diff = std::abs(from_stats->brightness - to_stats->brightness);
    
    float orientation_diff = 0.0f;
    if (!from_stats->orientation_hist.empty() && !to_stats->orientation_hist.empty()) {
        orientation_diff = orientation_hist_distance(from_stats->orientation_hist, to_stats->orientation_hist);
    }
    
    float cost = config_.transition_penalty * (0.3f + 0.5f * brightness_diff + 0.2f * orientation_diff);
    
    return cost;
}

float CharSelector::orientation_hist_distance(const std::vector<float>& a, const std::vector<float>& b) const {
    if (a.size() != b.size()) return 1.0f;
    
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    float denom = std::sqrt(norm_a * norm_b);
    if (denom < 0.001f) return 1.0f;
    
    float similarity = dot / denom;
    return 1.0f - similarity;
}

CharSelector::Selection CharSelector::select_unified(const CellStats& stats, uint32_t prev_glyph) {
    if (!cache_) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};
    if (prepared_all_.empty()) {
        rebuild_prepared_table();
        if (prepared_all_.empty()) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};
    }

    uint32_t best_glyph = static_cast<uint32_t>(' ');
    float best_total_loss = 1e10f;
    float best_data_loss = 1.0f;
    const int adaptive = std::clamp(stats.adaptive_level, 0, 3);
    float norm = config_.loss_weights.normalize();
    if (norm < 0.001f) norm = 1.0f;
    const float inv_norm = 1.0f / norm;
    const float w_bright = config_.loss_weights.brightness;
    const float w_ori = config_.loss_weights.orientation;
    const float w_contrast = config_.loss_weights.contrast;
    const float w_freq = config_.loss_weights.frequency;
    const float w_tex = config_.loss_weights.texture;
    const float cell_contrast = std::sqrt(std::max(stats.luminance_variance, 0.0f));
    const float cell_contrast_raw = std::sqrt(stats.luminance_variance);
    const bool safe_prune =
        w_bright >= 0.0f && w_contrast >= 0.0f && w_ori >= 0.0f && w_freq >= 0.0f && w_tex >= 0.0f;
    const bool use_ori = config_.use_orientation_matching;
    const bool use_freq = config_.enable_frequency_matching;
    const bool use_tex = config_.enable_texture_matching;

    // Precompute cell's 4-bin folded orientation histogram and norm once per cell.
    std::array<float, 4> cell_ori4{};
    float cell_ori4_sq = 0.0f;
    if (use_ori) {
        for (int i = 0; i < 4; ++i) {
            const float cv = stats.orientation_histogram[i] + stats.orientation_histogram[i + 4];
            cell_ori4[static_cast<size_t>(i)] = cv;
            cell_ori4_sq += cv * cv;
        }
    }

    const PreparedGlyph* prev_prepared = (prev_glyph != 0) ? find_prepared(prev_glyph) : nullptr;
    const bool prev_is_unknown = (prev_glyph != 0) && (prev_prepared == nullptr);

    auto eval_candidate = [&](const PreparedGlyph& g, float complexity_penalty) {
        const float transition_cost = prev_is_unknown
            ? compute_transition_cost(prev_glyph, g.codepoint)
            : transition_cost_prepared(prev_prepared, g);

        const float bright_err = std::abs(stats.mean_luminance - g.brightness);
        const float contrast_lb_err = std::abs(cell_contrast - g.contrast);
        if (safe_prune) {
            const float lb = (w_bright * bright_err + w_contrast * contrast_lb_err) * inv_norm +
                             transition_cost + complexity_penalty;
            if (lb >= best_total_loss) return;
        }

        float ori_err = 0.0f;
        if (use_ori && g.ori_folded_bins > 0) {
            if (g.ori_folded_bins == 4 && g.ori_raw_bins == 8) {
                const float dot =
                    cell_ori4[0] * g.ori_folded[0] +
                    cell_ori4[1] * g.ori_folded[1] +
                    cell_ori4[2] * g.ori_folded[2] +
                    cell_ori4[3] * g.ori_folded[3];
                const float denom = std::sqrt(cell_ori4_sq * g.ori_folded_norm_sq);
                if (denom > 1e-6f) {
                    ori_err = 1.0f - std::clamp(dot / denom, -1.0f, 1.0f);
                } else {
                    ori_err = 1.0f;
                }
            } else {
                float dot = 0.0f;
                float norm_cell = 0.0f;
                const int fb = g.ori_folded_bins;
                const int rb = g.ori_raw_bins;
                for (int i = 0; i < fb; ++i) {
                    float cv = stats.orientation_histogram[i];
                    if (i + fb < rb) cv += stats.orientation_histogram[i + fb];
                    dot += cv * g.ori_folded[static_cast<size_t>(i)];
                    norm_cell += cv * cv;
                }
                const float denom = std::sqrt(norm_cell * g.ori_folded_norm_sq);
                ori_err = (denom > 1e-6f) ? (1.0f - std::clamp(dot / denom, -1.0f, 1.0f)) : 1.0f;
            }
        }

        float freq_err = 0.0f;
        if (use_freq && g.freq_bins > 0) {
            float acc = 0.0f;
            for (int i = 0; i < g.freq_bins; ++i) {
                const float d = stats.frequency_signature[i] - g.freq[static_cast<size_t>(i)];
                acc += d * d;
            }
            freq_err = std::sqrt(acc / static_cast<float>(g.freq_bins));
        }

        float tex_err = 0.0f;
        if (use_tex && g.tex_bins > 0) {
            float acc = 0.0f;
            for (int i = 0; i < g.tex_bins; ++i) {
                const float d = stats.texture_signature[i] - g.tex[static_cast<size_t>(i)];
                acc += d * d;
            }
            tex_err = std::sqrt(acc / static_cast<float>(g.tex_bins));
        }

        const float contrast_err = std::abs(cell_contrast_raw - g.contrast);
        const float data_loss =
            (w_bright * bright_err +
             w_ori * ori_err +
             w_contrast * contrast_err +
             w_freq * freq_err +
             w_tex * tex_err) * inv_norm +
            complexity_penalty;
        const float total_loss = data_loss + transition_cost;
        if (total_loss < best_total_loss) {
            best_total_loss = total_loss;
            best_glyph = g.codepoint;
            best_data_loss = data_loss;
        }
    };

    if (stats.is_edge_cell) {
        for (int idx : prepared_edge_indices_) {
            eval_candidate(prepared_all_[static_cast<size_t>(idx)], 0.0f);
        }
    }

    const bool apply_flat_penalty = (adaptive == 0 && !stats.is_edge_cell);
    // When brightness pruning is valid, search outward from the closest brightness glyph
    // so early tight bounds prune 75-90% of the candidate list without changing the optimum.
    if (safe_prune && w_bright > 0.0f && !prepared_all_.empty()) {
        int best_order = -1;
        auto eval_ordered = [&](int order, const PreparedGlyph& g, float complexity_penalty) {
            const float transition_cost = prev_is_unknown
                ? compute_transition_cost(prev_glyph, g.codepoint)
                : transition_cost_prepared(prev_prepared, g);

            const float bright_err = std::abs(stats.mean_luminance - g.brightness);
            const float contrast_lb_err = std::abs(cell_contrast - g.contrast);
            const float lb = (w_bright * bright_err + w_contrast * contrast_lb_err) * inv_norm +
                             transition_cost + complexity_penalty;
            if (lb > best_total_loss || (lb == best_total_loss && best_order >= 0 && order >= best_order)) {
                return;
            }

            float ori_err = 0.0f;
            if (use_ori && g.ori_folded_bins > 0) {
                if (g.ori_folded_bins == 4 && g.ori_raw_bins == 8) {
                    const float dot =
                        cell_ori4[0] * g.ori_folded[0] +
                        cell_ori4[1] * g.ori_folded[1] +
                        cell_ori4[2] * g.ori_folded[2] +
                        cell_ori4[3] * g.ori_folded[3];
                    const float denom = std::sqrt(cell_ori4_sq * g.ori_folded_norm_sq);
                    ori_err = (denom > 1e-6f) ? (1.0f - std::clamp(dot / denom, -1.0f, 1.0f)) : 1.0f;
                } else {
                    float dot = 0.0f;
                    float norm_cell = 0.0f;
                    const int fb = g.ori_folded_bins;
                    const int rb = g.ori_raw_bins;
                    for (int i = 0; i < fb; ++i) {
                        float cv = stats.orientation_histogram[i];
                        if (i + fb < rb) cv += stats.orientation_histogram[i + fb];
                        dot += cv * g.ori_folded[static_cast<size_t>(i)];
                        norm_cell += cv * cv;
                    }
                    const float denom = std::sqrt(norm_cell * g.ori_folded_norm_sq);
                    ori_err = (denom > 1e-6f) ? (1.0f - std::clamp(dot / denom, -1.0f, 1.0f)) : 1.0f;
                }
            }

            float freq_err = 0.0f;
            if (use_freq && g.freq_bins > 0) {
                float acc = 0.0f;
                for (int i = 0; i < g.freq_bins; ++i) {
                    const float d = stats.frequency_signature[i] - g.freq[static_cast<size_t>(i)];
                    acc += d * d;
                }
                freq_err = std::sqrt(acc / static_cast<float>(g.freq_bins));
            }

            float tex_err = 0.0f;
            if (use_tex && g.tex_bins > 0) {
                float acc = 0.0f;
                for (int i = 0; i < g.tex_bins; ++i) {
                    const float d = stats.texture_signature[i] - g.tex[static_cast<size_t>(i)];
                    acc += d * d;
                }
                tex_err = std::sqrt(acc / static_cast<float>(g.tex_bins));
            }

            const float contrast_err = std::abs(cell_contrast_raw - g.contrast);
            const float data_loss =
                (w_bright * bright_err +
                 w_ori * ori_err +
                 w_contrast * contrast_err +
                 w_freq * freq_err +
                 w_tex * tex_err) * inv_norm +
                complexity_penalty;
            const float total_loss = data_loss + transition_cost;
            if (total_loss < best_total_loss ||
                (total_loss == best_total_loss && (best_order < 0 || order < best_order))) {
                best_total_loss = total_loss;
                best_glyph = g.codepoint;
                best_data_loss = data_loss;
                best_order = order;
            }
        };

        // Always evaluate prev_glyph first if present so temporal stickiness sets a tight bound early.
        if (prev_prepared && !(stats.is_edge_cell && prev_prepared->is_good_edge)) {
            const int prev_idx = static_cast<int>(prev_prepared - prepared_all_.data());
            const float penalty = (apply_flat_penalty && prev_prepared->contrast > 0.35f)
                ? (0.05f * (prev_prepared->contrast - 0.35f)) : 0.0f;
            eval_ordered(prev_idx, *prev_prepared, penalty);
        }

        const int n = static_cast<int>(prepared_all_.size());
        const auto it = std::lower_bound(
            prepared_all_.begin(), prepared_all_.end(), stats.mean_luminance,
            [](const PreparedGlyph& g, float lum) { return g.brightness < lum; });
        int right = static_cast<int>(it - prepared_all_.begin());
        int left = right - 1;
        const float bright_scale = w_bright * inv_norm;

        while (left >= 0 || right < n) {
            if (right < n) {
                const auto& g = prepared_all_[static_cast<size_t>(right)];
                const float br_lb = bright_scale * (g.brightness - stats.mean_luminance);
                if (br_lb > best_total_loss) {
                    right = n;  // All further right glyphs have even larger brightness error.
                } else {
                    if (!(stats.is_edge_cell && g.is_good_edge)) {
                        const float penalty = (apply_flat_penalty && g.contrast > 0.35f)
                            ? (0.05f * (g.contrast - 0.35f)) : 0.0f;
                        eval_ordered(right, g, penalty);
                    }
                    ++right;
                }
            }
            if (left >= 0) {
                const auto& g = prepared_all_[static_cast<size_t>(left)];
                const float br_lb = bright_scale * (stats.mean_luminance - g.brightness);
                if (br_lb > best_total_loss) {
                    left = -1;  // All further left glyphs have even larger brightness error.
                } else {
                    if (!(stats.is_edge_cell && g.is_good_edge)) {
                        const float penalty = (apply_flat_penalty && g.contrast > 0.35f)
                            ? (0.05f * (g.contrast - 0.35f)) : 0.0f;
                        eval_ordered(left, g, penalty);
                    }
                    --left;
                }
            }
        }
    } else {
        for (const auto& g : prepared_all_) {
            if (stats.is_edge_cell && g.is_good_edge) continue;
            const float complexity_penalty =
                (apply_flat_penalty && g.contrast > 0.35f) ? (0.05f * (g.contrast - 0.35f)) : 0.0f;
            eval_candidate(g, complexity_penalty);
        }
    }

    const float score = 1.0f - std::min(best_data_loss, 1.0f);
    return {best_glyph, score, best_data_loss};
}

CharSelector::Selection CharSelector::select_ramp(float linear_luminance) const {
    if (!cache_) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};

    const auto& sorted = cache_->get_by_brightness();
    if (sorted.empty()) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};

    const float t = perceptual_ramp_position(linear_luminance, config_.invert_brightness);
    const size_t max_idx = sorted.size() - 1;
    const size_t idx = std::min(
        static_cast<size_t>(std::lround(t * static_cast<float>(max_idx))),
        max_idx);
    const float rank_norm = max_idx > 0
        ? static_cast<float>(idx) / static_cast<float>(max_idx)
        : 0.0f;
    const float loss = std::abs(t - rank_norm);
    const float score = 1.0f - std::min(loss, 1.0f);
    return {sorted[idx], score, loss};
}

CharSelector::Selection CharSelector::select(const CellStats& stats, const TemporalSmoother& smoother, int idx) {
    if (config_.use_brightness_ramp) {
        return select_ramp(stats.mean_luminance);
    }

    CellStats effective_stats = stats;
    if (config_.invert_brightness) {
        const float clamped = std::isfinite(effective_stats.mean_luminance)
            ? std::clamp(effective_stats.mean_luminance, 0.0f, 1.0f)
            : 0.0f;
        effective_stats.mean_luminance = 1.0f - clamped;
    }

    if (config_.use_unified_loss) {
        uint32_t prev_glyph = 0;
        if (idx >= 0 && static_cast<size_t>(idx) < smoother.frame_state().size()) {
            prev_glyph = smoother.reference_glyph(idx);
        }
        return select_unified(effective_stats, prev_glyph);
    }
    
    if (effective_stats.is_edge_cell) {
        if (config_.use_simple_orientation) {
            return select_edge_simple(effective_stats.cell_orientation);
        } else if (config_.use_orientation_matching && cache_ && !cache_->get_edge_glyphs().empty()) {
            return select_edge(effective_stats.cell_orientation);
        }
    }
    return select_fill(effective_stats.mean_luminance);
}

CharSelector::Selection CharSelector::select_fill(float luminance) {
    if (!cache_) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};
    
    const auto& sorted = cache_->get_by_brightness();
    if (sorted.empty()) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};
    
    auto best = std::lower_bound(sorted.begin(), sorted.end(), luminance,
        [this](uint32_t cp, float lum) {
            auto* s = cache_->get_stats(cp);
            return s && s->brightness < lum;
        });
    
    if (best == sorted.end()) best = sorted.end() - 1;
    if (best != sorted.begin()) {
        auto prev = best - 1;
        auto* s_prev = cache_->get_stats(*prev);
        auto* s_best = cache_->get_stats(*best);
        if (s_prev && s_best) {
            if (std::abs(s_prev->brightness - luminance) < std::abs(s_best->brightness - luminance)) {
                best = prev;
            }
        }
    }
    
    auto* glyph_stats = cache_->get_stats(*best);
    float score = glyph_stats ? 1.0f - std::abs(glyph_stats->brightness - luminance) : 0.0f;
    float loss = glyph_stats ? std::abs(glyph_stats->brightness - luminance) : 1.0f;
    
    return {*best, score, loss};
}

CharSelector::Selection CharSelector::select_edge(float orientation) {
    if (!cache_) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};
    
    const auto& edge_glyphs = cache_->get_edge_glyphs();
    if (edge_glyphs.empty()) {
        return select_fill(0.5f);
    }
    
    auto cell_hist = compute_orientation_hist(orientation, config_.orientation_bins);
    
    uint32_t best_glyph = edge_glyphs[0];
    float best_sim = -1.0f;
    
    for (uint32_t cp : edge_glyphs) {
        auto* stats = cache_->get_stats(cp);
        if (!stats) continue;
        
        float sim = stats->orientation_similarity(cell_hist);
        if (sim > best_sim) {
            best_sim = sim;
            best_glyph = cp;
        }
    }
    
    return {best_glyph, best_sim, 1.0f - best_sim};
}

CharSelector::Selection CharSelector::select_edge_simple(float orientation) const {
    static const uint32_t orientation_chars[] = {
        static_cast<uint32_t>('-'),
        static_cast<uint32_t>('/'),
        static_cast<uint32_t>('|'),
        static_cast<uint32_t>('\\'),
        static_cast<uint32_t>('-'),
        static_cast<uint32_t>('/'),
        static_cast<uint32_t>('|'),
        static_cast<uint32_t>('\\')
    };
    constexpr float kPi = 3.14159265358979323846f;
    
    if (!std::isfinite(orientation)) return {static_cast<uint32_t>(' '), 0.0f, 1.0f};
    const float tangent = std::fmod(orientation, 2.0f * kPi) + 0.5f * kPi;
    int bin = static_cast<int>(std::lround(tangent / (0.25f * kPi))) % 8;
    if (bin < 0) bin += 8;
    
    return {orientation_chars[bin], 1.0f, 0.0f};
}

std::vector<float> CharSelector::compute_orientation_hist(float orientation, int bins) const {
    std::vector<float> hist(bins, 0.0f);
    constexpr float kPi = 3.14159265358979323846f;
    
    float normalized = (orientation + kPi) / (2.0f * kPi);
    int bin = static_cast<int>(normalized * bins) % bins;
    hist[bin] = 1.0f;
    
    int prev_bin = (bin - 1 + bins) % bins;
    int next_bin = (bin + 1) % bins;
    hist[prev_bin] = 0.5f;
    hist[next_bin] = 0.5f;
    
    float sum = 0.0f;
    for (float v : hist) sum += v;
    for (float& v : hist) v /= sum;
    
    return hist;
}

}
