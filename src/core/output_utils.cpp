#include "core/output_utils.hpp"

#include "cli/console_input.hpp"
#include "core/replay.hpp"
#include "terminal/terminal.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace ascii {

namespace {

std::atomic<uint64_t> g_temp_counter{0};

uint64_t current_process_id() {
#ifdef _WIN32
    return static_cast<uint64_t>(GetCurrentProcessId());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

}  // namespace

bool ends_with_ci(const std::string& value, const std::string& suffix) {
    if (suffix.size() > value.size()) {
        return false;
    }
    const size_t offset = value.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(value[offset + i]);
        const unsigned char b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

bool ends_with_txt(const std::string& path) {
    return ends_with_ci(path, ".txt");
}

bool is_still_output_path(const std::string& path) {
    return ends_with_ci(path, ".png") ||
           ends_with_ci(path, ".jpg") ||
           ends_with_ci(path, ".jpeg") ||
           ends_with_ci(path, ".bmp");
}

bool is_video_output_path(const std::string& path) {
    return ends_with_ci(path, ".mp4") ||
           ends_with_ci(path, ".m4v") ||
           ends_with_ci(path, ".mov") ||
           ends_with_ci(path, ".mkv") ||
           ends_with_ci(path, ".avi") ||
           ends_with_ci(path, ".webm") ||
           ends_with_ci(path, ".gif");
}

OutputKind classify_output_target(const std::string& path) {
    if (path.empty()) {
        return OutputKind::Terminal;
    }
    if (ends_with_txt(path)) {
        return OutputKind::TextFrames;
    }
    if (is_still_output_path(path)) {
        return OutputKind::StillImage;
    }
    if (is_video_output_path(path)) {
        return OutputKind::EncodedVideo;
    }
    return OutputKind::Unsupported;
}

std::string text_frame_path(const std::string& output_target, uint32_t frame_index, bool single_frame) {
    if (single_frame) {
        return output_target;
    }
    const size_t dot = output_target.rfind('.');
    if (dot != std::string::npos) {
        return output_target.substr(0, dot) + "_" + std::to_string(frame_index) + ".txt";
    }
    return output_target + "_" + std::to_string(frame_index) + ".txt";
}

std::string codepoint_to_utf8(uint32_t cp) {
    std::string result;
    if (cp < 0x80) {
        result += static_cast<char>(cp);
    } else if (cp < 0x800) {
        result += static_cast<char>(0xC0 | (cp >> 6));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        result += static_cast<char>(0xE0 | (cp >> 12));
        result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        result += static_cast<char>(0xF0 | (cp >> 18));
        result += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return result;
}

std::string unique_temp_nonce() {
    const uint64_t pid = current_process_id();
    const uint64_t seq = g_temp_counter.fetch_add(1, std::memory_order_relaxed);
    const auto ts = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    return std::to_string(pid) + "-" + std::to_string(seq) + "-" + std::to_string(ts);
}

std::string make_temp_path(const std::string& target, bool preserve_extension) {
    const std::string nonce = unique_temp_nonce();
    if (!preserve_extension) {
        return target + ".tmp-" + nonce;
    }
    const std::filesystem::path p(target);
    return (p.parent_path() / (p.stem().string() + ".tmp-" + nonce + p.extension().string())).string();
}

bool replace_output_file(const std::string& temporary, const std::string& target) {
#ifdef _WIN32
    return MoveFileExA(temporary.c_str(), target.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(temporary.c_str(), target.c_str()) == 0;
#endif
}

bool write_ascii_to_file(const std::string& path, const std::vector<ASCIICell>& cells, int cols, int rows) {
    const std::string temporary = make_temp_path(path, false);
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const int idx = y * cols + x;
            if (idx < static_cast<int>(cells.size())) {
                out << codepoint_to_utf8(cells[idx].codepoint);
            }
        }
        out << '\n';
    }
    out.flush();
    const bool written = out.good();
    out.close();
    if (!written || !out) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        return false;
    }
    if (!replace_output_file(temporary, path)) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        return false;
    }
    return true;
}

bool same_local_path(const std::string& first, const std::string& second) {
    if (first.empty() || second.empty()) return false;
    std::error_code error;
    if (std::filesystem::equivalent(first, second, error)) return true;
    error.clear();
    const auto a = std::filesystem::weakly_canonical(first, error);
    if (error) return false;
    const auto b = std::filesystem::weakly_canonical(second, error);
    if (error) return false;
#ifdef _WIN32
    return _wcsicmp(a.c_str(), b.c_str()) == 0;
#else
    return a == b;
#endif
}

bool validate_output_destination(const std::string& path) {
    std::error_code error;
    if (!path.empty() && std::filesystem::is_directory(path, error)) {
        std::cerr << "Error: Output destination is a directory: " << path << "\n";
        return false;
    }
    return true;
}

int inspect_replay(const std::string& path) {
    ReplayReader reader;
    if (!reader.open(path)) {
        std::cerr << "Error: Failed to open replay: " << path << "\n";
        return 1;
    }

    const auto& header = reader.header();
    const double duration = header.fps > 0
        ? static_cast<double>(header.frame_count) / static_cast<double>(header.fps)
        : 0.0;
    std::cout << "Replay: " << path << "\n";
    std::cout << "version: " << header.version << "\n";
    std::cout << "grid: " << header.cols << "x" << header.rows << "\n";
    std::cout << "fps: " << header.fps << "\n";
    std::cout << "frames: " << header.frame_count << "\n";
    std::cout << "indexed_frames: " << reader.indexed_frame_count() << "\n";
    std::cout << "duration_seconds: " << duration << "\n";
    std::cout << "config_hash: " << reader.config_hash() << "\n";
    return 0;
}

int play_replay(const std::string& path, const std::string& output_target, ColorMode color_mode) {
    if (!validate_output_destination(output_target)) return 1;
    if (same_local_path(path, output_target)) {
        std::cerr << "Error: Input and output paths must be distinct\n";
        return 1;
    }
    ReplayReader reader;
    if (!reader.open(path)) {
        std::cerr << "Error: Failed to open replay: " << path << "\n";
        return 1;
    }

    const bool export_text = !output_target.empty() && ends_with_txt(output_target);
    if (!output_target.empty() && !export_text) {
        std::cerr << "Error: Replay playback currently supports terminal output or .txt export only\n";
        return 1;
    }

    std::vector<ASCIICell> cells;
    if (export_text) {
        reader.reset_decode_state();
        const bool single_frame = reader.frame_count() <= 1;
        for (uint32_t i = 0; i < reader.frame_count(); ++i) {
            if (!reader.read_frame(i, cells)) {
                std::cerr << "Error: Failed to read replay frame " << i << "\n";
                return 1;
            }
            const auto frame_path = text_frame_path(output_target, i, single_frame);
            if (same_local_path(path, frame_path)) {
                std::cerr << "Error: Input and output paths must be distinct\n";
                return 1;
            }
            if (!write_ascii_to_file(frame_path, cells, reader.cols(), reader.rows())) {
                std::cerr << "Error: Failed to write replay text frame " << i << "\n";
                return 1;
            }
        }
        std::cerr << "[REPLAY] exported " << reader.frame_count() << " text frame(s) to "
                  << output_target << "\n";
        return 0;
    }

    Terminal terminal;
    TerminalRenderer renderer(terminal, color_mode);
    renderer.set_grid_size(reader.cols(), reader.rows());

    const bool interactive = input::is_interactive();
    input::StdinGuard stdin_guard(interactive);
    if (interactive) {
        terminal.enter_alt_screen();
        terminal.hide_cursor();
        terminal.clear_screen();
    }

    const double fps = reader.header().fps > 0 ? static_cast<double>(reader.header().fps) : 30.0;
    const auto frame_duration = std::chrono::duration<double>(1.0 / fps);
    bool paused = false;
    int result = 0;
    reader.reset_decode_state();
    for (uint32_t i = 0; i < reader.frame_count();) {
        const auto start = std::chrono::high_resolution_clock::now();
        const int key = interactive ? input::read_key() : -1;
        if (key == 'q' || key == 27) {
            break;
        }
        if (key == ' ') {
            paused = !paused;
        }
        if (paused) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        if (!reader.read_frame(i, cells)) {
            std::cerr << "Error: Failed to read replay frame " << i << "\n";
            result = 1;
            break;
        }
        renderer.render(cells);
        terminal.flush();
        ++i;
        const auto elapsed = std::chrono::high_resolution_clock::now() - start;
        const auto remaining = frame_duration - elapsed;
        if (remaining > std::chrono::nanoseconds(0)) {
            std::this_thread::sleep_for(remaining);
        }
    }

    input::restore_stdin();
    terminal.show_cursor();
    terminal.exit_alt_screen();
    return result;
}

int discord_codeblock_char_count(int cols, int rows) {
    if (cols <= 0 || rows <= 0) return kDiscordCodeblockOverhead;
    return rows * (cols + 1) - 1 + kDiscordCodeblockOverhead;
}

void fit_discord_grid(int src_w, int src_h, float char_aspect,
                      int max_cols, int max_rows,
                      int& out_cols, int& out_rows,
                      int payload_budget) {
    const int budget = std::clamp(payload_budget, 16, kDiscordMaxMessageChars - kDiscordCodeblockOverhead);
    const int cap_cols = std::clamp(max_cols > 0 ? max_cols : 120, 1, 500);
    const int cap_rows = std::clamp(max_rows > 0 ? max_rows : 60, 1, 200);
    const double aspect = (src_w > 0 && src_h > 0)
        ? (static_cast<double>(src_w) / static_cast<double>(src_h))
        : (16.0 / 9.0);
    const double eff_char_aspect = (std::isfinite(char_aspect) && char_aspect > 0.1f)
        ? static_cast<double>(std::clamp(char_aspect, 0.5f, 4.0f))
        : 2.0;
    const double target_ratio = std::max(0.1, aspect * eff_char_aspect);

    int best_cols = 1;
    int best_rows = 1;
    double best_score = -1.0;

    for (int r = 1; r <= cap_rows; ++r) {
        const int c_budget = (budget + 1) / r - 1;
        if (c_budget < 1) break;
        const int c_lim = std::min(cap_cols, c_budget);
        const int c_ideal = static_cast<int>(std::lround(static_cast<double>(r) * target_ratio));
        const int c = std::clamp(c_ideal, 1, c_lim);
        const double ratio = static_cast<double>(c) / static_cast<double>(r);
        const double rel_err = std::abs(ratio - target_ratio) / target_ratio;
        const double area = static_cast<double>(c) * static_cast<double>(r);
        // Strongly prefer matching aspect ratio while maximizing detail inside the 2,000-char cap.
        const double score = area / (1.0 + 4.0 * rel_err * rel_err);
        if (score > best_score) {
            best_score = score;
            best_cols = c;
            best_rows = r;
        }
    }

    out_cols = best_cols;
    out_rows = best_rows;
}

}  // namespace ascii
