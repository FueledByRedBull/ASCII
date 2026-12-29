#pragma once

#include "mapping/color_mapper.hpp"
#include "render/terminal_renderer.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ascii {

enum class OutputKind {
    Terminal,
    TextFrames,
    EncodedVideo,
    StillImage,
    Unsupported
};

bool ends_with_ci(const std::string& value, const std::string& suffix);
bool ends_with_txt(const std::string& path);
bool is_still_output_path(const std::string& path);
bool is_video_output_path(const std::string& path);
OutputKind classify_output_target(const std::string& path);

std::string text_frame_path(const std::string& output_target, uint32_t frame_index, bool single_frame);
std::string codepoint_to_utf8(uint32_t cp);
std::string unique_temp_nonce();
std::string make_temp_path(const std::string& target, bool preserve_extension = false);

bool replace_output_file(const std::string& temporary, const std::string& target);
bool write_ascii_to_file(const std::string& path, const std::vector<ASCIICell>& cells, int cols, int rows);

bool same_local_path(const std::string& first, const std::string& second);
bool validate_output_destination(const std::string& path);

// Total characters for a cols x rows ASCII grid wrapped in a Discord triple-backtick code block.
// Payload = rows * cols + (rows - 1); wrapper = "```\n" (4) + "\n```" (4) = 8 => rows*(cols+1)+7.
constexpr int kDiscordMaxMessageChars = 2000;
constexpr int kDiscordCodeblockOverhead = 8;
constexpr int kDiscordDefaultPayloadBudget = 1990;

int discord_codeblock_char_count(int cols, int rows);
void fit_discord_grid(int src_w, int src_h, float char_aspect,
                      int max_cols, int max_rows,
                      int& out_cols, int& out_rows,
                      int payload_budget = kDiscordDefaultPayloadBudget);

int inspect_replay(const std::string& path);
int play_replay(const std::string& path, const std::string& output_target, ColorMode color_mode);

}  // namespace ascii
