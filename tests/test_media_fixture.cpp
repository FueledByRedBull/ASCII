#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "../src/core/frame_source.hpp"
#include "../src/core/replay.hpp"
#include "../src/render/png_writer.hpp"
#include "../src/render/video_encoder.hpp"
#include <stb_image.h>

using namespace ascii;

namespace {

bool generate_video(const std::filesystem::path& path, int frame_count,
                    int width = 32, int height = 24, int fps = 12) {
    VideoEncoder::Config config;
    config.width = width;
    config.height = height;
    config.fps = fps;
    config.bitrate = width >= 1920 ? 4000000 : 300000;
    VideoEncoder encoder;
    if (!encoder.open(path.string(), config)) {
        std::cerr << encoder.last_error() << "\n";
        return false;
    }
    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        FrameBuffer frame(config.width, config.height);
        for (int y = 0; y < config.height; ++y) {
            for (int x = 0; x < config.width; ++x) {
                frame.set_pixel(x, y, Color(
                    static_cast<uint8_t>((x * 7 + frame_index * 31) % 256),
                    static_cast<uint8_t>((y * 11 + frame_index * 17) % 256),
                    static_cast<uint8_t>((x + y + frame_index * 47) % 256)));
            }
        }
        if (!encoder.write_frame(frame)) {
            std::cerr << encoder.last_error() << "\n";
            return false;
        }
    }
    return encoder.close();
}

bool verify_video(const std::filesystem::path& path, int expected_frames, double expected_fps) {
    VideoFileSource source;
    if (!source.open(path.string())) {
        std::cerr << "Failed to open video fixture: " << path << "\n";
        return false;
    }
    const double actual_fps = source.fps();
    // Short Matroska streams can expose the millisecond muxer time base as
    // 30.303 FPS instead of the nominal 30 FPS on some FFmpeg versions.
    if (std::abs(actual_fps - expected_fps) > 0.5) {
        std::cerr << "Unexpected frame rate: expected " << expected_fps
                  << ", got " << actual_fps << "\n";
        return false;
    }
    FrameBuffer frame;
    int count = 0;
    while (true) {
        const auto status = source.read_next(frame);
        if (status == FrameReadStatus::End) break;
        if (status != FrameReadStatus::Frame || frame.empty()) {
            std::cerr << "Video decode failed after " << count << " frames\n";
            return false;
        }
        ++count;
    }
    if (count != expected_frames) {
        std::cerr << "Unexpected frame count: expected " << expected_frames
                  << ", got " << count << "\n";
        return false;
    }
    return true;
}

bool verify_image(const std::filesystem::path& path) {
    ImageSource source;
    if (!source.open(path.string())) return false;
    FrameBuffer frame;
    return source.read_next(frame) == FrameReadStatus::Frame &&
           !frame.empty() && source.read_next(frame) == FrameReadStatus::End;
}

bool verify_image_size(const std::filesystem::path& path, int expected_width, int expected_height) {
    ImageSource source;
    if (!source.open(path.string())) {
        std::cerr << "Failed to open image: " << path << "\n";
        return false;
    }
    FrameBuffer frame;
    if (source.read_next(frame) != FrameReadStatus::Frame || frame.empty()) {
        std::cerr << "Failed to decode image: " << path << "\n";
        return false;
    }
    if (frame.width() != expected_width || frame.height() != expected_height) {
        std::cerr << "Unexpected image dimensions: expected " << expected_width << "x" << expected_height
                  << ", got " << frame.width() << "x" << frame.height() << "\n";
        return false;
    }
    return source.read_next(frame) == FrameReadStatus::End;
}

bool verify_png_atomic(const std::filesystem::path& base_path) {
    std::error_code ec;
    const auto dir = base_path.parent_path();

    // 1. Standalone RGB & RGBA round-trip including multi-block (>65535 raw bytes) and 1x1.
    for (const auto size : {Size{1, 1}, Size{200, 120}}) {
        for (bool include_alpha : {false, true}) {
            FrameBuffer original(size.width, size.height);
            for (int y = 0; y < size.height; ++y) {
                for (int x = 0; x < size.width; ++x) {
                    const uint8_t a = include_alpha
                        ? static_cast<uint8_t>((x * 5 + y * 13) % 256)
                        : 255u;
                    original.set_pixel(x, y, Color(
                        static_cast<uint8_t>((x * 7 + y * 3) % 256),
                        static_cast<uint8_t>((x * 11 + y * 5) % 256),
                        static_cast<uint8_t>((x * 17 + y * 19) % 256),
                        a));
                }
            }
            const auto out_path = base_path.string() + "." +
                std::to_string(size.width) + "x" + std::to_string(size.height) +
                (include_alpha ? ".rgba.png" : ".rgb.png");
            std::filesystem::remove(out_path, ec);
            std::string err;
            if (!write_png_file(out_path, original, include_alpha, &err)) {
                std::cerr << "write_png_file failed: " << err << "\n";
                return false;
            }
            if (include_alpha) {
                int rw = 0, rh = 0, rc = 0;
                stbi_uc* rgba = stbi_load(out_path.c_str(), &rw, &rh, &rc, 4);
                const bool ok = rgba && rw == size.width && rh == size.height && rc == 4 &&
                    std::equal(original.data(), original.data() + original.byte_size(), rgba);
                if (rgba) stbi_image_free(rgba);
                if (!ok) {
                    std::cerr << "RGBA PNG round-trip mismatch for " << out_path << "\n";
                    return false;
                }
            } else {
                ImageSource source;
                FrameBuffer decoded;
                if (!source.open(out_path) ||
                    source.read_next(decoded) != FrameReadStatus::Frame ||
                    decoded.size() != original.size() ||
                    !std::equal(original.data(), original.data() + original.byte_size(), decoded.data()) ||
                    source.read_next(decoded) != FrameReadStatus::End) {
                    std::cerr << "RGB PNG round-trip mismatch for " << out_path << "\n";
                    return false;
                }
            }
            std::filesystem::remove(out_path, ec);
        }
    }

    // 2. Unwritable path fails cleanly without empty/partial files.
    const auto bad_path = dir / "missing_png_dir" / "out.png";
    std::string err;
    if (write_png_file(bad_path.string(), FrameBuffer(4, 4, Color(1, 2, 3)), false, &err) || err.empty()) {
        std::cerr << "Expected write_png_file to fail on unwritable path\n";
        return false;
    }

    // 3. VideoEncoder .png geometry resize and atomic preservation on abort / empty frame / empty close.
    const auto sentinel_path = base_path;
    {
        std::ofstream output(sentinel_path, std::ios::binary | std::ios::trunc);
        output << "existing png";
    }
    const std::string before = [&]() {
        std::ifstream input(sentinel_path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input),
                           std::istreambuf_iterator<char>());
    }();

    VideoEncoder::Config cfg;
    cfg.width = 64;
    cfg.height = 48;
    cfg.fps = 12;
    {
        VideoEncoder encoder;
        if (!encoder.open(sentinel_path.string(), cfg) ||
            !encoder.is_open() ||
            !encoder.write_frame(FrameBuffer(17, 13, Color(12, 34, 56)))) {
            std::cerr << "VideoEncoder PNG write before abort failed: " << encoder.last_error() << "\n";
            return false;
        }
        // Destroy without close() -> must preserve existing destination.
    }
    {
        VideoEncoder encoder;
        if (!encoder.open(sentinel_path.string(), cfg) ||
            encoder.write_frame(FrameBuffer{}) ||
            encoder.close()) {
            std::cerr << "VideoEncoder PNG empty-frame failure did not fail cleanly\n";
            return false;
        }
    }
    {
        VideoEncoder encoder;
        if (!encoder.open(sentinel_path.string(), cfg) || encoder.close()) {
            std::cerr << "VideoEncoder PNG close without frames did not fail\n";
            return false;
        }
    }
    {
        std::ifstream input(sentinel_path, std::ios::binary);
        const std::string after{std::istreambuf_iterator<char>(input),
                                std::istreambuf_iterator<char>()};
        if (after != before) {
            std::cerr << "Failed/aborted PNG export modified existing destination\n";
            return false;
        }
    }
    // Check resized write succeeds and decodes at target geometry.
    {
        VideoEncoder encoder;
        if (!encoder.open(sentinel_path.string(), cfg) ||
            !encoder.write_frame(FrameBuffer(17, 13, Color(40, 120, 200))) ||
            !encoder.last_frame_was_written()) {
            std::cerr << "VideoEncoder PNG resized write failed: " << encoder.last_error() << "\n";
            return false;
        }
        // Second frame on still PNG should be ignored cleanly with last_frame_was_written()==false.
        if (!encoder.write_frame(FrameBuffer(17, 13, Color(200, 10, 10))) ||
            encoder.last_frame_was_written()) {
            std::cerr << "VideoEncoder PNG second frame was not skipped\n";
            return false;
        }
        if (!encoder.close()) {
            std::cerr << "VideoEncoder PNG close failed: " << encoder.last_error() << "\n";
            return false;
        }
    }
    if (!verify_image_size(sentinel_path, 64, 48)) {
        return false;
    }
    std::filesystem::remove(sentinel_path, ec);
    return true;
}

bool verify_webm_behavior(const std::filesystem::path& path) {
    std::error_code ec;
    const auto sentinel = std::string("existing webm");
    {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output << sentinel;
    }

    VideoEncoder::Config cfg;
    cfg.width = 16;
    cfg.height = 16;
    cfg.fps = 12;
    cfg.bitrate = 200000;
    VideoEncoder encoder;
    const bool opened = encoder.open(path.string(), cfg);
    if (opened) {
        for (int i = 0; i < 4; ++i) {
            FrameBuffer frame(cfg.width, cfg.height,
                Color(static_cast<uint8_t>(40 * i), 100, 180));
            if (!encoder.write_frame(frame)) {
                std::cerr << "WebM write failed: " << encoder.last_error() << "\n";
                return false;
            }
        }
        if (!encoder.close()) {
            std::cerr << "WebM close failed: " << encoder.last_error() << "\n";
            return false;
        }
        const bool ok = verify_video(path, 4, 12.0);
        std::cout << "[WEBM] software encoder available; encode+decode "
                  << (ok ? "verified" : "failed") << "\n";
        std::filesystem::remove(path, ec);
        return ok;
    }

    const std::string err = encoder.last_error();
    std::ifstream input(path, std::ios::binary);
    const std::string after{std::istreambuf_iterator<char>(input),
                            std::istreambuf_iterator<char>()};
    input.close();
    if (after != sentinel) {
        std::cerr << "Rejected WebM open modified existing destination\n";
        return false;
    }
    if (err.empty() || (err.find("WebM") == std::string::npos && err.find("libvpx") == std::string::npos)) {
        std::cerr << "Unexpected WebM rejection error message: " << err << "\n";
        return false;
    }
    // Ensure no leftover .tmp-* files matching stem.
    const std::string stem_prefix = path.stem().string() + ".tmp-";
    for (const auto& entry : std::filesystem::directory_iterator(path.parent_path(), ec)) {
        if (entry.path().filename().string().rfind(stem_prefix, 0) == 0) {
            std::cerr << "Leftover temporary WebM file: " << entry.path() << "\n";
            return false;
        }
    }
    std::cout << "[WEBM] no software encoder available; clean rejection verified: " << err << "\n";
    std::filesystem::remove(path, ec);
    return true;
}

bool verify_monochrome(const std::filesystem::path& path) {
    ImageSource source;
    FrameBuffer frame;
    if (!source.open(path.string()) || source.read_next(frame) != FrameReadStatus::Frame || frame.empty()) {
        std::cerr << "Failed to decode monochrome fixture: " << path << "\n";
        return false;
    }
    bool visible = false;
    for (int y = 0; y < frame.height(); ++y) {
        for (int x = 0; x < frame.width(); ++x) {
            const auto pixel = frame.get_pixel(x, y);
            if (pixel.r != pixel.g || pixel.g != pixel.b) {
                std::cerr << "Non-monochrome pixel at " << x << ',' << y << "\n";
                return false;
            }
            visible |= pixel.r != 0;
        }
    }
    if (!visible) std::cerr << "Monochrome fixture contains no visible pixels\n";
    return visible && source.read_next(frame) == FrameReadStatus::End;
}

bool verify_classic_text(const std::filesystem::path& path) {
    const std::string allowed = " .:-=+*#%@";
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        std::cerr << "Failed to open classic text file: " << path << "\n";
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(input)),
                        std::istreambuf_iterator<char>());
    if (content.empty()) {
        std::cerr << "Classic text file is empty: " << path << "\n";
        return false;
    }
    size_t glyph_count = 0;
    for (char c : content) {
        if (c == '\r' || c == '\n') continue;
        if (allowed.find(c) == std::string::npos) {
            std::cerr << "Unexpected character in classic text (code "
                      << static_cast<int>(static_cast<unsigned char>(c)) << ")\n";
            return false;
        }
        ++glyph_count;
    }
    return glyph_count > 0;
}

bool verify_classic_inverted(const std::filesystem::path& normal_path,
                             const std::filesystem::path& inverted_path) {
    const auto compute_mean_luma = [](const std::filesystem::path& path, double& mean_luma) {
        ImageSource source;
        FrameBuffer frame;
        if (!source.open(path.string()) ||
            source.read_next(frame) != FrameReadStatus::Frame ||
            frame.empty()) {
            std::cerr << "Failed to decode image: " << path << "\n";
            return false;
        }
        double sum = 0.0;
        const size_t pixels = static_cast<size_t>(frame.width()) * frame.height();
        for (int y = 0; y < frame.height(); ++y) {
            for (int x = 0; x < frame.width(); ++x) {
                const auto p = frame.get_pixel(x, y);
                sum += (static_cast<double>(p.r) + p.g + p.b) / 3.0;
            }
        }
        mean_luma = pixels > 0 ? sum / static_cast<double>(pixels) : 0.0;
        return source.read_next(frame) == FrameReadStatus::End;
    };
    double normal_luma = 0.0;
    double inverted_luma = 0.0;
    if (!compute_mean_luma(normal_path, normal_luma) ||
        !compute_mean_luma(inverted_path, inverted_luma)) {
        return false;
    }
    if (inverted_luma <= normal_luma || inverted_luma < 180.0) {
        std::cerr << "Classic inverted polarity check failed: normal=" << normal_luma
                  << ", inverted=" << inverted_luma << "\n";
        return false;
    }
    return true;
}

bool verify_text_frames(const std::filesystem::path& base, int expected_frames) {
    const std::string stem = base.stem().string();
    for (int i = 0; i < expected_frames; ++i) {
        const auto frame = base.parent_path() / (stem + "_" + std::to_string(i) + ".txt");
        std::ifstream input(frame, std::ios::binary);
        if (!input || input.peek() == std::ifstream::traits_type::eof()) return false;
    }
    const auto extra = base.parent_path() / (stem + "_" + std::to_string(expected_frames) + ".txt");
    return !std::filesystem::exists(extra);
}

bool truncate_file(const std::filesystem::path& source, const std::filesystem::path& target) {
    std::ifstream input(source, std::ios::binary | std::ios::ate);
    if (!input) return false;
    const auto size = input.tellg();
    if (size < 16) return false;
    const auto keep = static_cast<std::streamoff>(size) * 3 / 4;
    input.seekg(0);
    std::ofstream output(target, std::ios::binary | std::ios::trunc);
    if (!output) return false;
    char buffer[4096];
    std::streamoff remaining = keep;
    while (remaining > 0) {
        const auto chunk = static_cast<std::streamsize>(std::min<std::streamoff>(remaining, sizeof(buffer)));
        input.read(buffer, chunk);
        const auto read = input.gcount();
        if (read <= 0) return false;
        output.write(buffer, read);
        remaining -= read;
    }
    return output.good();
}

ASCIICell replay_cell(uint32_t codepoint) {
    ASCIICell result;
    result.codepoint = codepoint;
    result.fg_r = 255;
    result.fg_g = 255;
    result.fg_b = 255;
    return result;
}

bool generate_golden_replay(const std::filesystem::path& path) {
    const std::vector<ASCIICell> first{
        replay_cell('A'), replay_cell(0x2500),
        replay_cell('C'), replay_cell('D')};
    std::vector<ASCIICell> second = first;
    second[1] = replay_cell('Q');
    second[2] = replay_cell(0x1F680);
    ReplayWriter writer;
    return writer.open(path.string(), 2, 2, 12, "golden01") &&
           writer.write_frame(0, first) &&
           writer.write_frame_delta(1, second, first) &&
           writer.close();
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return input ? std::string(std::istreambuf_iterator<char>(input),
                               std::istreambuf_iterator<char>()) : std::string{};
}

bool verify_golden_replay_text(const std::filesystem::path& base) {
    const std::string stem = base.stem().string();
    const auto first = base.parent_path() / (stem + "_0.txt");
    const auto second = base.parent_path() / (stem + "_1.txt");
    return read_text(first) == "A\xE2\x94\x80\nCD\n" &&
           read_text(second) == "AQ\n\xF0\x9F\x9A\x80" "D\n";
}

bool verify_replay_palette(const std::filesystem::path& path, const std::string& mode) {
    if (mode != "16" && mode != "256") return false;
    std::vector<Color> palette{
        {0, 0, 0}, {128, 0, 0}, {0, 128, 0}, {128, 128, 0},
        {0, 0, 128}, {128, 0, 128}, {0, 128, 128}, {192, 192, 192},
        {128, 128, 128}, {255, 0, 0}, {0, 255, 0}, {255, 255, 0},
        {0, 0, 255}, {255, 0, 255}, {0, 255, 255}, {255, 255, 255}};
    if (mode == "256") {
        const uint8_t levels[]{0, 95, 135, 175, 215, 255};
        for (uint8_t r : levels)
            for (uint8_t g : levels)
                for (uint8_t b : levels) palette.emplace_back(r, g, b);
        for (int index = 0; index < 24; ++index) {
            const uint8_t gray = static_cast<uint8_t>(8 + index * 10);
            palette.emplace_back(gray, gray, gray);
        }
    }
    const auto included = [&palette](uint8_t r, uint8_t g, uint8_t b) {
        return std::any_of(palette.begin(), palette.end(), [=](const Color& color) {
            return color.r == r && color.g == g && color.b == b;
        });
    };
    ReplayReader reader;
    if (!reader.open(path.string())) return false;
    std::vector<ASCIICell> cells;
    for (uint32_t frame = 0; frame < reader.frame_count(); ++frame) {
        if (!reader.read_frame(frame, cells)) return false;
        for (const auto& cell : cells) {
            if (!included(cell.fg_r, cell.fg_g, cell.fg_b) ||
                !included(cell.bg_r, cell.bg_g, cell.bg_b)) {
                std::cerr << "Replay frame " << frame << " contains a color outside the " << mode << "-color palette\n";
                return false;
            }
        }
    }
    return true;
}

bool verify_encoder_partial_failure(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    VideoEncoder::Config config;
    config.width = 16;
    config.height = 16;
    config.fps = 12;
    VideoEncoder encoder;
    if (!encoder.open(path.string(), config)) return false;
    const bool write_ok = encoder.write_frame(FrameBuffer{});
    const bool close_ok = encoder.close();
    return !write_ok && !close_ok && !std::filesystem::exists(path);
}

bool verify_encoder_unfinished(const std::filesystem::path& path) {
    {
        std::ofstream output(path, std::ios::binary);
        output << "existing destination";
    }
    const auto before = read_text(path);
    VideoEncoder::Config config;
    config.width = 16;
    config.height = 16;
    config.fps = 12;
    {
        VideoEncoder encoder;
        if (!encoder.open(path.string(), config) ||
            !encoder.write_frame(FrameBuffer(16, 16))) return false;
    }
    if (read_text(path) != before) {
        std::cerr << "Unfinished encoder replaced the destination\n";
        return false;
    }
    VideoEncoder empty;
    if (!empty.open(path.string(), config) || empty.close()) return false;
    if (read_text(path) != before) return false;
    return generate_video(path, 6, 16, 16, 12) && verify_video(path, 6, 12.0);
}

bool verify_encoder_geometry(const std::filesystem::path& path) {
    const std::vector<Size> sizes = {{17, 13}, {700, 350}, {1, 1}, {33, 31}, {17, 13}};
    VideoEncoder::Config config;
    config.width = 64;
    config.height = 48;
    config.fps = 12;
    VideoEncoder encoder;
    if (!encoder.open(path.string(), config)) return false;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const Color color(static_cast<uint8_t>(30 + i * 40), 130, static_cast<uint8_t>(210 - i * 30));
        if (!encoder.write_frame(FrameBuffer(sizes[i].width, sizes[i].height, color))) return false;
    }
    if (!encoder.close()) return false;
    VideoFileSource video;
    if (!video.open(path.string())) return false;
    FrameBuffer decoded;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (video.read_next(decoded) != FrameReadStatus::Frame || decoded.size() != Size{64, 48}) return false;
        const auto pixel = decoded.get_pixel(32, 24);
        if (std::abs(static_cast<int>(pixel.r) - (30 + static_cast<int>(i) * 40)) > 3 ||
            std::abs(static_cast<int>(pixel.g) - 130) > 3 ||
            std::abs(static_cast<int>(pixel.b) - (210 - static_cast<int>(i) * 30)) > 3) return false;
    }
    if (video.read_next(decoded) != FrameReadStatus::End) return false;
    for (size_t i = 0; i < sizes.size(); ++i) {
        config.width = sizes[i].width;
        config.height = sizes[i].height;
        const auto image_path = path.string() + "." + std::to_string(i) + ".bmp";
        FrameBuffer original(config.width, config.height);
        for (int y = 0; y < config.height; ++y) {
            for (int x = 0; x < config.width; ++x) {
                original.set_pixel(x, y, Color(static_cast<uint8_t>(x * 7 % 256),
                    static_cast<uint8_t>(y * 11 % 256), static_cast<uint8_t>((x + y) * 3 % 256)));
            }
        }
        if (!encoder.open(image_path, config) || !encoder.write_frame(original) || !encoder.close()) return false;
        ImageSource image;
        if (!image.open(image_path) || image.read_next(decoded) != FrameReadStatus::Frame ||
            decoded.size() != original.size() ||
            !std::equal(original.data(), original.data() + original.byte_size(), decoded.data()) ||
            image.read_next(decoded) != FrameReadStatus::End) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) return 2;
    const std::string command = argv[1];
    const std::filesystem::path path = argv[2];
    bool ok = false;
    if (command == "generate" && (argc == 4 || argc == 7)) {
        ok = argc == 4
            ? generate_video(path, std::stoi(argv[3]))
            : generate_video(path, std::stoi(argv[3]), std::stoi(argv[4]),
                             std::stoi(argv[5]), std::stoi(argv[6]));
    } else if (command == "verify-video" && argc == 5) {
        ok = verify_video(path, std::stoi(argv[3]), std::stod(argv[4]));
    } else if (command == "verify-image" && argc == 3) {
        ok = verify_image(path);
    } else if (command == "verify-image-size" && argc == 5) {
        ok = verify_image_size(path, std::stoi(argv[3]), std::stoi(argv[4]));
    } else if (command == "verify-png-atomic" && argc == 3) {
        ok = verify_png_atomic(path);
    } else if (command == "verify-webm-behavior" && argc == 3) {
        ok = verify_webm_behavior(path);
    } else if (command == "verify-monochrome" && argc == 3) {
        ok = verify_monochrome(path);
    } else if (command == "verify-classic-text" && argc == 3) {
        ok = verify_classic_text(path);
    } else if (command == "verify-classic-inverted" && argc == 4) {
        ok = verify_classic_inverted(path, argv[3]);
    } else if (command == "verify-text" && argc == 4) {
        ok = verify_text_frames(path, std::stoi(argv[3]));
    } else if (command == "truncate" && argc == 4) {
        ok = truncate_file(path, argv[3]);
    } else if (command == "generate-replay" && argc == 3) {
        ok = generate_golden_replay(path);
    } else if (command == "verify-replay-text" && argc == 3) {
        ok = verify_golden_replay_text(path);
    } else if (command == "verify-replay-palette" && argc == 4) {
        ok = verify_replay_palette(path, argv[3]);
    } else if (command == "verify-encoder-partial-failure" && argc == 3) {
        ok = verify_encoder_partial_failure(path);
    } else if (command == "verify-encoder-unfinished" && argc == 3) {
        ok = verify_encoder_unfinished(path);
    } else if (command == "verify-encoder-geometry" && argc == 3) {
        ok = verify_encoder_geometry(path);
    }
    if (!ok) std::cerr << "Media fixture command failed: " << command << "\n";
    return ok ? 0 : 1;
}
