#include "render/png_writer.hpp"

#include "core/output_utils.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <vector>

namespace ascii {

namespace {

constexpr uint32_t kCrcPolynomial = 0xEDB88320u;
constexpr uint32_t kAdlerMod = 65521u;
constexpr size_t kMaxStoredBlock = 65535u;
constexpr std::array<uint8_t, 8> kPngSignature = {
    0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au
};

const std::array<uint32_t, 256>& crc32_table() {
    static const std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? (kCrcPolynomial ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return table;
}

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    const auto& table = crc32_table();
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

uint32_t adler32_update(uint32_t adler, const uint8_t* data, size_t len) {
    uint32_t s1 = adler & 0xFFFFu;
    uint32_t s2 = (adler >> 16) & 0xFFFFu;
    while (len > 0) {
        // 5552 is the largest block that cannot overflow uint32_t s2 before modulo.
        const size_t chunk = std::min<size_t>(len, 5552u);
        for (size_t i = 0; i < chunk; ++i) {
            s1 += data[i];
            s2 += s1;
        }
        s1 %= kAdlerMod;
        s2 %= kAdlerMod;
        data += chunk;
        len -= chunk;
    }
    return (s2 << 16) | s1;
}

void write_be32(uint8_t out[4], uint32_t value) {
    out[0] = static_cast<uint8_t>((value >> 24) & 0xFFu);
    out[1] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    out[2] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    out[3] = static_cast<uint8_t>(value & 0xFFu);
}

void set_error(std::string* error_out, const std::string& message) {
    if (error_out) {
        *error_out = message;
    }
}

bool write_all(FILE* file, const uint8_t* data, size_t len) {
    return len == 0 || std::fwrite(data, 1, len, file) == len;
}

bool write_chunk(FILE* file, const char type[4], const uint8_t* data, size_t len) {
    if (len > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    uint8_t len_be[4];
    write_be32(len_be, static_cast<uint32_t>(len));
    if (!write_all(file, len_be, 4)) return false;

    const auto* type_bytes = reinterpret_cast<const uint8_t*>(type);
    if (!write_all(file, type_bytes, 4)) return false;
    if (!write_all(file, data, len)) return false;

    uint32_t crc = 0xFFFFFFFFu;
    crc = crc32_update(crc, type_bytes, 4);
    crc = crc32_update(crc, data, len);
    crc ^= 0xFFFFFFFFu;

    uint8_t crc_be[4];
    write_be32(crc_be, crc);
    return write_all(file, crc_be, 4);
}

}  // namespace

bool write_png_stream(FILE* file,
                      const FrameBuffer& frame,
                      bool include_alpha,
                      std::string* error_out) {
    if (!file) {
        set_error(error_out, "PNG output stream is not open");
        return false;
    }
    if (frame.empty() || frame.width() <= 0 || frame.height() <= 0) {
        set_error(error_out, "PNG input frame is empty");
        return false;
    }

    const uint32_t width = static_cast<uint32_t>(frame.width());
    const uint32_t height = static_cast<uint32_t>(frame.height());
    const size_t channels = include_alpha ? 4u : 3u;
    const size_t max_row = std::numeric_limits<size_t>::max() - 1u;
    if (static_cast<size_t>(width) > max_row / channels) {
        set_error(error_out, "PNG row size overflow");
        return false;
    }
    const size_t row_bytes = 1u + static_cast<size_t>(width) * channels;
    const uint64_t expected_rgba = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4u;
    if (frame.byte_size() < expected_rgba) {
        set_error(error_out, "PNG input buffer is smaller than image dimensions");
        return false;
    }

    if (!write_all(file, kPngSignature.data(), kPngSignature.size())) {
        set_error(error_out, "Failed to write PNG signature");
        return false;
    }

    uint8_t ihdr[13];
    write_be32(ihdr, width);
    write_be32(ihdr + 4, height);
    ihdr[8] = 8u;                            // bit depth
    ihdr[9] = include_alpha ? 6u : 2u;       // RGBA (6) or RGB (2)
    ihdr[10] = 0u;                           // compression: deflate
    ihdr[11] = 0u;                           // filter: adaptive (type 0 used)
    ihdr[12] = 0u;                           // interlace: none
    if (!write_chunk(file, "IHDR", ihdr, sizeof(ihdr))) {
        set_error(error_out, "Failed to write PNG IHDR chunk");
        return false;
    }

    const uint64_t total_raw_bytes = static_cast<uint64_t>(height) * static_cast<uint64_t>(row_bytes);
    uint64_t remaining = total_raw_bytes;
    uint32_t adler = 1u;
    bool first_block = true;

    std::vector<uint8_t> block_data;
    block_data.reserve(kMaxStoredBlock);
    std::vector<uint8_t> idat_chunk;
    idat_chunk.reserve(2u + 5u + kMaxStoredBlock + 4u);

    auto flush_block = [&]() -> bool {
        if (block_data.empty()) {
            return true;
        }
        const size_t block_len = block_data.size();
        remaining -= static_cast<uint64_t>(block_len);
        const bool is_final = (remaining == 0);
        adler = adler32_update(adler, block_data.data(), block_len);

        idat_chunk.clear();
        if (first_block) {
            // Zlib header: CM=8 (DEFLATE), CINFO=7 (32K window), FLEVEL=0, FCHECK=1.
            idat_chunk.push_back(0x78u);
            idat_chunk.push_back(0x01u);
            first_block = false;
        }
        // RFC 1951 stored (uncompressed) block header: BFINAL | BTYPE=00, LEN, NLEN.
        const uint16_t len16 = static_cast<uint16_t>(block_len);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        idat_chunk.push_back(is_final ? 0x01u : 0x00u);
        idat_chunk.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        idat_chunk.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        idat_chunk.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        idat_chunk.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        idat_chunk.insert(idat_chunk.end(), block_data.begin(), block_data.end());

        if (is_final) {
            uint8_t adler_be[4];
            write_be32(adler_be, adler);
            idat_chunk.insert(idat_chunk.end(), adler_be, adler_be + 4);
        }

        block_data.clear();
        if (!write_chunk(file, "IDAT", idat_chunk.data(), idat_chunk.size())) {
            set_error(error_out, "Failed to write PNG IDAT chunk");
            return false;
        }
        return true;
    };

    auto push_byte = [&](uint8_t b) -> bool {
        block_data.push_back(b);
        if (block_data.size() == kMaxStoredBlock) {
            return flush_block();
        }
        return true;
    };

    const uint8_t* pixels = frame.data();
    const size_t src_stride = static_cast<size_t>(width) * 4u;
    for (uint32_t y = 0; y < height; ++y) {
        if (!push_byte(0u)) {  // PNG filter type 0 (None)
            return false;
        }
        const uint8_t* row = pixels + static_cast<size_t>(y) * src_stride;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t off = static_cast<size_t>(x) * 4u;
            if (!push_byte(row[off]) || !push_byte(row[off + 1]) || !push_byte(row[off + 2])) {
                return false;
            }
            if (include_alpha && !push_byte(row[off + 3])) {
                return false;
            }
        }
    }

    if (!flush_block()) {
        return false;
    }

    if (!write_chunk(file, "IEND", nullptr, 0)) {
        set_error(error_out, "Failed to write PNG IEND chunk");
        return false;
    }

    if (std::ferror(file) != 0) {
        set_error(error_out, "PNG stream write error");
        return false;
    }
    return true;
}

bool write_png_file(const std::string& path,
                    const FrameBuffer& frame,
                    bool include_alpha,
                    std::string* error_out) {
    if (path.empty()) {
        set_error(error_out, "PNG output path is empty");
        return false;
    }
    if (frame.empty()) {
        set_error(error_out, "PNG input frame is empty");
        return false;
    }

    const std::string temporary = make_temp_path(path, true);
    FILE* file = std::fopen(temporary.c_str(), "wb");
    if (!file) {
        set_error(error_out, "Failed to open temporary PNG output file");
        return false;
    }

    bool ok = write_png_stream(file, frame, include_alpha, error_out);
    if (std::fflush(file) != 0) {
        ok = false;
        if (error_out && error_out->empty()) {
            *error_out = "Failed to flush temporary PNG output file";
        }
    }
    if (std::fclose(file) != 0) {
        ok = false;
        if (error_out && error_out->empty()) {
            *error_out = "Failed to close temporary PNG output file";
        }
    }

    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        return false;
    }

    if (!replace_output_file(temporary, path)) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        set_error(error_out, "Failed to finalize PNG output file");
        return false;
    }
    return true;
}

}  // namespace ascii
