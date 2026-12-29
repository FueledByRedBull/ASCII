#include "render/png_writer.hpp"

#include "core/output_utils.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

namespace ascii {

namespace {

constexpr uint32_t kCrcPolynomial = 0xEDB88320u;
constexpr uint32_t kAdlerMod = 65521u;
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
        size_t i = 0;
        for (; i + 4 <= chunk; i += 4) {
            s1 += data[i];     s2 += s1;
            s1 += data[i + 1]; s2 += s1;
            s1 += data[i + 2]; s2 += s1;
            s1 += data[i + 3]; s2 += s1;
        }
        for (; i < chunk; ++i) {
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

struct FixedHuffTables {
    std::array<uint16_t, 288> lit_code{};
    std::array<uint8_t, 288> lit_bits{};
    std::array<uint8_t, 30> dist_code{};
};

uint16_t reverse_bits(uint16_t v, int bits) {
    uint16_t r = 0;
    for (int i = 0; i < bits; ++i) {
        r = static_cast<uint16_t>((r << 1) | (v & 1u));
        v >>= 1;
    }
    return r;
}

const FixedHuffTables& fixed_huff_tables() {
    static const FixedHuffTables tables = []() {
        FixedHuffTables t{};
        for (uint16_t i = 0; i <= 143; ++i) {
            t.lit_code[i] = reverse_bits(static_cast<uint16_t>(48u + i), 8);
            t.lit_bits[i] = 8;
        }
        for (uint16_t i = 144; i <= 255; ++i) {
            t.lit_code[i] = reverse_bits(static_cast<uint16_t>(400u + (i - 144u)), 9);
            t.lit_bits[i] = 9;
        }
        for (uint16_t i = 256; i <= 279; ++i) {
            t.lit_code[i] = reverse_bits(static_cast<uint16_t>(i - 256u), 7);
            t.lit_bits[i] = 7;
        }
        for (uint16_t i = 280; i <= 287; ++i) {
            t.lit_code[i] = reverse_bits(static_cast<uint16_t>(192u + (i - 280u)), 8);
            t.lit_bits[i] = 8;
        }
        for (uint16_t i = 0; i < 30; ++i) {
            t.dist_code[i] = static_cast<uint8_t>(reverse_bits(i, 5));
        }
        return t;
    }();
    return tables;
}

constexpr std::array<uint16_t, 29> kLenBase = {
    3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258
};
constexpr std::array<uint8_t, 29> kLenExtra = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5, 0
};
constexpr std::array<uint16_t, 30> kDistBase = {
    1, 2, 3, 4, 5, 7, 9, 13,
    17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073,
    4097, 6145, 8193, 12289, 16385, 24577
};
constexpr std::array<uint8_t, 30> kDistExtra = {
    0, 0, 0, 0, 1, 1, 2, 2,
    3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13
};

class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}

    inline void write_bits(uint32_t value, int count) {
        buf_ |= static_cast<uint64_t>(value) << bit_count_;
        bit_count_ += count;
        while (bit_count_ >= 8) {
            out_.push_back(static_cast<uint8_t>(buf_ & 0xFFu));
            buf_ >>= 8;
            bit_count_ -= 8;
        }
    }

    void flush_zero_pad() {
        if (bit_count_ > 0) {
            out_.push_back(static_cast<uint8_t>(buf_ & 0xFFu));
            buf_ = 0;
            bit_count_ = 0;
        }
    }

private:
    std::vector<uint8_t>& out_;
    uint64_t buf_ = 0;
    int bit_count_ = 0;
};

// RFC 1951 fixed-Huffman LZ77 compressor with 3-byte hash table and RLE fast path.
std::vector<uint8_t> zlib_compress_fixed(const uint8_t* src, size_t len, size_t row_bytes) {
    const auto& ht = fixed_huff_tables();
    std::vector<uint8_t> out;
    out.reserve(std::min<size_t>(len / 4 + 64, len + 64));

    // Zlib header: CM=8 (DEFLATE), CINFO=7 (32K window), FLEVEL=0, FCHECK=1.
    out.push_back(0x78u);
    out.push_back(0x01u);

    BitWriter bw(out);
    // BFINAL=1, BTYPE=01 (fixed Huffman).
    bw.write_bits(0x03u, 3);

    constexpr size_t kHashBits = 15;
    constexpr size_t kHashSize = 1u << kHashBits;
    constexpr size_t kMaxWindow = 32768u;
    constexpr size_t kMaxMatch = 258u;
    std::vector<int32_t> head(kHashSize, -1);

    auto hash3 = [](const uint8_t* p) -> size_t {
        const uint32_t v = static_cast<uint32_t>(p[0]) |
                           (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16);
        return ((v * 2654435761u) >> (32 - kHashBits)) & (kHashSize - 1u);
    };

    auto match_len = [&](size_t a, size_t b, size_t limit) -> size_t {
        size_t m = 0;
        while (m + 8 <= limit) {
            uint64_t va = 0, vb = 0;
            std::memcpy(&va, src + a + m, 8);
            std::memcpy(&vb, src + b + m, 8);
            if (va != vb) break;
            m += 8;
        }
        while (m < limit && src[a + m] == src[b + m]) ++m;
        return m;
    };

    auto emit_match = [&](size_t length, size_t dist) {
        size_t l_idx = 0;
        if (length == 258u) {
            l_idx = 28u;
        } else {
            while (l_idx + 1u < 28u && length >= kLenBase[l_idx + 1u]) ++l_idx;
        }
        const uint16_t sym = static_cast<uint16_t>(257u + l_idx);
        bw.write_bits(ht.lit_code[sym], ht.lit_bits[sym]);
        if (kLenExtra[l_idx] > 0) {
            bw.write_bits(static_cast<uint32_t>(length - kLenBase[l_idx]), kLenExtra[l_idx]);
        }

        size_t d_idx = 0;
        while (d_idx + 1u < 30u && dist >= kDistBase[d_idx + 1u]) ++d_idx;
        bw.write_bits(ht.dist_code[d_idx], 5);
        if (kDistExtra[d_idx] > 0) {
            bw.write_bits(static_cast<uint32_t>(dist - kDistBase[d_idx]), kDistExtra[d_idx]);
        }
    };

    size_t pos = 0;
    while (pos < len) {
        size_t best_len = 0;
        size_t best_dist = 0;
        const size_t max_len = std::min<size_t>(kMaxMatch, len - pos);

        if (max_len >= 3u) {
            // Candidate 1: immediate RLE / pixel repeat (dist=1, 3, or 4) — common in ASCII backgrounds.
            if (pos >= 1u && src[pos] == src[pos - 1u]) {
                const size_t m = match_len(pos - 1u, pos, max_len);
                if (m > best_len) {
                    best_len = m;
                    best_dist = 1u;
                }
            }
            if (best_len < kMaxMatch && pos >= 3u &&
                src[pos] == src[pos - 3u] && src[pos + 1u] == src[pos - 2u] && src[pos + 2u] == src[pos - 1u]) {
                const size_t m = match_len(pos - 3u, pos, max_len);
                if (m > best_len) {
                    best_len = m;
                    best_dist = 3u;
                }
            }
            // Candidate 2: previous scanline match (dist=row_bytes) — common across uniform rows.
            if (best_len < kMaxMatch && row_bytes >= 3u && row_bytes <= kMaxWindow && pos >= row_bytes) {
                const size_t prev_row = pos - row_bytes;
                if (src[prev_row] == src[pos] && src[prev_row + 1u] == src[pos + 1u] &&
                    src[prev_row + 2u] == src[pos + 2u]) {
                    const size_t m = match_len(prev_row, pos, max_len);
                    if (m > best_len) {
                        best_len = m;
                        best_dist = row_bytes;
                    }
                }
            }
            // Candidate 3: 3-byte hash table lookup.
            const size_t h = hash3(src + pos);
            const int32_t prev = head[h];
            head[h] = static_cast<int32_t>(pos);
            if (best_len < kMaxMatch && prev >= 0) {
                const size_t cand = static_cast<size_t>(prev);
                const size_t dist = pos - cand;
                if (dist >= 1u && dist <= kMaxWindow &&
                    src[cand] == src[pos] && src[cand + 1u] == src[pos + 1u] && src[cand + 2u] == src[pos + 2u]) {
                    const size_t m = match_len(cand, pos, max_len);
                    if (m > best_len) {
                        best_len = m;
                        best_dist = dist;
                    }
                }
            }
        }

        if (best_len >= 3u) {
            emit_match(best_len, best_dist);
            // Update hash table for a few skipped positions to keep chain fresh without slowing RLE.
            const size_t next_pos = pos + best_len;
            if (best_len <= 16u) {
                for (size_t p = pos + 1u; p < next_pos && p + 3u <= len; ++p) {
                    head[hash3(src + p)] = static_cast<int32_t>(p);
                }
            } else if (next_pos >= 3u && next_pos <= len) {
                head[hash3(src + next_pos - 2u)] = static_cast<int32_t>(next_pos - 2u);
            }
            pos = next_pos;
        } else {
            const uint8_t lit = src[pos++];
            bw.write_bits(ht.lit_code[lit], ht.lit_bits[lit]);
        }
    }

    // End-of-block symbol 256.
    bw.write_bits(ht.lit_code[256], ht.lit_bits[256]);
    bw.flush_zero_pad();

    const uint32_t adler = adler32_update(1u, src, len);
    uint8_t adler_be[4];
    write_be32(adler_be, adler);
    out.insert(out.end(), adler_be, adler_be + 4);
    return out;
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

    const uint64_t total_raw_u64 = static_cast<uint64_t>(height) * static_cast<uint64_t>(row_bytes);
    if (total_raw_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        set_error(error_out, "PNG image size exceeds supported buffer limit");
        return false;
    }
    const size_t total_raw = static_cast<size_t>(total_raw_u64);

    std::vector<uint8_t> raw(total_raw);
    const uint8_t* pixels = frame.data();
    const size_t src_stride = static_cast<size_t>(width) * 4u;
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* dst_row = raw.data() + static_cast<size_t>(y) * row_bytes;
        dst_row[0] = 0u;  // PNG filter type 0 (None)
        const uint8_t* src_row = pixels + static_cast<size_t>(y) * src_stride;
        if (include_alpha) {
            std::memcpy(dst_row + 1, src_row, src_stride);
        } else {
            uint8_t* out_p = dst_row + 1;
            for (uint32_t x = 0; x < width; ++x) {
                const size_t off = static_cast<size_t>(x) * 4u;
                out_p[0] = src_row[off];
                out_p[1] = src_row[off + 1];
                out_p[2] = src_row[off + 2];
                out_p += 3;
            }
        }
    }

    const std::vector<uint8_t> compressed = zlib_compress_fixed(raw.data(), raw.size(), row_bytes);
    raw.clear();
    raw.shrink_to_fit();

    constexpr size_t kIdatChunkSize = 256u * 1024u;
    for (size_t offset = 0; offset < compressed.size(); offset += kIdatChunkSize) {
        const size_t chunk_len = std::min<size_t>(kIdatChunkSize, compressed.size() - offset);
        if (!write_chunk(file, "IDAT", compressed.data() + offset, chunk_len)) {
            set_error(error_out, "Failed to write PNG IDAT chunk");
            return false;
        }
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
