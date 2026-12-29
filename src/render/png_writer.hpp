#pragma once

#include "core/types.hpp"
#include <cstdio>
#include <string>

namespace ascii {

// Writes an 8-bit RGB or RGBA PNG stream to an open binary FILE*.
bool write_png_stream(FILE* file,
                      const FrameBuffer& frame,
                      bool include_alpha = false,
                      std::string* error_out = nullptr);

// Writes an 8-bit RGB or RGBA PNG atomically via a temporary file.
// Preserves any existing file at `path` on error.
bool write_png_file(const std::string& path,
                    const FrameBuffer& frame,
                    bool include_alpha = false,
                    std::string* error_out = nullptr);

}  // namespace ascii
