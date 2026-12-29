#pragma once

#include <optional>

namespace ascii {

// Returns true if the current CPU and OS support AVX2 instructions.
// Cached thread-safely on first call; always returns false on non-x86 targets.
bool cpu_supports_avx2();

// Returns true if runtime dispatch should execute AVX2 kernels.
// Always returns false when AVX2 kernels are unavailable or unsupported.
bool avx2_dispatch_enabled();

// Test hook to override runtime AVX2 dispatch in the current process.
// Pass std::nullopt to restore automatic detection.
// Passing true never enables AVX2 on builds/CPUs without AVX2 support.
void set_avx2_override_for_tests(std::optional<bool> override_enabled);

}  // namespace ascii
