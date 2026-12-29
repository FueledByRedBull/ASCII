#include "cpu_features.hpp"

#include <atomic>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#define ASCII_ARCH_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace ascii {

namespace {

// -1 = auto (use cpu_supports_avx2()), 0 = force off, 1 = force on (if supported)
std::atomic<int> g_avx2_override{-1};

bool detect_avx2() {
#if defined(ASCII_ARCH_X86)
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    const int max_leaf = info[0];
    if (max_leaf < 7) {
        return false;
    }

    __cpuid(info, 1);
    const bool has_osxsave = (info[2] & (1 << 27)) != 0;
    const bool has_avx = (info[2] & (1 << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return false;
    }

    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }

    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) {
        return false;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return false;
    }

    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return false;
    }

    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ebx & (1u << 5)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

}  // namespace

bool cpu_supports_avx2() {
    static const bool supported = detect_avx2();
    return supported;
}

bool avx2_dispatch_enabled() {
#ifdef ASCII_HAS_AVX2_KERNELS
    const int ov = g_avx2_override.load(std::memory_order_relaxed);
    if (ov == 0) {
        return false;
    }
    if (ov == 1) {
        return cpu_supports_avx2();
    }
    return cpu_supports_avx2();
#else
    return false;
#endif
}

void set_avx2_override_for_tests(std::optional<bool> override_enabled) {
    if (!override_enabled.has_value()) {
        g_avx2_override.store(-1, std::memory_order_relaxed);
    } else {
        g_avx2_override.store(*override_enabled ? 1 : 0, std::memory_order_relaxed);
    }
}

}  // namespace ascii
