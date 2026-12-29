#include "avx2_kernels.hpp"

#ifdef ASCII_HAS_AVX2_KERNELS

#include <immintrin.h>
#include <array>
#include <cstddef>
#include <vector>

namespace ascii::avx2 {

namespace {

inline __m256 complex_mul4_interleaved_avx(__m256 a, __m256 b) {
    const __m256 ac_bd = _mm256_mul_ps(a, b);
    const __m256 b_swap = _mm256_permute_ps(b, 0xB1);
    const __m256 ad_bc = _mm256_mul_ps(a, b_swap);

    const __m256 real_dup = _mm256_hsub_ps(ac_bd, ac_bd);
    const __m256 imag_dup = _mm256_hadd_ps(ad_bc, ad_bc);

    const __m128 real_lo = _mm256_castps256_ps128(real_dup);
    const __m128 real_hi = _mm256_extractf128_ps(real_dup, 1);
    const __m128 imag_lo = _mm256_castps256_ps128(imag_dup);
    const __m128 imag_hi = _mm256_extractf128_ps(imag_dup, 1);

    const __m128 real = _mm_movelh_ps(real_lo, real_hi);  // [r0 r1 r2 r3]
    const __m128 imag = _mm_movelh_ps(imag_lo, imag_hi);  // [i0 i1 i2 i3]

    const __m128 out_lo = _mm_unpacklo_ps(real, imag);    // [r0 i0 r1 i1]
    const __m128 out_hi = _mm_unpackhi_ps(real, imag);    // [r2 i2 r3 i3]
    __m256 out = _mm256_castps128_ps256(out_lo);
    out = _mm256_insertf128_ps(out, out_hi, 1);
    return out;
}

constexpr int kStackKernelLimit = 65;

const __m256* broadcast_kernel(const float* kernel, int ksize,
                               std::array<__m256, kStackKernelLimit>& stack_buf,
                               std::vector<__m256>& heap_buf) {
    __m256* dst = nullptr;
    if (ksize <= kStackKernelLimit) {
        dst = stack_buf.data();
    } else {
        heap_buf.resize(static_cast<size_t>(ksize));
        dst = heap_buf.data();
    }
    for (int i = 0; i < ksize; ++i) {
        dst[i] = _mm256_set1_ps(kernel[i]);
    }
    return dst;
}

}  // namespace

int gradient_magnitude_row(const float* gx, const float* gy, float* mag, int width) {
    int x = 0;
    for (; x + 7 < width; x += 8) {
        __m256 vx = _mm256_loadu_ps(gx + x);
        __m256 vy = _mm256_loadu_ps(gy + x);
        __m256 m = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(vx, vx), _mm256_mul_ps(vy, vy)));
        _mm256_storeu_ps(mag + x, m);
    }
    return x;
}

int gaussian_blur_horizontal_interior(const float* in_row, float* out_row,
                                      int x_start, int interior_end,
                                      const float* kernel, int radius) {
    int x = x_start;
    if (x + 7 >= interior_end) {
        return x;
    }

    const int ksize = 2 * radius + 1;
    std::array<__m256, kStackKernelLimit> stack_buf;
    std::vector<__m256> heap_buf;
    const __m256* kernel_avx = broadcast_kernel(kernel, ksize, stack_buf, heap_buf);

    for (; x + 7 < interior_end; x += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int k = -radius; k <= radius; ++k) {
            __m256 s = _mm256_loadu_ps(in_row + x + k);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s, kernel_avx[k + radius]));
        }
        _mm256_storeu_ps(out_row + x, acc);
    }
    return x;
}

int gaussian_blur_vertical_row(const float* const* row_ptrs, float* out_row,
                               int width, const float* kernel, int ksize) {
    int x = 0;
    if (width < 8) {
        return x;
    }

    std::array<__m256, kStackKernelLimit> stack_buf;
    std::vector<__m256> heap_buf;
    const __m256* kernel_avx = broadcast_kernel(kernel, ksize, stack_buf, heap_buf);

    for (; x + 7 < width; x += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int ki = 0; ki < ksize; ++ki) {
            __m256 s = _mm256_loadu_ps(row_ptrs[ki] + x);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s, kernel_avx[ki]));
        }
        _mm256_storeu_ps(out_row + x, acc);
    }
    return x;
}

int sobel_row(const float* row0, const float* row1, const float* row2,
              float* gx_row, float* gy_row, int x_start, int x_end) {
    int x = x_start;
    if (x + 7 >= x_end) {
        return x;
    }

    const __m256 v_two = _mm256_set1_ps(2.0f);
    const __m256 v_quarter = _mm256_set1_ps(0.25f);
    for (; x + 7 < x_end; x += 8) {
        __m256 tl = _mm256_loadu_ps(row0 + x - 1);
        __m256 tc = _mm256_loadu_ps(row0 + x);
        __m256 tr = _mm256_loadu_ps(row0 + x + 1);
        __m256 ml = _mm256_loadu_ps(row1 + x - 1);
        __m256 mr = _mm256_loadu_ps(row1 + x + 1);
        __m256 bl = _mm256_loadu_ps(row2 + x - 1);
        __m256 bc = _mm256_loadu_ps(row2 + x);
        __m256 br = _mm256_loadu_ps(row2 + x + 1);

        __m256 sx = _mm256_add_ps(
            _mm256_add_ps(_mm256_sub_ps(tr, tl), _mm256_mul_ps(v_two, _mm256_sub_ps(mr, ml))),
            _mm256_sub_ps(br, bl));
        __m256 sy = _mm256_add_ps(
            _mm256_add_ps(_mm256_sub_ps(bl, tl), _mm256_mul_ps(v_two, _mm256_sub_ps(bc, tc))),
            _mm256_sub_ps(br, tr));

        _mm256_storeu_ps(gx_row + x, _mm256_mul_ps(sx, v_quarter));
        _mm256_storeu_ps(gy_row + x, _mm256_mul_ps(sy, v_quarter));
    }
    return x;
}

int fft_butterfly_stage(std::complex<float>* data, int i, int half,
                        const std::complex<float>* tw) {
    int j = 0;
    for (; j + 3 < half; j += 4) {
        std::complex<float>* u_ptr = data + i + j;
        std::complex<float>* v_src_ptr = data + i + j + half;
        const std::complex<float>* w_ptr = tw + j;

        const __m256 u = _mm256_loadu_ps(reinterpret_cast<const float*>(u_ptr));
        const __m256 v_src = _mm256_loadu_ps(reinterpret_cast<const float*>(v_src_ptr));
        const __m256 w = _mm256_loadu_ps(reinterpret_cast<const float*>(w_ptr));
        const __m256 v = complex_mul4_interleaved_avx(v_src, w);

        _mm256_storeu_ps(reinterpret_cast<float*>(u_ptr), _mm256_add_ps(u, v));
        _mm256_storeu_ps(reinterpret_cast<float*>(v_src_ptr), _mm256_sub_ps(u, v));
    }
    return j;
}

int fft_scale_inverse(std::complex<float>* data, int n, float inv_n) {
    int i = 0;
    const __m256 scale = _mm256_set1_ps(inv_n);
    for (; i + 3 < n; i += 4) {
        __m256 v = _mm256_loadu_ps(reinterpret_cast<const float*>(data + i));
        v = _mm256_mul_ps(v, scale);
        _mm256_storeu_ps(reinterpret_cast<float*>(data + i), v);
    }
    return i;
}

}  // namespace ascii::avx2

#else

namespace ascii::avx2 {

int gradient_magnitude_row(const float*, const float*, float*, int) { return 0; }

int gaussian_blur_horizontal_interior(const float*, float*, int x_start, int,
                                      const float*, int) {
    return x_start;
}

int gaussian_blur_vertical_row(const float* const*, float*, int, const float*, int) {
    return 0;
}

int sobel_row(const float*, const float*, const float*, float*, float*, int x_start, int) {
    return x_start;
}

int fft_butterfly_stage(std::complex<float>*, int, int, const std::complex<float>*) {
    return 0;
}

int fft_scale_inverse(std::complex<float>*, int, float) { return 0; }

}  // namespace ascii::avx2

#endif
