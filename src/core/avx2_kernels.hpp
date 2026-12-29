#pragma once

#include <complex>

namespace ascii::avx2 {

// Computes mag[x] = sqrt(gx[x]^2 + gy[x]^2) in 8-wide AVX2 batches for [0, width).
// Returns the index after the last element processed by AVX2.
int gradient_magnitude_row(const float* gx, const float* gy, float* mag, int width);

// Runs the interior horizontal Gaussian blur loop in 8-wide AVX2 batches for [x_start, interior_end).
// Caller guarantees [x_start - radius, interior_end + radius) is in bounds of in_row.
// Returns the index after the last element processed by AVX2.
int gaussian_blur_horizontal_interior(const float* in_row, float* out_row,
                                      int x_start, int interior_end,
                                      const float* kernel, int radius);

// Runs the vertical Gaussian blur loop in 8-wide AVX2 batches for [0, width).
// row_ptrs must contain ksize valid row pointers each readable through width - 1.
// Returns the index after the last element processed by AVX2.
int gaussian_blur_vertical_row(const float* const* row_ptrs, float* out_row,
                               int width, const float* kernel, int ksize);

// Runs the 3x3 Sobel gradient loop in 8-wide AVX2 batches for [x_start, x_end).
// Caller guarantees x_start >= 1 and x_end <= width - 1 with valid row0, row1, row2.
// Returns the index after the last element processed by AVX2.
int sobel_row(const float* row0, const float* row1, const float* row2,
              float* gx_row, float* gy_row, int x_start, int x_end);

// Processes Radix-2 FFT butterflies in 4-complex AVX2 batches for j in [0, half).
// Returns the index after the last butterfly processed by AVX2.
int fft_butterfly_stage(std::complex<float>* data, int i, int half,
                        const std::complex<float>* tw);

// Scales complex FFT output by inv_n in 4-complex AVX2 batches for i in [0, n).
// Returns the index after the last element processed by AVX2.
int fft_scale_inverse(std::complex<float>* data, int n, float inv_n);

}  // namespace ascii::avx2
