#pragma once

namespace ascii {

// Pure sizing policy returning the recommended OpenMP thread count for the given
// mode and detected hardware thread count.
// - fast_mode: capped at clamp(hw, 1, 4) to avoid barrier overhead on light frames.
// - full mode: leaves headroom on medium CPUs and caps at 12 (measured peak on 8c/16t).
int recommended_openmp_threads(bool fast_mode, int hardware_threads);

// Configures OpenMP's default thread count based on mode and grid size.
// If OMP_NUM_THREADS is set and non-empty in the environment, leaves OpenMP untouched
// and returns 0. Otherwise applies omp_set_num_threads() when OpenMP is enabled and
// returns the chosen thread count.
int configure_default_openmp_threads(bool fast_mode, int grid_cells);

}  // namespace ascii
