#include "threading.hpp"

#include <algorithm>
#include <cstdlib>
#include <thread>

#ifdef HAS_OPENMP
#include <omp.h>
#endif

namespace ascii {

int recommended_openmp_threads(bool fast_mode, int hardware_threads) {
    const int hw = std::max(1, hardware_threads);
    if (fast_mode) {
        return std::clamp(hw, 1, 4);
    }
    if (hw <= 4) {
        return hw;
    }
    if (hw >= 16) {
        return 12;
    }
    return std::clamp(hw - 2, 1, 12);
}

int configure_default_openmp_threads(bool fast_mode, int grid_cells) {
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env != nullptr && env[0] != '\0') {
        return 0;
    }

    int hw = static_cast<int>(std::thread::hardware_concurrency());
#ifdef HAS_OPENMP
    if (hw <= 0) {
        hw = omp_get_max_threads();
    }
#endif
    if (hw <= 0) {
        hw = 1;
    }

    const bool use_fast_cap = fast_mode || (grid_cells > 0 && grid_cells <= 1200);
    const int chosen = recommended_openmp_threads(use_fast_cap, hw);
#ifdef HAS_OPENMP
    omp_set_num_threads(chosen);
#endif
    return chosen;
}

}  // namespace ascii
