#pragma once

#include <cstdlib>
#include <iostream>

#define ASCII_TEST_ASSERT(expr)                                                \
    do {                                                                       \
        if (!(expr)) {                                                         \
            std::cerr << "Test assertion failed at " << __FILE__ << ":"        \
                      << __LINE__ << ": " << #expr << "\n";                    \
            std::abort();                                                      \
        }                                                                      \
    } while (false)
