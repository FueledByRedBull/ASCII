#pragma once

namespace ascii {
namespace input {

void setup_nonblocking_stdin();
void restore_stdin();
int read_key();
bool is_interactive();

struct StdinGuard {
    explicit StdinGuard(bool enabled);
    ~StdinGuard();
    StdinGuard(const StdinGuard&) = delete;
    StdinGuard& operator=(const StdinGuard&) = delete;
};

}  // namespace input
}  // namespace ascii
