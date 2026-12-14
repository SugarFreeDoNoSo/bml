#pragma once
#include <stdexcept>

namespace bmlx {
inline void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
}
