// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cstdlib>
#include <cstring>

#include "ops/registration.h"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace deepmd {

// Retaining heap blocks across inference steps trades resident memory for
// fewer page faults. Set DP_CPU_MALLOC_RETAIN=0 before initialization to keep
// the caller's allocator settings.
void configure_cpu_allocator() {
#if defined(__GLIBC__)
  const char* opt_out = std::getenv("DP_CPU_MALLOC_RETAIN");
  if (opt_out != nullptr && std::strcmp(opt_out, "0") == 0) {
    return;
  }
  // Explicit thresholds disable glibc's dynamic adjustment. Smaller blocks
  // use the heap instead of separate mappings released at each free.
  constexpr int retain_bytes = 256 << 20;
  mallopt(M_MMAP_THRESHOLD, retain_bytes);
  mallopt(M_TRIM_THRESHOLD, retain_bytes);
#endif
}

}  // namespace deepmd
