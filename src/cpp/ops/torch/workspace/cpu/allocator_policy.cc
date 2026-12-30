// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Retain large heap blocks across inference steps.
//
// glibc can serve allocations above its dynamic mmap threshold from
// separate mappings, releasing them on free. Reusing heap blocks reduces
// page faults across steps at the cost of retaining more resident memory.
// Set DP_CPU_MALLOC_RETAIN=0 before loading the library to keep the existing
// allocator settings.
//
// The library initializer runs for both Python and LAMMPS clients before
// either consumer allocates the inference buffers.

#include <cstdlib>
#include <cstring>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

/// Blocks up to this size are served from the heap rather than by mmap.
constexpr int kRetainBytes = 256 << 20;

/// Apply the retention policy once, before the first large allocation.
struct AllocatorPolicy {
  AllocatorPolicy() {
#if defined(__GLIBC__)
    const char* opt_out = std::getenv("DP_CPU_MALLOC_RETAIN");
    if (opt_out != nullptr && std::strcmp(opt_out, "0") == 0) {
      return;
    }
    // Setting the threshold explicitly also disables glibc's dynamic
    // adjustment, which would otherwise creep back up to the 32 MiB cap.
    mallopt(M_MMAP_THRESHOLD, kRetainBytes);
    mallopt(M_TRIM_THRESHOLD, kRetainBytes);
#endif
  }
};

const AllocatorPolicy policy;

}  // namespace
