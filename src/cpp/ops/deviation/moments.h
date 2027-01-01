// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define DEEPMD_DEVIATION_INLINE __host__ __device__ inline
#else
#define DEEPMD_DEVIATION_INLINE inline
#endif

namespace deepmd::deviation {

// Normalized element strides for frame-major arrays. A single row axis has
// one site per frame and zero site stride, including flat lists of owners.
struct Strides {
  uint64_t frame, site;

  DEEPMD_DEVIATION_INLINE uint64_t offset(uint64_t f, uint64_t i) const {
    return f * frame + i * site;
  }
};

template <class T>
struct Rows {
  T* data;
  Strides strides;

  DEEPMD_DEVIATION_INLINE T& at(uint64_t f, uint64_t i) const {
    return data[strides.offset(f, i)];
  }
};

struct Member {
  const void* data;
  Strides rows;
  uint64_t matrix_row, component;
  bool single;

  DEEPMD_DEVIATION_INLINE double read(uint64_t start, int k) const {
    const auto index = start + (k / 3) * matrix_row + (k % 3) * component;
    return single ? static_cast<const float*>(data)[index]
                  : static_cast<const double*>(data)[index];
  }
};

struct Comparison {
  uint64_t rows, sites, member_count;
  double level;
  Rows<const int64_t> atom_counts;
  Rows<const uint8_t> selection;
  Rows<double> values;
  Rows<uint8_t> valid;
};

template <int Width>
struct Moments {
  double mean[Width];
  double squared;

  // Welford's recurrence accumulates the squared Euclidean distance over
  // components before dividing by the member count. For a tensor the
  // distance includes both off-diagonal entries of each pair.
  DEEPMD_DEVIATION_INLINE bool add(const Member& member,
                                   uint64_t index,
                                   uint64_t frame,
                                   uint64_t site,
                                   int64_t atoms) {
    const auto start = member.rows.offset(frame, site);
    double increment = 0.;
    for (int k = 0; k < Width; ++k) {
      const double value = member.read(start, k) / atoms;
      if (!std::isfinite(value)) {
        return false;
      }
      if (!index) {
        mean[k] = value;
        continue;
      }
      const double delta = value - mean[k];
      mean[k] += delta / (index + 1);
      increment += delta * delta;
    }
    squared += increment * (static_cast<double>(index) / (index + 1));
    return true;
  }

  DEEPMD_DEVIATION_INLINE double result(uint64_t count, double level) const {
    const double distance = std::sqrt(squared / count);
    if (!level) {
      return distance;
    }
    double norm = 0.;
    for (int k = 0; k < Width; ++k) {
      norm = std::hypot(norm, mean[k]);
    }
    return distance / (norm + level);
  }
};

template <int Width>
void compare_cpu(const Comparison& input,
                 const Member* members,
                 const char* quantity);

#ifdef DEEPMD_TORCH_HAS_CUDA
void compare_cuda(const Comparison& input,
                  const Member* members,
                  int width,
                  int32_t* error_flag,
                  void* stream);
#endif

}  // namespace deepmd::deviation

#undef DEEPMD_DEVIATION_INLINE
