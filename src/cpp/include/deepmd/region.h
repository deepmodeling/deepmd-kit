// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "utilities.h"

namespace deepmd {
namespace detail {

// A row-vector lattice has reciprocal rows (b x c, c x a, a x b) / det.
// Only the physical volume discards the sign of the determinant.
template <typename T>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline T cell_determinant(const T* cell) {
  return cell[0] * (cell[4] * cell[8] - cell[7] * cell[5]) -
         cell[1] * (cell[3] * cell[8] - cell[6] * cell[5]) +
         cell[2] * (cell[3] * cell[7] - cell[6] * cell[4]);
}

template <typename T>
inline void reciprocal_cell(T* reciprocal,
                            const T* cell,
                            T inverse_determinant) {
  cprod(cell + 3, cell + 6, reciprocal);
  cprod(cell + 6, cell, reciprocal + 3);
  cprod(cell, cell + 3, reciprocal + 6);
  for (int i = 0; i < 9; ++i) {
    reciprocal[i] *= inverse_determinant;
  }
}

}  // namespace detail

// Copies of an owning region have independent cells. Copies of a borrowed
// view retain the same host or device addresses and require the same lifetime.
template <typename FPTYPE>
struct Region {
  FPTYPE* boxt;
  FPTYPE* rec_boxt;
  /// Own two nine-element arrays in host memory.
  Region();
  /// Borrow two nine-element host or device arrays for the view lifetime.
  Region(FPTYPE* extern_boxt, FPTYPE* extern_rec_boxt);
  Region(const Region& other);
  Region& operator=(Region other);
  ~Region();

 private:
  bool self_allocated;
};

template <typename FPTYPE>
void init_region_cpu(Region<FPTYPE>& region, const FPTYPE* boxt);

template <typename FPTYPE>
FPTYPE volume_cpu(const Region<FPTYPE>& region);

template <typename FPTYPE>
void convert_to_inter_cpu(FPTYPE* ri,
                          const Region<FPTYPE>& region,
                          const FPTYPE* rp);

template <typename FPTYPE>
void convert_to_phys_cpu(FPTYPE* rp,
                         const Region<FPTYPE>& region,
                         const FPTYPE* ri);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
// The region and coordinate arrays refer to device storage.
template <typename FPTYPE>
void convert_to_inter_gpu(FPTYPE* ri,
                          const Region<FPTYPE>& region,
                          const FPTYPE* rp);

template <typename FPTYPE>
void convert_to_phys_gpu(FPTYPE* rp,
                         const Region<FPTYPE>& region,
                         const FPTYPE* ri);

template <typename FPTYPE>
void volume_gpu(FPTYPE* volume, const Region<FPTYPE>& region);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd
