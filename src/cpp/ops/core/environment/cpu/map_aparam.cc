// SPDX-License-Identifier: LGPL-3.0-or-later
#include "map_aparam.h"

#include <algorithm>
#include <cstddef>

template <typename FPTYPE>
void deepmd::map_aparam_cpu(FPTYPE* output,
                            const FPTYPE* aparam,
                            const int* nlist,
                            const int& nloc,
                            const int& nnei,
                            const int& numb_aparam) {
  const std::size_t slots = std::size_t(nloc) * nnei;
  for (std::size_t slot = 0; slot < slots; ++slot) {
    const int neighbor = nlist[slot];
    auto* row = output + slot * numb_aparam;
    if (neighbor < 0) {
      std::fill_n(row, numb_aparam, FPTYPE(0));
    } else {
      std::copy_n(aparam + std::size_t(neighbor) * numb_aparam, numb_aparam,
                  row);
    }
  }
}

template void deepmd::map_aparam_cpu<double>(double* output,
                                             const double* aparam,
                                             const int* nlist,
                                             const int& nloc,
                                             const int& nnei,
                                             const int& numb_aparam);

template void deepmd::map_aparam_cpu<float>(float* output,
                                            const float* aparam,
                                            const int* nlist,
                                            const int& nloc,
                                            const int& nnei,
                                            const int& numb_aparam);
