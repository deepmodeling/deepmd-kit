// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// Contract network and environment derivatives into forces with shape
// (nframes, nall, 3), including ghosts. Each slot in nlist[nframes,nloc,nnei]
// has four angular (A) or one radial (R) components in net_deriv. in_deriv
// has three Cartesian derivatives per component. Negative indices mark
// padding, whose coordinate derivatives must be zero.
template <typename FPTYPE>
void prod_force_a_cpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes);

/**
 * @brief Process a contiguous range of flattened frame-center rows.
 *
 * Each call clears the entire force buffer and processes the interval
 * [nframes * thread_start_index, nframes * (thread_start_index + thread_nloc)).
 * Neighbor contributions can reach atoms outside this range. Use separate
 * buffers per worker and sum the results.
 */
template <typename FPTYPE>
void prod_force_a_cpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes,
                      const int thread_nloc,
                      const int thread_start_index);

template <typename FPTYPE>
void prod_force_r_cpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
template <typename FPTYPE>
void prod_force_a_gpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes);

template <typename FPTYPE>
void prod_force_r_gpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd
