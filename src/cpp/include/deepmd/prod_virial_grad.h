// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// grad contains only the 3 x 3 frame virial gradient. For each of the
// nloc * nnei slots, write four angular (A) or one radial (R) components
// to grad_net. Negative neighbor indices mark padding.
template <typename FPTYPE>
void prod_virial_grad_a_cpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei);

template <typename FPTYPE>
void prod_virial_grad_r_cpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
template <typename FPTYPE>
void prod_virial_grad_a_gpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei);

template <typename FPTYPE>
void prod_virial_grad_r_gpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd
