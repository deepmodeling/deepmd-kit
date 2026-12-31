// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// The incoming force gradient grad has shape (nframes, nloc, 3). Each
// image j is interpreted as j % nloc. For images from copy_coord_cpu or
// copy_coord_gpu, replace nonnegative j with mapping[j] in a separate list
// for this pass. Retain image indices for the forward pass. For each (frame,
// center, neighbor) slot, grad_net has four angular (A) or one radial (R)
// components, with three Cartesian derivatives per component in env_deriv.
// Negative neighbor indices indicate padding.
template <typename FPTYPE>
void prod_force_grad_a_cpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes);

template <typename FPTYPE>
void prod_force_grad_r_cpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
template <typename FPTYPE>
void prod_force_grad_a_gpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes);

template <typename FPTYPE>
void prod_force_grad_r_gpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd
