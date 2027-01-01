// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Both schemas are available in every build. Only CUDA-enabled PyTorch
// builds register the implementations, so callers can distinguish a missing
// operator library from a missing device kernel.
//
// Shared frame and domain conventions
//
// Frames occupy the leading sum(n_node_per_frame) <= N rows of the float64
// coordinates r_i. The caller ensures this bound. A row is active when it
// belongs to a frame and node_mask is true. Padding contributes nothing.
// Atomic energies sum to the frame energy. Virials use row-major order
// with the force index first.
//
// Omit box or pass all-zero cells for open boundaries. A batch cannot mix
// open and periodic frames. A box is a CPU float64 matrix of shape (F, 9).
// Each row holds a cell in row-major order with one lattice vector per row.
// For each lattice vector a, the smallest even size at least
// ceil(|a| / spacing) with no prime factor above 7 defines the FFT length.
// Smooth particle-mesh Ewald sums use B-splines of the requested order.
// For CUDA graph capture, first evaluate eagerly with the same device,
// mesh, channel count, order, transform and frequency partition. Use a
// contiguous pinned box, keep its address valid through the last replay
// and preserve the mesh sizes. The stream reads pinned cells in place.
// Wait for it to finish before modifying those cells.
//
// Kernel 0 uses K(r) = erf(alpha r) / r, with alpha in coefficient.
// Kernel 1 uses K(r) = sum_k a_k 2^(-c_k r^2), c_k = log2(e)/(2 sigma_k^2).
// The float64 coefficient vector stores all amplitudes before all rates.
//
// The communicator is a one-element int64 CPU tensor holding the address
// of the caller's MPI_Comm or zero for a single domain. Multiple ranks
// decompose a single frame. Each rank contributes its active owners to
// the shared sum and receives their outputs and share of the frame virial.
//
// Open frames split each pair virial equally between its endpoints. In a
// periodic frame with n_f active rows, W_f = -dE / d(strain). Each active
// row receives its force moment plus an equal share of the remainder,
//
//   W_i = F_i (x) r_i + (W_f - sum_{j in f} F_j (x) r_j) / n_f.

#include <torch/library.h>

#include "ops/registration.h"

void deepmd::define_long_range(torch::Library& library) {
  // latent_charge_sum
  //
  // The network supplies C float32 charge channels c_i. With w_i = 1 on
  // active rows and 0 elsewhere, q_i = w_i c_i. A channel index ch >= 0
  // shifts that channel to the frame target Q_f from float64 total_charge.
  // A value of -1 leaves all channels unconstrained.
  //
  //   q_i^ch = w_i (c_i^ch - s_f)
  //   s_f = (sum_{j in f} w_j c_j^ch - Q_f) / max(n_f, 1)
  //
  // Open frames use the direct sum with d_ij = r_i - r_j and r_ij = |d_ij|.
  //
  //   phi_i = prefactor * sum_{j != i} q_j K(r_ij)
  //   F_i = -prefactor * sum_{j != i} (q_i . q_j) K'(r_ij) / r_ij * d_ij
  //   W_i = -prefactor / 2 * sum_{j != i} (q_i . q_j) K'(r_ij) / r_ij
  //         * d_ij (x) d_ij
  //
  // Each periodic frame uses its own mesh to sum over cell images, then
  // subtracts the self potential prefactor * K(0) q_i. CUDA rounds each
  // contribution to the mesh to the nearest multiple of 2^-40 e. Each
  // contribution and the sum at each mesh point per channel must lie
  // in [-2^23, 2^23) e.
  //
  // With m_f the mean potential of the constrained channel over the active
  // rows, the outputs are float32 except for the float64 atomic energies.
  //
  //   atom_energy_i      = q_i . phi_i / 2
  //   charge_gradient_ic = dE / dc_ic = w_i (phi_ic - [c = ch] m_f)
  //   force_i            = -dE / dr_i
  //   atom_virial_i      = W_i
  //   virial_f           = sum_{i in f} W_i
  //
  // Forces and virials hold the charges fixed. The caller propagates the
  // charge gradient through the charge network.
  library.def(
      "latent_charge_sum(Tensor coord, Tensor charge, Tensor node_mask, "
      "Tensor n_node_per_frame, Tensor total_charge, Tensor? box, "
      "Tensor coefficient, Tensor communicator, int kernel, int channel, "
      "float prefactor, int order, float spacing) -> "
      "(Tensor atom_energy, Tensor charge_gradient, Tensor force, "
      "Tensor atom_virial, Tensor virial)");

  // multipole_sum
  //
  // External sources X_i = (q_i, p_i) are Cartesian float64 rows without
  // a charge constraint. A maps them to (phi, -E) at unit prefactor.
  // Periodic frames share a mesh using the largest FFT length along
  // each axis of the batch. The zero mode and Nyquist planes are omitted.
  //
  // Without a left source the energy is X^T A X / 2. With L it is L^T A X,
  // assigning L_i . (A X)_i to row i. Both return A X. For L^T A X this
  // is the derivative with respect to L. The derivative with respect to X
  // is A^T L. Force and virial differentiate the given energy at fixed
  // Cartesian moments. All outputs use float64.
  library.def(
      "multipole_sum(Tensor coord, Tensor source, Tensor node_mask, "
      "Tensor n_node_per_frame, Tensor? box, Tensor coefficient, "
      "Tensor communicator, int kernel, int order, float spacing, "
      "Tensor? left=None) -> (Tensor atom_energy, Tensor field, Tensor force, "
      "Tensor atom_virial, Tensor virial)");
}

// Inference operators expose their derivatives explicitly.
void deepmd::register_long_range_autograd(torch::Library& library) {
  library.impl("latent_charge_sum", torch::CppFunction::makeFallthrough());
  library.impl("multipole_sum", torch::CppFunction::makeFallthrough());
}
