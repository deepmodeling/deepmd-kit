// SPDX-License-Identifier: LGPL-3.0-or-later
//
// CUDA entry of deepmd::latent_charge_sum (schema and formulas in ops.cc).

#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>
#include <limits>
#include <tuple>

#include "charge_sum.h"
#include "device/nv/long_range/frames/cells.h"
#include "device/nv/registration/operators.h"

namespace deepmd::long_range {

FieldResponse ChargeEvaluation::operator()(const ChargeRows& rows) const {
  if (rows.empty()) {
    return outputs(rows);
  }
  return box.defined() ? mesh_sum(rows) : direct_sum(rows);
}

FieldResponse ChargeEvaluation::outputs(const ChargeRows& rows) const {
  const int64_t frames = rows.n_node_per_frame.size(0);
  const int owners = static_cast<int>(rows.coord.size(0));
  const bool empty = rows.empty();
  const auto allocate = [empty](int64_t count, int64_t width,
                                const torch::TensorOptions& options) {
    return empty ? torch::zeros({count, width}, options)
                 : torch::empty({count, width}, options);
  };
  const auto f32 = rows.charge.options();
  const auto f64 = f32.dtype(torch::kFloat64);
  FieldResponse result;
  auto& terms = result.terms;
  terms.atom_energy = allocate(owners, 1, f64);
  if (needs_forces(tally)) {
    result.derivative = allocate(owners, rows.charge.size(1), f32);
    terms.force = allocate(owners, 3, f32);
  }
  if (needs_stress(tally)) {
    terms.frame_virial = allocate(frames, 9, f64);
    if (tally == Tally::Atomic) {
      terms.atom_virial = allocate(owners, 9, f32);
    }
  }
  return result;
}

FieldResponse latent_charge_sum(torch::Tensor coord,
                                torch::Tensor charge,
                                torch::Tensor node_mask,
                                torch::Tensor n_node_per_frame,
                                torch::Tensor total_charge,
                                c10::optional<torch::Tensor> box,
                                torch::Tensor coefficient,
                                torch::Tensor communicator,
                                int64_t kernel,
                                int64_t channel,
                                double prefactor,
                                int64_t order,
                                double spacing,
                                Tally tally) {
  TORCH_CHECK(coord.is_cuda() && charge.is_cuda() && node_mask.is_cuda() &&
                  n_node_per_frame.is_cuda() && total_charge.is_cuda() &&
                  coefficient.is_cuda(),
              "latent_charge_sum: inputs must be CUDA tensors, except box and "
              "communicator");
  TORCH_CHECK(charge.device() == coord.device() &&
                  node_mask.device() == coord.device() &&
                  n_node_per_frame.device() == coord.device() &&
                  total_charge.device() == coord.device() &&
                  coefficient.device() == coord.device(),
              "latent_charge_sum: inputs must share one device");
  TORCH_CHECK(coord.dim() == 2 && coord.size(1) == 3 &&
                  coord.scalar_type() == torch::kFloat64,
              "latent_charge_sum: coord must be float64 with shape (N, 3)");
  TORCH_CHECK(charge.dim() == 2 && charge.size(0) == coord.size(0) &&
                  charge.scalar_type() == torch::kFloat32,
              "latent_charge_sum: charge must be float32 with shape (N, C)");
  TORCH_CHECK(node_mask.dim() == 1 && node_mask.size(0) == coord.size(0) &&
                  node_mask.scalar_type() == torch::kBool,
              "latent_charge_sum: node_mask must be bool with shape (N,)");
  TORCH_CHECK(n_node_per_frame.dim() == 1 &&
                  (n_node_per_frame.scalar_type() == torch::kInt64 ||
                   n_node_per_frame.scalar_type() == torch::kInt32),
              "latent_charge_sum: n_node_per_frame must be an int32 or int64 "
              "vector");
  TORCH_CHECK(total_charge.dim() == 1 &&
                  total_charge.size(0) == n_node_per_frame.size(0) &&
                  total_charge.scalar_type() == torch::kFloat64,
              "latent_charge_sum: total_charge must be float64 with one entry "
              "per frame");
  check_local_frame(communicator);
  const auto cells = periodic_cells(box, n_node_per_frame.size(0));
  TORCH_CHECK(
      coefficient.dim() == 1 && coefficient.scalar_type() == torch::kFloat64,
      "latent_charge_sum: coefficient must be a float64 vector");
  const int64_t channels = charge.size(1);
  TORCH_CHECK(channels >= 1 && channels <= kMaxChannels,
              "latent_charge_sum: the channel count must lie in [1, ",
              kMaxChannels, "], got ", channels);
  TORCH_CHECK(channel >= -1 && channel < channels,
              "latent_charge_sum: the constrained channel must be -1 or lie "
              "in [0, ",
              channels, "), got ", channel);
  const int gaussians = validate_kernel(kernel, coefficient.numel());
  TORCH_CHECK(
      coord.size(0) < std::numeric_limits<int>::max() &&
          n_node_per_frame.size(0) < std::numeric_limits<int>::max() / 9,
      "latent_charge_sum: too many nodes or frames");

  const c10::cuda::CUDAGuard guard(coord.device());
  coord = coord.contiguous();
  charge = charge.contiguous();
  node_mask = node_mask.contiguous();
  total_charge = total_charge.contiguous();
  coefficient = coefficient.contiguous();
  const ChargeEvaluation evaluation{cells,
                                    coefficient,
                                    static_cast<int>(kernel),
                                    gaussians,
                                    static_cast<int>(channel),
                                    prefactor,
                                    order,
                                    spacing,
                                    tally};
  return evaluation({coord, charge, node_mask, n_node_per_frame, total_charge});
}

}  // namespace deepmd::long_range

void deepmd::register_cuda_charge_sum(torch::Library& cuda) {
  // The public operator always returns all five outputs.
  cuda.impl(
      "latent_charge_sum",
      [](const torch::Tensor& coord, const torch::Tensor& charge,
         const torch::Tensor& mask, const torch::Tensor& counts,
         const torch::Tensor& total, const c10::optional<torch::Tensor>& box,
         const torch::Tensor& coefficient, const torch::Tensor& communicator,
         int64_t kernel, int64_t channel, double prefactor, int64_t order,
         double spacing) {
        auto result = deepmd::long_range::latent_charge_sum(
            coord, charge, mask, counts, total, box, coefficient, communicator,
            kernel, channel, prefactor, order, spacing);
        // The standalone operator exposes the frame virial in float32.
        auto& terms = result.terms;
        return std::make_tuple(terms.atom_energy, result.derivative,
                               terms.force, terms.atom_virial,
                               terms.frame_virial.to(torch::kFloat32));
      });
}
