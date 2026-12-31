// SPDX-License-Identifier: LGPL-3.0-or-later
//
// CUDA entry of deepmd::latent_charge_sum (schema and formulas in ops.cc).
//
// Each rank evaluates the owners of one domain against the gathered
// frame. Restore all row outputs to the local node axis, with zeros for
// inactive slots. Frame virials contain the local share of the stress.

#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>
#include <limits>
#include <tuple>

#include "cells.h"
#include "charge_sum.h"
#include "domain_exchange.h"

namespace deepmd::long_range {

FieldResponse ChargeEvaluation::operator()(const ChargeRows& rows) const {
  if (rows.empty()) {
    return outputs(rows);
  }
  TORCH_CHECK(rows.all_owned() || rows.n_node_per_frame.size(0) == 1,
              "A partial owner range requires a single frame.");
  return box.defined() ? mesh_sum(rows) : direct_sum(rows);
}

FieldResponse ChargeEvaluation::outputs(const ChargeRows& rows) const {
  const int64_t frames = rows.n_node_per_frame.size(0);
  const int owners = rows.owner_count;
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
  if (LocalNodeExtent::forces(tally)) {
    result.derivative = allocate(owners, rows.charge.size(1), f32);
    terms.force = allocate(owners, 3, f32);
  }
  if (LocalNodeExtent::stress(tally)) {
    terms.frame_virial = allocate(frames, 9, f64);
    if (tally == LocalNodeExtent::Tally::Atomic) {
      terms.atom_virial = allocate(owners, 9, f32);
    }
  }
  return result;
}

namespace {

FieldResponse evaluate_across_domains(const ChargeEvaluation& evaluation,
                                      const torch::Tensor& coord,
                                      const torch::Tensor& charge,
                                      const torch::Tensor& node_mask,
                                      const torch::Tensor& n_node_per_frame,
                                      const torch::Tensor& total_charge,
                                      const torch::Tensor& communicator) {
  TORCH_CHECK(n_node_per_frame.size(0) == 1,
              "latent_charge_sum: an evaluation across MPI ranks takes one "
              "frame, got ",
              n_node_per_frame.size(0));
  const int64_t node_count = coord.size(0);
  // The prepared partition communicates a fixed prefix, including its
  // validity bits. Arbitrary tensor callers compact their mask on the device.
  const auto prefix = domain_rows(communicator);
  const auto in_frame =
      torch::arange(node_count, n_node_per_frame.options()) < n_node_per_frame;
  const auto active = node_mask & in_frame;
  torch::Tensor index;
  if (prefix < 0) {
    index = torch::nonzero(active).squeeze(1);
  }
  const auto select = [&](const torch::Tensor& field) {
    return prefix < 0 ? field.index_select(0, index)
                      : field.narrow(0, 0, prefix);
  };
  const auto rows = prefix < 0 ? torch::cat({select(coord), select(charge)}, 1)
                               : torch::cat({select(coord), select(charge),
                                             select(active).unsqueeze(1)},
                                            1);
  const auto [partners, owner_begin] = gather_domain_rows(communicator, rows);
  const int64_t partner_count = partners.size(0);
  const auto partner_coord = partners.slice(1, 0, 3).contiguous();
  const auto partner_charge =
      partners.slice(1, 3, 3 + charge.size(1)).to(torch::kFloat32).contiguous();
  const auto partner_mask =
      prefix < 0 ? torch::ones({partner_count}, node_mask.options())
                 : partners.select(1, -1).to(torch::kBool);
  const auto partner_frame =
      torch::full({1}, partner_count, n_node_per_frame.options());
  auto result =
      evaluation({partner_coord, partner_charge, partner_mask, partner_frame,
                  total_charge, static_cast<int>(owner_begin),
                  static_cast<int>(rows.size(0)), &communicator});
  const auto restore = [&](const torch::Tensor& values) {
    if (!values.defined() || prefix == node_count) {
      return values;
    }
    auto out = torch::zeros({node_count, values.size(1)}, values.options());
    if (prefix < 0) {
      out.index_copy_(0, index, values);
    } else {
      out.narrow(0, 0, prefix).copy_(values);
    }
    return out;
  };
  auto& terms = result.terms;
  terms.atom_energy = restore(terms.atom_energy);
  result.derivative = restore(result.derivative);
  terms.force = restore(terms.force);
  terms.atom_virial = restore(terms.atom_virial);
  return result;
}

}  // namespace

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
                                LocalNodeExtent::Tally tally,
                                CanonicalWorkspace* storage) {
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
                                    tally,
                                    storage};
  if (domain_count(communicator) == 1) {
    return evaluation({coord, charge, node_mask, n_node_per_frame, total_charge,
                       0, static_cast<int>(coord.size(0)), nullptr});
  }
  return evaluate_across_domains(evaluation, coord, charge, node_mask,
                                 n_node_per_frame, total_charge, communicator);
}

}  // namespace deepmd::long_range

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  // The public operator always returns all five outputs.
  library.impl(
      "latent_charge_sum", torch::kCUDA,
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
