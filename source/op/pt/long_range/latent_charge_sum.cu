// SPDX-License-Identifier: LGPL-3.0-or-later
//
// CUDA entry of deepmd::latent_charge_sum (schema and formulas in ops.cc).
//
// A call evaluates its frames by the direct sum when they carry no cell and
// by the mesh sum when they do (charge_sum.h). Across the domains of a
// decomposed system, the ranks gather the positions and charges of the charged
// nodes of every domain into one frame, in rank order (domain_exchange.h), and
// each rank evaluates its own charged nodes against that frame; the outputs
// return to the node axis of the rank, where the nodes it does not own carry
// no charge.

#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "charge_sum.h"
#include "domain_exchange.h"

namespace {

using deepmd::LocalNodeExtent;
using deepmd::long_range::ChargeSumOutputs;
using deepmd::long_range::kLes;
using deepmd::long_range::kMaxChannels;
using deepmd::long_range::kMaxGaussians;
using deepmd::long_range::kSog;

// The evaluation of the frames, by the direct or the mesh sum, of the owner
// nodes [owner_begin, owner_begin + owner_count), which are every node or lie
// in a single frame. ``box`` is defined for periodic frames only. Without
// nodes or frames the outputs are zero.
struct Evaluation {
  const torch::Tensor& box;
  const torch::Tensor& coefficient;
  int64_t kernel;
  int64_t channel;
  double prefactor;
  int64_t order;
  double spacing;
  bool periodic;
  LocalNodeExtent::Tally tally;
  deepmd::CanonicalWorkspace* storage;

  ChargeSumOutputs operator()(const torch::Tensor& coord,
                              const torch::Tensor& charge,
                              const torch::Tensor& node_mask,
                              const torch::Tensor& n_node_per_frame,
                              const torch::Tensor& total_charge,
                              int owner_begin,
                              int owner_count,
                              const torch::Tensor* communicator) const {
    const int64_t frame_count = n_node_per_frame.size(0);
    if (coord.size(0) == 0 || frame_count == 0) {
      auto result = deepmd::long_range::charge_outputs(charge, owner_count,
                                                       frame_count, tally);
      auto& [energy, gradient, force, atomic, global] = result;
      for (const auto& output : {energy, gradient, force, atomic, global}) {
        if (output.defined()) {
          output.zero_();
        }
      }
      return result;
    }
    TORCH_CHECK(
        (owner_begin == 0 && owner_count == coord.size(0)) || frame_count == 1,
        "latent_charge_sum: owners other than every node lie in one "
        "frame");
    if (periodic) {
      return deepmd::long_range::mesh_sum(
          coord, charge, node_mask, n_node_per_frame, total_charge, box,
          coefficient, kernel, channel, prefactor, order, spacing, owner_begin,
          owner_count, communicator, tally, storage);
    }
    return deepmd::long_range::direct_sum(
        coord, charge, node_mask, n_node_per_frame, total_charge, coefficient,
        kernel, channel, prefactor, owner_begin, owner_count, communicator,
        tally, storage);
  }
};

// Evaluates the frame of a system decomposed into the domains of
// ``communicator``, of which this rank holds one: its charged nodes are its
// owners, the charged nodes of every domain its partners. The nodes the rank
// does not own carry no charge, and the per-frame virial is the share of its
// owners.
ChargeSumOutputs evaluate_across_domains(const Evaluation& evaluation,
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
  const auto prefix = deepmd::long_range::domain_rows(communicator);
  torch::Tensor index;
  if (prefix < 0) {
    const auto in_frame =
        torch::arange(node_count, n_node_per_frame.options()) <
        n_node_per_frame;
    index = torch::nonzero(node_mask & in_frame).squeeze(1);
  }
  const auto select = [&](const torch::Tensor& field) {
    return prefix < 0 ? field.index_select(0, index)
                      : field.narrow(0, 0, prefix);
  };
  const auto rows = prefix < 0 ? torch::cat({select(coord), select(charge)}, 1)
                               : torch::cat({select(coord), select(charge),
                                             select(node_mask).unsqueeze(1)},
                                            1);
  const auto [partners, owner_begin] =
      deepmd::long_range::gather_domain_rows(communicator, rows);
  const int64_t partner_count = partners.size(0);
  const auto partner_coord = partners.slice(1, 0, 3).contiguous();
  const auto partner_charge =
      partners.slice(1, 3, 3 + charge.size(1)).to(torch::kFloat32).contiguous();
  const auto partner_mask =
      prefix < 0 ? torch::ones({partner_count}, node_mask.options())
                 : partners.select(1, -1).to(torch::kBool);
  const auto partner_frame =
      torch::full({1}, partner_count, n_node_per_frame.options());
  const auto [owner_energy, owner_gradient, owner_force, owner_atom_virial,
              virial] =
      evaluation(partner_coord, partner_charge, partner_mask, partner_frame,
                 total_charge, static_cast<int>(owner_begin),
                 static_cast<int>(rows.size(0)), &communicator);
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
  return {restore(owner_energy), restore(owner_gradient), restore(owner_force),
          restore(owner_atom_virial), virial};
}

}  // namespace

namespace deepmd {
namespace long_range {

ChargeSumOutputs charge_outputs(const torch::Tensor& charge,
                                int64_t owners,
                                int64_t frames,
                                LocalNodeExtent::Tally tally) {
  const auto f32 = charge.options();
  const auto f64 = f32.dtype(torch::kFloat64);
  const bool forces = LocalNodeExtent::forces(tally);
  const bool atomic = tally == LocalNodeExtent::Tally::Atomic;
  return {
      torch::empty({owners, 1}, f64),
      forces ? torch::empty({owners, charge.size(1)}, f32) : torch::Tensor(),
      forces ? torch::empty({owners, 3}, f32) : torch::Tensor(),
      atomic ? torch::empty({owners, 9}, f32) : torch::Tensor(),
      LocalNodeExtent::stress(tally) ? torch::empty({frames, 9}, f64)
                                     : torch::Tensor()};
}

// Whether the frames carry cells: true when ``box`` is given and none of its
// rows is zero, false when it is absent or all of its rows are; a call that
// mixes the two is rejected.
bool periodic_frames(const c10::optional<torch::Tensor>& box) {
  if (!box.has_value()) {
    return false;
  }
  const auto cells = box->contiguous();
  const double* value = cells.data_ptr<double>();
  const int64_t frame_count = cells.size(0);
  int64_t periodic = 0;
  for (int64_t f = 0; f < frame_count; ++f) {
    periodic += std::any_of(value + 9 * f, value + 9 * (f + 1),
                            [](double entry) { return entry != 0.0; });
  }
  TORCH_CHECK(periodic == 0 || periodic == frame_count,
              "latent_charge_sum: every frame of a call is periodic, or none "
              "is");
  return periodic > 0;
}

void validate_kernel(const torch::Tensor& coefficient, int64_t kernel) {
  if (kernel == kLes) {
    TORCH_CHECK(coefficient.numel() == 1,
                "latent_charge_sum: the erf kernel takes one coefficient");
  } else if (kernel == kSog) {
    TORCH_CHECK(coefficient.numel() % 2 == 0 && coefficient.numel() > 0 &&
                    coefficient.numel() <= 2 * kMaxGaussians,
                "latent_charge_sum: the Gaussian kernel takes two "
                "coefficients per Gaussian, for at most ",
                kMaxGaussians, " Gaussians");
  } else {
    TORCH_CHECK(false, "latent_charge_sum: unknown kernel ", kernel);
  }
}

ChargeSumOutputs latent_charge_sum(torch::Tensor coord,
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
  TORCH_CHECK(n_node_per_frame.dim() == 1,
              "latent_charge_sum: n_node_per_frame must be one-dimensional");
  TORCH_CHECK(total_charge.dim() == 1 &&
                  total_charge.size(0) == n_node_per_frame.size(0) &&
                  total_charge.scalar_type() == torch::kFloat64,
              "latent_charge_sum: total_charge must be float64 with one entry "
              "per frame");
  TORCH_CHECK(
      !box.has_value() ||
          (box->device().is_cpu() && box->scalar_type() == torch::kFloat64 &&
           box->dim() == 2 && box->size(0) == n_node_per_frame.size(0) &&
           box->size(1) == 9),
      "latent_charge_sum: box must be a float64 CPU tensor with shape "
      "(F, 9)");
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
  validate_kernel(coefficient, kernel);
  TORCH_CHECK(coord.size(0) < std::numeric_limits<int>::max(),
              "latent_charge_sum: too many nodes");

  const c10::cuda::CUDAGuard guard(coord.device());
  coord = coord.contiguous();
  charge = charge.contiguous();
  node_mask = node_mask.contiguous();
  total_charge = total_charge.contiguous();
  const bool periodic = periodic_frames(box);
  const torch::Tensor cells = periodic ? box->contiguous() : torch::Tensor();
  coefficient = coefficient.contiguous();
  const Evaluation evaluation{cells, coefficient, kernel,   channel, prefactor,
                              order, spacing,     periodic, tally,   storage};
  if (deepmd::long_range::domain_count(communicator) == 1) {
    return evaluation(coord, charge, node_mask, n_node_per_frame, total_charge,
                      0, static_cast<int>(coord.size(0)), nullptr);
  }
  return evaluate_across_domains(evaluation, coord, charge, node_mask,
                                 n_node_per_frame, total_charge, communicator);
}

}  // namespace long_range
}  // namespace deepmd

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
        auto& virial = std::get<4>(result);
        virial = virial.to(torch::kFloat32);
        return result;
      });
}
