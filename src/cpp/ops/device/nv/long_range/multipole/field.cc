// SPDX-License-Identifier: LGPL-3.0-or-later
#include "field.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <limits>
#include <tuple>

#include "device/nv/graph/frames/frame.h"
#include "device/nv/long_range/field/coefficients.h"
#include "device/nv/long_range/frames/cells.h"
#include "device/nv/long_range/mesh/order.h"
#include "device/nv/registration/operators.h"

namespace deepmd::long_range {
namespace {

// An empty batch retains the input row extent with a zero output.
at::Tensor output_rows(const MultipoleSystem& sys, int width) {
  auto out = at::empty({sys.rows, width}, sys.coord.options());
  if (sys.rows > sys.owners) {
    out.slice(0, sys.owners).zero_();
  }
  return out;
}

}  // namespace

at::Tensor MultipoleOperator::source_rows(const at::Tensor& source) const {
  const auto& sys = *system_;
  TORCH_CHECK(
      at::cuda::getCurrentCUDAStream(sys.coord.get_device()) == sys.stream,
      "multipole_sum: evaluate the field on the CUDA stream used to prepare "
      "it.");
  TORCH_CHECK(source.device() == sys.coord.device() &&
                  source.scalar_type() == at::kDouble && source.dim() == 2 &&
                  source.size(0) == sys.rows && source.size(1) == 4,
              "multipole_sum: each source must be float64 with shape (N, 4) "
              "on the coordinate device");
  return source.narrow(0, 0, sys.owners).contiguous();
}

at::Tensor MultipoleOperator::apply(const at::Tensor& source, Saved* save) {
  const auto& sys = *system_;
  const c10::cuda::CUDAGuard guard(sys.coord.device());
  const auto rows = source_rows(source);
  FieldResponse output;
  output.derivative = output_rows(sys, 4);
  State state;
  solve(rows, nullptr, save ? &state : nullptr, output);
  if (save) {
    // A producer may reuse its source buffer before the left operand is read.
    state.local = rows.clone();
    save->state_ = std::move(state);
    save->system_ = system_;
  }
  return output.derivative;
}

FieldResponse MultipoleOperator::evaluate(const at::Tensor& source,
                                          const at::Tensor& left) {
  const c10::cuda::CUDAGuard guard(system_->coord.device());
  const auto rows = source_rows(source);
  if (!left.defined()) {
    return evaluate_rows(rows, nullptr);
  }
  State state;
  state.local = source_rows(left);
  if (needs_forces(system_->tally)) {
    FieldResponse unused;
    solve(state.local, nullptr, &state, unused);
  }
  return evaluate_rows(rows, &state);
}

FieldResponse MultipoleOperator::evaluate(const at::Tensor& source,
                                          const Saved& left) {
  TORCH_CHECK(left.system_.lock() == system_,
              "multipole_sum: the saved field belongs to another geometry");
  const c10::cuda::CUDAGuard guard(system_->coord.device());
  return evaluate_rows(source_rows(source), &left.state_);
}

FieldResponse MultipoleOperator::evaluate_rows(const at::Tensor& source,
                                               const State* left) {
  const auto& sys = *system_;
  FieldResponse output;
  auto& terms = output.terms;
  terms.atom_energy = output_rows(sys, 1);
  if (needs_forces(sys.tally)) {
    output.derivative = output_rows(sys, 4);
    terms.force = output_rows(sys, 3);
  }
  if (needs_stress(sys.tally)) {
    terms.frame_virial = at::empty({sys.frames, 9}, sys.coord.options());
    if (sys.tally == Tally::Atomic) {
      terms.atom_virial = output_rows(sys, 9);
    }
  }
  solve(source, left, nullptr, output);
  return output;
}

std::unique_ptr<MultipoleOperator> prepare_multipole(
    const at::Tensor& coord,
    const at::Tensor& node_mask,
    const at::Tensor& n_node_per_frame,
    const std::optional<at::Tensor>& box,
    const at::Tensor& coefficient,
    const at::Tensor& communicator,
    int64_t kernel,
    int64_t order,
    double spacing,
    Tally tally,
    const at::Tensor& offsets) {
  TORCH_CHECK(coord.is_cuda() && coord.scalar_type() == at::kDouble &&
                  coord.dim() == 2 && coord.size(1) == 3,
              "multipole_sum: coord must be CUDA float64 with shape (N, 3)");
  TORCH_CHECK(node_mask.device() == coord.device() &&
                  node_mask.scalar_type() == at::kBool &&
                  node_mask.dim() == 1 && node_mask.size(0) == coord.size(0),
              "multipole_sum: node_mask must be bool with shape (N,) "
              "on the coordinate device");
  TORCH_CHECK(n_node_per_frame.device() == coord.device() &&
                  n_node_per_frame.scalar_type() == at::kLong &&
                  n_node_per_frame.dim() == 1,
              "multipole_sum: n_node_per_frame must be an int64 vector "
              "on the coordinate device");
  const auto frames = n_node_per_frame.numel();
  TORCH_CHECK(frames < std::numeric_limits<int>::max() / 2 &&
                  coord.size(0) < std::numeric_limits<int>::max(),
              "multipole_sum: too many frames or nodes");
  check_local_frame(communicator);
  const auto cells = periodic_cells(box, frames);
  TORCH_CHECK(coefficient.device() == coord.device() &&
                  coefficient.scalar_type() == at::kDouble &&
                  coefficient.dim() == 1,
              "multipole_sum: coefficient must be a float64 vector "
              "on the coordinate device");
  const int gaussians = validate_kernel(kernel, coefficient.numel());

  const c10::cuda::CUDAGuard guard(coord.device());
  auto sys = std::make_shared<MultipoleSystem>();
  sys->frames = frames;
  sys->rows = coord.size(0);
  sys->owners = frames == 0 ? 0 : sys->rows;
  sys->coord = coord.narrow(0, 0, sys->owners).contiguous();
  sys->coefficient = coefficient.contiguous();
  sys->kernel = kernel;
  sys->gaussians = gaussians;
  sys->stream = at::cuda::getCurrentCUDAStream();
  sys->tally = tally;
  if (cells.defined()) {
    sys->order = pme::spline_order(order);
    pme::check_spacing(spacing);
    sys->box = cells;
    sys->spacing = spacing;
  }

  // Counts and masks can change at graph replay. Intersect on the
  // submitting stream, without a host read of a device extent.
  const auto mask = node_mask.narrow(0, 0, sys->owners);
  auto count = n_node_per_frame;
  if (frames > 1) {
    sys->offsets = offsets.defined()
                       ? offsets.clamp(0, sys->owners)
                       : counts_to_offsets(n_node_per_frame, sys->owners);
    count = sys->offsets.narrow(0, frames, 1);
  }
  sys->mask = frames ? mask & (at::arange(sys->owners, count.options()) < count)
                     : at::zeros_like(mask);
  return sys->box.defined() ? make_multipole_mesh(std::move(sys))
                            : make_multipole_direct(std::move(sys));
}

void register_cuda_multipole_sum(torch::Library& cuda) {
  cuda.impl(
      "multipole_sum",
      [](const at::Tensor& coord, const at::Tensor& source,
         const at::Tensor& mask, const at::Tensor& counts,
         const std::optional<at::Tensor>& box, const at::Tensor& coefficient,
         const at::Tensor& communicator, int64_t kernel, int64_t order,
         double spacing, const std::optional<at::Tensor>& left) {
        auto op = prepare_multipole(coord, mask, counts, box, coefficient,
                                    communicator, kernel, order, spacing);
        auto result = op->evaluate(source, left.value_or(at::Tensor()));
        auto& terms = result.terms;
        return std::make_tuple(terms.atom_energy, result.derivative,
                               terms.force, terms.atom_virial,
                               terms.frame_virial);
      });
}

}  // namespace deepmd::long_range
