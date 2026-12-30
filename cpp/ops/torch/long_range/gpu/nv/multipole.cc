// SPDX-License-Identifier: LGPL-3.0-or-later
#include "multipole.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <limits>
#include <tuple>

#include "charge_sum.h"
#include "domain_exchange.h"
#include "graph/gpu/nv/edge_force_virial.h"

namespace deepmd::long_range {
namespace {

using Tally = LocalNodeExtent::Tally;

// Geometry and field collectives exchange only the owned prefix. Every
// output retains the input row extent, with an identically zero tail.
at::Tensor output_rows(const MultipoleSystem& sys, int width) {
  auto out = at::empty({sys.rows, width}, sys.coord.options());
  if (sys.rows > sys.owners) {
    out.slice(0, sys.owners).zero_();
  }
  return out;
}

}  // namespace

at::Tensor MultipoleSystem::gather(const at::Tensor& local) const {
  return distributed() ? gather_domain_rows(communicator, local).first : local;
}

void MultipoleSystem::sum(double* values, int64_t count) const {
  if (distributed()) {
    auto buffer = workspace_view(values, {count}, coord.options());
    sum_over_domains(communicator, buffer, buffer);
  }
}

at::Tensor MultipoleOperator::source_rows(const at::Tensor& source) const {
  const auto& sys = *system_;
  TORCH_CHECK(
      at::cuda::getCurrentCUDAStream(sys.coord.get_device()) == sys.stream,
      "multipole_sum: a prepared field belongs to its CUDA stream");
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
    // Gathered rows already belong to the snapshot. A local source can
    // point into a reusable producer buffer and needs its own storage.
    state.local = state.partners.defined()
                      ? state.partners.narrow(0, sys.first, sys.owners)
                      : rows.clone();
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
  // The direct solve needs an exchange of the left operand on all
  // domains as soon as any of them differentiates the bilinear form.
  if (system_->distributed() || LocalNodeExtent::forces(system_->tally)) {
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
  if (LocalNodeExtent::forces(sys.tally)) {
    output.derivative = output_rows(sys, 4);
  }
  if (LocalNodeExtent::forces(sys.work())) {
    terms.force = output_rows(sys, 3);
  }
  if (LocalNodeExtent::stress(sys.work())) {
    terms.frame_virial = at::empty({sys.frames, 9}, sys.coord.options());
    if (sys.tally == Tally::Atomic) {
      terms.atom_virial = output_rows(sys, 9);
    }
  }
  solve(source, left, nullptr, output);
  if (!LocalNodeExtent::forces(sys.tally)) {
    terms.force.reset();
  }
  if (!LocalNodeExtent::stress(sys.tally)) {
    terms.frame_virial.reset();
  }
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
    CanonicalWorkspace* storage,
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
  TORCH_CHECK(
      !box || (box->device().is_cpu() && box->scalar_type() == at::kDouble &&
               box->dim() == 2 && box->size(0) == frames && box->size(1) == 9),
      "multipole_sum: box must be CPU float64 with shape (F, 9)");
  TORCH_CHECK(coefficient.device() == coord.device() &&
                  coefficient.scalar_type() == at::kDouble &&
                  coefficient.dim() == 1,
              "multipole_sum: coefficient must be a float64 vector "
              "on the coordinate device");
  validate_kernel(coefficient, kernel);

  const c10::cuda::CUDAGuard guard(coord.device());
  auto sys = std::make_shared<MultipoleSystem>();
  sys->frames = frames;
  sys->rows = coord.size(0);
  sys->communicator = communicator;
  sys->domains = domain_count(communicator);
  sys->rank = sys->distributed() ? domain_rank(communicator) : 0;
  TORCH_CHECK(!sys->distributed() || frames == 1,
              "multipole_sum: a partitioned system requires one frame");
  const auto prefix = domain_rows(communicator);
  TORCH_CHECK(prefix <= sys->rows,
              "multipole_sum: the prepared partition exceeds the node axis");
  sys->owners = frames == 0 ? 0 : prefix < 0 ? sys->rows : prefix;
  sys->coord = coord.narrow(0, 0, sys->owners).contiguous();
  sys->coefficient = coefficient.contiguous();
  sys->kernel = kernel;
  sys->stream = at::cuda::getCurrentCUDAStream();
  sys->tally = tally;
  sys->storage = storage;
  if (periodic_frames(box)) {
    TORCH_CHECK(
        order >= 2 && order <= 12 && spacing > 0.0 && std::isfinite(spacing),
        "multipole_sum: periodic frames require spline order 2 to 12 "
        "and finite positive spacing");
    sys->box = box->contiguous();
    sys->order = order;
    sys->spacing = spacing;
  }

  // Counts and masks can change at graph replay. Intersect on the
  // submitting stream, without a host read of a device extent.
  const auto mask = node_mask.narrow(0, 0, sys->owners);
  auto count = n_node_per_frame;
  if (frames > 1) {
    sys->offsets = offsets.defined()
                       ? offsets.clamp(0, sys->owners)
                       : frame_row_pointer(n_node_per_frame, sys->owners);
    count = sys->offsets.narrow(0, frames, 1);
  }
  sys->mask = frames ? mask & (at::arange(sys->owners, count.options()) < count)
                     : at::zeros_like(mask);
  sys->first = 0;
  if (sys->distributed()) {
    auto packet = at::cat({sys->coord, sys->mask.unsqueeze(1)}, 1);
    auto [rows, first] = gather_domain_rows(communicator, packet);
    sys->first = first;
    sys->partner_coord = rows.slice(1, 0, 3).contiguous();
    sys->partner_mask = rows.select(1, 3).to(at::kBool);
  } else {
    sys->partner_coord = sys->coord;
    sys->partner_mask = sys->mask;
  }
  sys->partners = sys->partner_coord.size(0);
  return sys->box.defined() ? make_multipole_mesh(std::move(sys))
                            : make_multipole_direct(std::move(sys));
}

TORCH_LIBRARY_IMPL(deepmd, CUDA, library) {
  library.impl(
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
