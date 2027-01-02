// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>

#include <memory>
#include <optional>
#include <utility>

#include "device/nv/long_range/field/response.h"
#include "graph/tally.h"

namespace deepmd::long_range {

// Masks exclude missing nodes within frames and padding after the last frame.
struct MultipoleSystem {
  at::Tensor coord, mask, offsets, box, coefficient;
  std::int64_t rows, owners, frames;
  int kernel, gaussians, order;
  double spacing;
  cudaStream_t stream;
  Tally tally;
};

// The operator binds immutable geometry and the current CUDA stream.
// Rows are double precision (q, px, py, pz) and (phi, -Ex, -Ey, -Ez).
// All results use unit prefactor.
class MultipoleOperator {
 protected:
  struct State {
    at::Tensor local, density, samples;
  };

 public:
  // A snapshot owns its source values and the intermediates needed to
  // differentiate the field at this geometry. Snapshots may be consumed
  // repeatedly and in any order, only by the operator that produced them.
  class Saved {
    friend class MultipoleOperator;
    std::weak_ptr<const MultipoleSystem> system_;
    State state_;
  };

  virtual ~MultipoleOperator() = default;

  // Source projections and field evaluations share the same active rows,
  // frame offsets and masks.
  const MultipoleSystem& system() const { return *system_; }

  // Return A X. A plain application retains no source-dependent data.
  at::Tensor apply(const at::Tensor& source, Saved* save = nullptr);

  // Return the atomic contributions to X^T A X / 2 or L^T A X. A force
  // request also returns A X and the explicit geometry derivatives at
  // fixed Cartesian moments. For L^T A X, the returned field differentiates
  // with respect to L. The saved overload reuses apply(L, &saved).
  FieldResponse evaluate(const at::Tensor& source, const at::Tensor& left = {});
  FieldResponse evaluate(const at::Tensor& source, const Saved& left);

 protected:
  explicit MultipoleOperator(std::shared_ptr<const MultipoleSystem> system)
      : system_(std::move(system)) {}
  const std::shared_ptr<const MultipoleSystem> system_;

 private:
  at::Tensor source_rows(const at::Tensor& source) const;
  FieldResponse evaluate_rows(const at::Tensor& source, const State* left);
  virtual void solve(const at::Tensor& source,
                     const State* left,
                     State* save,
                     FieldResponse& output) = 0;
};

// Keep coordinates, cells and kernel coefficients unchanged until the
// last evaluation on the preparing stream completes.
std::unique_ptr<MultipoleOperator> prepare_multipole(
    const at::Tensor& coord,
    const at::Tensor& node_mask,
    const at::Tensor& n_node_per_frame,
    const std::optional<at::Tensor>& box,
    const at::Tensor& coefficient,
    const at::Tensor& communicator,
    std::int64_t kernel,
    std::int64_t order,
    double spacing,
    Tally tally = Tally::Atomic,
    const at::Tensor& offsets = {});

std::unique_ptr<MultipoleOperator> make_multipole_mesh(
    std::shared_ptr<const MultipoleSystem> system);
std::unique_ptr<MultipoleOperator> make_multipole_direct(
    std::shared_ptr<const MultipoleSystem> system);

}  // namespace deepmd::long_range
