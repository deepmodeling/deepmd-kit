// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/ATen_fwd.h>
#include <ATen/core/Tensor.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>

namespace deepmd::long_range::training {

// The tangent plane is absent outside the force-loss pullback.
struct Jet {
  at::Tensor v, d;

  void check(const at::Tensor& like,
             at::IntArrayRef shape,
             bool tangent,
             const char* name) const;
};

struct FieldBatch {
  at::Tensor mask, frame, counts, coefficient, offsets;
  at::Tensor pair_index, pair_vector, pair_mask;
  at::Tensor coord, volume;
  at::Tensor wave, wave_mask, slot;
  at::Tensor box, periodic;
  std::array<int, 3> mesh{};
  int kernel, gaussians, order;
  cudaStream_t stream;
  // Geometry seeds are dL/dF and dL/dV. Both contract negative derivatives.
  at::Tensor force_seed, virial_seed;
  // Optional accumulation targets, initialized to zero once per sweep.
  at::Tensor force, virial, coefficient_grad;

  void check_sources(const Jet& x, const Jet* primal) const;
};

// A geometry-bound symmetric map. Each application returns (A v, A d + A' v)
// where A' is the directional derivative along the negative geometry seeds.
// On the reverse sweep x carries adjoints and primal is the original input.
// The same traversal accumulates the requested geometry or kernel derivatives.
class Field {
 public:
  virtual ~Field() = default;
  virtual Jet apply(const Jet& x, const Jet* primal = nullptr) = 0;
};

void check_tensor(const at::Tensor& tensor,
                  at::Device device,
                  at::ScalarType dtype,
                  at::IntArrayRef shape,
                  const char* name);

std::unique_ptr<Field> prepare_field(FieldBatch& batch,
                                     at::TensorList geometry,
                                     at::IntArrayRef config);
std::unique_ptr<Field> direct_field(const FieldBatch& batch,
                                    std::unique_ptr<Field> lattice = {});
std::unique_ptr<Field> reciprocal_field(const FieldBatch& batch);
std::unique_ptr<Field> mesh_field(const FieldBatch& batch);

}  // namespace deepmd::long_range::training
