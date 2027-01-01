// SPDX-License-Identifier: LGPL-3.0-or-later
#include "field.h"

#include <c10/cuda/CUDAStream.h>

#include <limits>
#include <utility>

#include "device/nv/graph/frames/frame.h"
#include "device/nv/long_range/field/coefficients.h"
#include "device/nv/long_range/mesh/order.h"

namespace deepmd::long_range::training {

void check_tensor(const at::Tensor& tensor,
                  at::Device device,
                  at::ScalarType dtype,
                  at::IntArrayRef shape,
                  const char* name) {
  TORCH_CHECK(tensor.defined(), "Missing ", name);
  TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype &&
                  tensor.is_contiguous() && tensor.sizes() == shape,
              "Expected contiguous ", name, " of shape ", shape, " and type ",
              dtype, " on ", device, ", got ", tensor.sizes(), " ",
              tensor.options());
}

void Jet::check(const at::Tensor& like,
                at::IntArrayRef shape,
                bool tangent,
                const char* name) const {
  check_tensor(v, like.device(), like.scalar_type(), shape, name);
  TORCH_CHECK(d.defined() == tangent, "Expected ", name,
              tangent ? " with a tangent plane" : " without a tangent plane");
  if (tangent) {
    check_tensor(d, like.device(), like.scalar_type(), shape, name);
  }
}

void FieldBatch::check_sources(const Jet& x, const Jet* primal) const {
  const auto rows = mask.numel();
  const bool tangent = x.d.defined();
  x.check(coefficient, {rows, 4}, tangent, "field input");
  if (primal) {
    primal->check(coefficient, {rows, 4}, tangent, "field primal");
  }
}

namespace {

void bind_geometry(FieldBatch& batch,
                   at::TensorList geometry,
                   at::IntArrayRef config) {
  const auto grid = config[1];
  TORCH_CHECK((grid == 0 && geometry.size() == 3) ||
                  (grid == 1 && geometry.size() == 8) ||
                  (grid == 2 && geometry.size() == 7),
              "Invalid multipole grid ", grid, " with ", geometry.size(),
              " geometry tensors");
  const auto input = [&](size_t index, at::ScalarType dtype,
                         at::IntArrayRef shape, const char* name) {
    check_tensor(geometry[index], batch.mask.device(), dtype, shape, name);
    return geometry[index];
  };
  const auto pairs = geometry[2].numel();
  batch.pair_index = input(0, at::kLong, {2, pairs}, "pair index");
  batch.pair_vector = input(1, at::kDouble, {pairs, 3}, "pair vectors");
  batch.pair_mask = input(2, at::kBool, {pairs}, "pair mask");
  if (grid == 0) {
    return;
  }

  const auto frames = batch.counts.numel();
  batch.coord = input(3, at::kDouble, {batch.mask.numel(), 3}, "coordinates");
  batch.volume = input(4, at::kDouble, {frames}, "volume");
  if (grid == 1) {
    TORCH_CHECK(geometry[5].dim() == 4 && geometry[7].dim() == 2,
                "Expected a rank-4 wave grid and a rank-2 node slot table");
    const auto blocks = geometry[5].size(1), points = geometry[5].size(2);
    batch.wave =
        input(5, at::kDouble, {frames, blocks, points, 3}, "wave vectors");
    batch.wave_mask =
        input(6, at::kBool, {frames, blocks, points}, "wave mask");
    batch.slot =
        input(7, at::kLong, {frames, geometry[7].size(1)}, "node slots");
    return;
  }

  batch.box = input(5, at::kDouble, {frames, 3, 3}, "box");
  batch.periodic = input(6, at::kBool, {frames}, "periodic mask");
  batch.order = pme::spline_order(config[2]);
  for (size_t axis = 0; axis < batch.mesh.size(); ++axis) {
    const auto size = config[3 + axis];
    TORCH_CHECK(
        size >= 2 && size % 2 == 0 && size <= std::numeric_limits<int>::max(),
        "Invalid mesh dimension ", size, " on axis ", axis);
    batch.mesh[axis] = static_cast<int>(size);
  }
}

}  // namespace

std::unique_ptr<Field> prepare_field(FieldBatch& batch,
                                     at::TensorList geometry,
                                     at::IntArrayRef config) {
  TORCH_CHECK(config.size() == 6,
              "Expected six multipole configuration values");
  const auto device = batch.mask.device();
  const auto nodes = batch.mask.numel(), frames = batch.counts.numel();
  TORCH_CHECK(device.is_cuda() && frames > 0 &&
                  frames < std::numeric_limits<int>::max() &&
                  nodes < std::numeric_limits<int>::max(),
              "Invalid CUDA field with ", frames, " frames and ", nodes,
              " nodes on ", device);
  check_tensor(batch.mask, device, at::kBool, {nodes}, "node mask");
  check_tensor(batch.counts, device, at::kLong, {frames}, "node counts");
  check_tensor(batch.frame, device, at::kLong, {nodes}, "frame index");
  check_tensor(batch.coefficient, device, at::kDouble,
               {batch.coefficient.numel()}, "kernel coefficients");
  batch.gaussians = validate_kernel(config[0], batch.coefficient.numel());
  batch.kernel = static_cast<int>(config[0]);
  bind_geometry(batch, geometry, config);

  batch.stream = c10::cuda::getCurrentCUDAStream(device.index());
  batch.offsets = counts_to_offsets(batch.counts, nodes);

  if (config[1] == 0) {
    return direct_field(batch);
  }
  auto lattice = config[1] == 1 ? reciprocal_field(batch) : mesh_field(batch);
  // A nonempty pair axis can contain masked guards alongside either topology.
  if (!batch.pair_mask.numel()) {
    return lattice;
  }
  return direct_field(batch, std::move(lattice));
}

}  // namespace deepmd::long_range::training
