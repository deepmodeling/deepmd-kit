// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../../ops/core/long_range/mesh_size.h"
#include "graph/cell.h"
#include "graph/tensors.h"

namespace deepmd {
namespace runtime {

// The exported pair axis accepts two or more entries. The Python tracing
// sample uses four guards to distinguish this dynamic axis from axes of
// length two and three. Periodic frames need only the guards at runtime.
inline std::vector<torch::Tensor> buildGuardPairTopology(
    const torch::Device& device, const torch::ScalarType vec_dtype) {
  const auto options = torch::TensorOptions().device(device);
  return {torch::zeros({2, 2}, options.dtype(torch::kInt64)),
          torch::zeros({2, 3}, options.dtype(vec_dtype)),
          torch::zeros({2}, options.dtype(torch::kBool))};
}

/**
 * @brief Build the all-pairs topology a long-range module of the graph lower
 * reads.
 *
 * Each unordered pair appears once as ``[src, dst]`` with ``src < dst`` and
 * displacement ``r_src - r_dst``. Two masked guard pairs preserve the minimum
 * extent of the exported pair axis. The model-level pair exclusion is
 * applied to the mask, as it is to the neighbor graph.
 *
 * @param coord Node positions, shape ``(N, 3)``, float64, on the model device.
 * @param atype Node types, shape ``(N,)``, int64.
 * @param type_mask_table Device keep table of the pair exclusion, or an
 * undefined tensor when the model excludes no pair.
 * @param ntypes Number of atom types.
 * @param vec_dtype Precision of the pair vectors, that of the edge vectors of
 * the artifact.
 * @return ``{pair_index (2, P + 2) int64, pair_vec (P + 2, 3), pair_mask
 * (P + 2,) bool}``.
 */
inline std::vector<torch::Tensor> buildAllPairsTopology(
    const torch::Tensor& coord,
    const torch::Tensor& atype,
    const torch::Tensor& type_mask_table,
    const int ntypes,
    const torch::ScalarType vec_dtype) {
  const std::int64_t node_count = coord.size(0);
  const auto index_options =
      torch::TensorOptions().dtype(torch::kInt64).device(coord.device());
  const auto mask_options =
      torch::TensorOptions().dtype(torch::kBool).device(coord.device());
  const torch::Tensor index =
      torch::triu_indices(node_count, node_count, 1, index_options);
  const torch::Tensor vec = (coord.index_select(0, index.select(0, 0)) -
                             coord.index_select(0, index.select(0, 1)))
                                .to(vec_dtype);
  const torch::Tensor mask =
      applyPairExclusion(index, torch::ones({index.size(1)}, mask_options),
                         atype, type_mask_table, ntypes);
  const auto guard = buildGuardPairTopology(coord.device(), vec_dtype);
  return {torch::cat({index, guard[0]}, 1), torch::cat({vec, guard[1]}),
          torch::cat({mask, guard[2]})};
}

/**
 * @brief Return the FFT mesh dimensions along the cell's lattice vectors.
 *
 * @param box The row-major cell, the rows its lattice vectors, nine values in
 * the length unit of the model.
 * @param spacing The largest mesh spacing, in the length unit of the model.
 * @throw deepmd::deepmd_exception If the requested size before FFT rounding
 * is not below 2^20 points per axis.
 */
inline std::array<std::int64_t, 3> meshDims(const std::vector<double>& box,
                                            const double spacing) {
  std::array<std::int64_t, 3> dims = {};
  for (int d = 0; d < 3; ++d) {
    dims[d] = long_range::mesh_axis_size(
        box.data() + 3 * d, spacing, [](const std::string& message) {
          throw deepmd::deepmd_exception(message);
        });
  }
  return dims;
}

/**
 * @brief Build the mesh topology a periodic long-range module of the graph
 * lower reads.
 *
 * ``meshDims`` sets the mesh dimensions for one periodic frame. An open
 * frame uses the identity cell, a minimal mesh and a false periodic mask.
 *
 * @param coord Node positions, shape ``(N, 3)``, on the model device.
 * @param box The row-major cell, the rows its lattice vectors, nine values in
 * the length unit of the model, or empty for a non-periodic frame.
 * @param spacing The largest mesh spacing, in the length unit of the model.
 * @param dtype Precision of the geometry, that of the edge vectors.
 * @return ``{box (1, 3, 3), volume (1,), coord (N, 3), strain (1, 3, 3),
 * mask (1,) bool, mode_1 (n1,), mode_2 (n2,), mode_3 (n3,)}``.
 */
inline std::vector<torch::Tensor> buildMeshTopology(
    const torch::Tensor& coord,
    const std::vector<double>& box,
    const double spacing,
    const torch::ScalarType dtype) {
  const auto options =
      torch::TensorOptions().dtype(dtype).device(coord.device());
  const bool periodic = !box.empty();
  std::array<double, 9> cell = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  std::array<std::int64_t, 3> dims = {2, 2, 2};
  if (periodic) {
    for (int k = 0; k < 9; ++k) {
      cell[k] = box[k];
    }
    dims = meshDims(box, spacing);
  }
  const double volume = std::abs(deepmd::detail::cell_determinant(cell.data()));
  // The copy detaches the tensor from the local array, which a conversion
  // to float64 on the host would alias.
  const auto cell_tensor =
      torch::from_blob(cell.data(), {1, 3, 3}, torch::kFloat64)
          .to(options, /*non_blocking=*/false, /*copy=*/true);
  std::vector<torch::Tensor> fields = {
      cell_tensor, torch::full({1}, volume, options), coord.to(dtype),
      torch::zeros({1, 3, 3}, options),
      torch::full({1}, periodic, options.dtype(torch::kBool))};
  for (const std::int64_t n : dims) {
    // The integer frequencies of an axis of n points, in FFT order.
    const auto m = torch::arange(n, options);
    fields.push_back(torch::where(m > n / 2, m - n, m));
  }
  return fields;
}

}  // namespace runtime
}  // namespace deepmd
