// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <cmath>
#include <optional>
#include <vector>

#include "geometry.h"

namespace deepmd_dpa4c {

/// Model and graph tensors shared by both directions of a descriptor scan.
struct Payload {
  torch::Tensor edge_index;
  torch::Tensor edge_mask;
  torch::Tensor destination_order;
  torch::Tensor destination_row_ptr;
  torch::Tensor atype;
  torch::Tensor table;
  // Low-rank table of the single-type and slotted scans and its expansion,
  // empty together when the descriptor carries none.
  torch::Tensor basis_table;
  torch::Tensor basis_matrix;
  torch::Tensor pair_film;
  torch::Tensor pair_mixing;
  torch::Tensor type_embedding;
  torch::Tensor readout_matrices;
  torch::Tensor coupling_meta;
  torch::Tensor coupling_entry;
  torch::Tensor coupling_value;
  torch::Tensor output_mean;
  torch::Tensor output_inv_std;
  // Native spin inputs. Empty together when the descriptor is spin free.
  torch::Tensor spin;
  torch::Tensor spin_pair;
  torch::Tensor spin_type;
  // Data edge in Å of every ordered type pair, row `center * type_count +
  // neighbor` of the type table; empty without a contact clamp.
  torch::Tensor contact_edges;
  bool canonical;
  int64_t lmax;
  double table_stride;
  double table_max;
  double rcut;
  double eps;
  double degree_floor;
  // Inner fraction of the contact clamp, in (0, 1) for a launch with edges.
  double contact_inner;
};

/// Validate the reserved trailing argument without storing it in Payload.
inline void check_split_tensors(
    const char* op,
    const std::optional<std::vector<torch::Tensor>>& split_tensors) {
  TORCH_CHECK(!split_tensors || split_tensors->empty(), op,
              ": non-empty split_tensors are not supported");
}

inline void check_shape(const char* op,
                        const char* name,
                        const torch::Tensor& tensor,
                        torch::IntArrayRef shape) {
  TORCH_CHECK(tensor.sizes() == shape, op, ": ", name, " must have shape ",
              shape, ", got ", tensor.sizes());
}

/// Check the profile before computing runtime offsets or indexing a static
/// workspace. The CUDA build can enable a subset of these valid layouts.
inline int checked_channels(const char* op, const Payload& model) {
  TORCH_CHECK(
      model.type_embedding.dim() == 2 && model.type_embedding.size(0) > 1, op,
      ": type_embedding must include a padding row and have shape "
      "(T + 1, C), got ",
      model.type_embedding.sizes());
  const int64_t channels = model.type_embedding.size(1);
  TORCH_CHECK(channels >= 8 && channels <= kMaxChannels &&
                  (channels & (channels - 1)) == 0,
              op, ": unsupported channels ", channels);
  TORCH_CHECK(model.lmax >= 2 && model.lmax <= kMaxDegree, op,
              ": lmax must be 2, 3, or 4, got ", model.lmax);
  return static_cast<int>(channels);
}

/// Validate table dimensions before any scan reads packed coefficients.
inline int check_tables(const char* op,
                        const Payload& model,
                        int channels,
                        int degree_one,
                        int coupling_count,
                        int output_width) {
  const int64_t types = model.type_embedding.size(0);
  const int64_t pairs = types * types;
  TORCH_CHECK(!model.pair_mixing.numel() || model.pair_mixing.dim() == 3, op,
              ": pair_mixing must be empty or have shape (", pairs, ", ",
              channels, ", R), got ", model.pair_mixing.sizes());
  const int64_t modes =
      model.pair_mixing.numel() ? model.pair_mixing.size(2) : 0;
  TORCH_CHECK(
      modes == 0 || modes == 2 || modes == 4 || modes == kMaxRadialModes, op,
      ": radial_modes must be 0, 2, 4, or 8, got ", modes);
  TORCH_CHECK(model.table.dim() == 2 && model.table.size(0) > 0 &&
                  model.table.size(1) == 6 * (channels + modes),
              op, ": table must have shape (intervals, ",
              6 * (channels + modes), ") with at least one interval, got ",
              model.table.sizes());
  // Both scans use float32 for radial distances and normalization.
  const auto positive = [op](const char* name, double value) {
    const float x = static_cast<float>(value);
    TORCH_CHECK(x > 0.0f && std::isnormal(x), op, ": ", name,
                " must be positive and finite in float32, got ", value);
    return x;
  };
  positive("table_stride", model.table_stride);
  positive("rcut", model.rcut);
  positive("degree_floor", model.degree_floor);
  const float eps = positive("eps", model.eps);
  TORCH_CHECK(
      std::isnormal(eps * eps), op,
      ": squared eps must be representable in float32, got eps=", model.eps);
  // Clamping inside the cutoff would keep the endpoint value but propagate
  // its slope beyond the interval where the table describes the function.
  // When rcut / stride rounds to an integer, multiplying back can place
  // the last knot one representable value below rcut.
  const double extent = model.table.size(0) * model.table_stride;
  TORCH_CHECK(std::isfinite(static_cast<float>(model.table_max)) &&
                  model.table_max >= std::nextafter(model.rcut, 0.0) &&
                  model.table_max <= extent * (1.0 + 1e-12),
              op, ": table_max must cover rcut within the ",
              model.table.size(0), " intervals of the radial table, got ",
              model.table_max, " for rcut ", model.rcut, " and stride ",
              model.table_stride);
  check_shape(op, "pair_film", model.pair_film, {pairs, channels, 2});
  if (modes) {
    check_shape(op, "pair_mixing", model.pair_mixing, {pairs, channels, modes});
  }
  check_shape(op, "readout_matrices", model.readout_matrices,
              {kReadoutMatrices, degree_one, degree_one});
  check_shape(op, "coupling_meta", model.coupling_meta,
              {coupling_count, kCouplingFields});
  TORCH_CHECK(
      model.coupling_entry.numel() == model.coupling_value.numel(), op,
      ": coupling_entry and coupling_value must have equal length, got ",
      model.coupling_entry.numel(), " and ", model.coupling_value.numel());
  TORCH_CHECK(model.output_mean.numel() == output_width &&
                  model.output_inv_std.numel() == output_width,
              op, ": output_mean and output_inv_std must each have ",
              output_width, " entries, got ", model.output_mean.numel(),
              " and ", model.output_inv_std.numel());
  if (model.contact_edges.numel()) {
    check_shape(op, "contact_edges", model.contact_edges, {pairs});
    TORCH_CHECK(model.contact_edges.scalar_type() == torch::kFloat32 &&
                    model.contact_edges.is_contiguous(),
                op, ": contact_edges must be contiguous float32");
    TORCH_CHECK(static_cast<float>(model.contact_inner) > 0.0f &&
                    static_cast<float>(model.contact_inner) < 1.0f,
                op, ": contact_inner must lie strictly between 0 and 1, got ",
                model.contact_inner);
  }
  return static_cast<int>(modes);
}

}  // namespace deepmd_dpa4c
