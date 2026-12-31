// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Threaded cell-list neighbor search for the host graph builders.
//
// The cell list counts neighbors per destination, then fills the reserved
// rows. The differentiable path returns image shifts. Inference reuses
// displacements from the search and builds both CSR views.

#include <ATen/Parallel.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "group.h"

namespace deepmd {
namespace {

/// Maximum dense cell-list storage relative to the atom count.
constexpr std::int64_t kMaxCellsPerAtom = 8;

/// Lattice geometry needed to bin atoms and to enumerate candidate images.
struct CellGrid {
  /// Cell divisions along each lattice direction.
  std::int64_t divisions[3] = {1, 1, 1};
  /// Cell offsets searched along each direction.
  std::int64_t reach[3] = {0, 0, 0};
  /// Cartesian lower bound of a non-periodic grid.
  double origin[3] = {0, 0, 0};
  /// Cartesian-to-grid scale of a non-periodic grid.
  double position_scale[3] = {0, 0, 0};
  /// Row-major inverse of the lattice matrix, mapping Cartesian to fractional.
  double inverse[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  /// Row-major lattice matrix, rows being the lattice vectors.
  double lattice[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  bool periodic = false;

  // Coarsening a grid widens its slabs and preserves the search radius.
  // Bound each division before conversion and the product before allocation.
  void subdivide(const double span[3], double rcut, std::int64_t atom_count) {
    const auto limit = atom_count * kMaxCellsPerAtom;
    for (int axis = 0; axis < 3; ++axis) {
      const double desired =
          std::clamp(span[axis] / rcut, 1.0, static_cast<double>(limit));
      divisions[axis] = static_cast<std::int64_t>(desired);
    }
    while (divisions[0] > limit / divisions[1] / divisions[2]) {
      auto* largest = std::max_element(divisions, divisions + 3);
      *largest /= 2;
    }
  }

  std::int64_t count() const {
    return divisions[0] * divisions[1] * divisions[2];
  }
};

/// Invert a 3x3 row-major matrix; throws when the lattice is degenerate.
void invert3(const double* matrix, double* inverse, const char* op) {
  const double a = matrix[0], b = matrix[1], c = matrix[2];
  const double d = matrix[3], e = matrix[4], f = matrix[5];
  const double g = matrix[6], h = matrix[7], i = matrix[8];
  const double determinant =
      a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  TORCH_CHECK(std::abs(determinant) > 0.0, op,
              ": the lattice matrix is singular");
  const double scale = 1.0 / determinant;
  inverse[0] = (e * i - f * h) * scale;
  inverse[1] = (c * h - b * i) * scale;
  inverse[2] = (b * f - c * e) * scale;
  inverse[3] = (f * g - d * i) * scale;
  inverse[4] = (a * i - c * g) * scale;
  inverse[5] = (c * d - a * f) * scale;
  inverse[6] = (d * h - e * g) * scale;
  inverse[7] = (b * g - a * h) * scale;
  inverse[8] = (a * e - b * d) * scale;
}

/**
 * @brief Choose the cell divisions and the image reach for one lattice.
 *
 * A direction is divided so that each slab is at least the cutoff wide, which
 * bounds the candidate set to the immediately neighbouring cells. When the
 * lattice is thinner than the cutoff the division saturates at one and the
 * reach grows instead, so a cell smaller than the cutoff is searched over as
 * many images as it takes.
 */
CellGrid make_periodic_grid(const double* lattice,
                            std::int64_t atom_count,
                            double rcut,
                            const char* op) {
  CellGrid grid;
  grid.periodic = true;
  std::copy(lattice, lattice + 9, grid.lattice);
  invert3(lattice, grid.inverse, op);
  // The perpendicular width along a direction is the volume divided by the
  // area of the opposite face, which the inverse already encodes: the norm of
  // its corresponding column is one over that width.
  double width[3];
  for (int axis = 0; axis < 3; ++axis) {
    const double gx = grid.inverse[axis];
    const double gy = grid.inverse[3 + axis];
    const double gz = grid.inverse[6 + axis];
    width[axis] = 1.0 / std::sqrt(gx * gx + gy * gy + gz * gz);
    TORCH_CHECK(std::isfinite(width[axis]) && width[axis] > 0, op,
                ": invalid lattice width on axis ", axis);
  }
  grid.subdivide(width, rcut, atom_count);
  for (int axis = 0; axis < 3; ++axis) {
    const double slab = width[axis] / grid.divisions[axis];
    const double reach = std::ceil(rcut / slab);
    TORCH_CHECK(reach <= std::numeric_limits<std::int32_t>::max(), op,
                ": lattice image range exceeds int32 on axis ", axis);
    grid.reach[axis] = std::max<std::int64_t>(reach, 1);
  }
  return grid;
}

/**
 * @brief Build an axis-aligned grid over a non-periodic coordinate cloud.
 *
 * Cells are at least the cutoff wide, so one adjacent cell in each direction
 * contains every possible neighbour.
 */
CellGrid make_nonperiodic_grid(const double* coord,
                               const std::int64_t atom_count,
                               const double rcut) {
  CellGrid grid;
  double lower[3];
  double upper[3];
  for (int axis = 0; axis < 3; ++axis) {
    lower[axis] = coord[axis];
    upper[axis] = lower[axis];
  }
  for (std::int64_t atom = 1; atom < atom_count; ++atom) {
    for (int axis = 0; axis < 3; ++axis) {
      const double value = coord[atom * 3 + axis];
      lower[axis] = std::min(lower[axis], value);
      upper[axis] = std::max(upper[axis], value);
    }
  }

  double span[3];
  for (int axis = 0; axis < 3; ++axis) {
    span[axis] = upper[axis] - lower[axis];
    grid.origin[axis] = lower[axis];
  }
  grid.subdivide(span, rcut, atom_count);
  for (int axis = 0; axis < 3; ++axis) {
    if (grid.divisions[axis] > 1) {
      grid.position_scale[axis] =
          static_cast<double>(grid.divisions[axis]) / span[axis];
    }
    grid.reach[axis] = std::min<std::int64_t>(grid.divisions[axis] - 1, 1);
  }
  return grid;
}

/// Map one prepared coordinate to its clamped grid-cell index.
std::int64_t cell_bin(const double position,
                      const CellGrid& grid,
                      const int axis) {
  const double scaled =
      grid.periodic
          ? position * static_cast<double>(grid.divisions[axis])
          : (position - grid.origin[axis]) * grid.position_scale[axis];
  const auto bin = static_cast<std::int64_t>(std::floor(scaled));
  return std::min(std::max<std::int64_t>(bin, 0), grid.divisions[axis] - 1);
}

/// Original Cartesian positions, search bins and lattice winding numbers.
struct SearchCoordinates {
  torch::Tensor position;
  std::vector<std::int64_t> bin;
  std::vector<std::int64_t> image;
};

SearchCoordinates prepare_coordinates(const torch::Tensor& coord,
                                      const CellGrid& grid) {
  SearchCoordinates coordinates;
  coordinates.position = coord;
  const auto* position = coordinates.position.const_data_ptr<double>();
  const std::int64_t atoms = coord.size(0);
  coordinates.bin.resize(atoms * 3);
  if (grid.periodic) {
    coordinates.image.resize(atoms * 3);
  }
  at::parallel_for(0, atoms, 1024, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t atom = begin; atom < end; ++atom) {
      const double* xyz = position + atom * 3;
      for (int axis = 0; axis < 3; ++axis) {
        double value = xyz[axis];
        if (grid.periodic) {
          value = xyz[0] * grid.inverse[axis] +
                  xyz[1] * grid.inverse[3 + axis] +
                  xyz[2] * grid.inverse[6 + axis];
          const double cell = std::floor(value);
          TORCH_CHECK(cell >= -0x1p63 && cell < 0x1p63,
                      "Lattice winding number outside int64 for atom ", atom);
          coordinates.image[atom * 3 + axis] = static_cast<std::int64_t>(cell);
          value -= cell;
        }
        coordinates.bin[atom * 3 + axis] = cell_bin(value, grid, axis);
      }
    }
  });
  return coordinates;
}

/// Atoms bucketed by cell, in compressed-sparse-row form.
struct Buckets {
  std::vector<std::int64_t> start;
  std::vector<std::int32_t> atom;
  bool uniform_image = true;
};

/// Bucket atoms by cell index with a counting sort.
Buckets bucket_atoms(const SearchCoordinates& coordinates,
                     const std::int64_t atom_count,
                     const CellGrid& grid) {
  const std::int64_t cell_count = grid.count();
  std::int64_t lower[3], upper[3];
  if (grid.periodic) {
    std::copy_n(coordinates.image.begin(), 3, lower);
    std::copy_n(lower, 3, upper);
  }
  Buckets buckets;
  buckets.start.assign(cell_count + 1, 0);
  std::vector<std::int64_t> cell_of_atom(atom_count);
  for (std::int64_t atom = 0; atom < atom_count; ++atom) {
    std::int64_t index = 0;
    for (int axis = 0; axis < 3; ++axis) {
      if (grid.periodic) {
        const auto winding = coordinates.image[atom * 3 + axis];
        lower[axis] = std::min(lower[axis], winding);
        upper[axis] = std::max(upper[axis], winding);
      }
      const auto bin = coordinates.bin[atom * 3 + axis];
      index = index * grid.divisions[axis] + bin;
    }
    cell_of_atom[atom] = index;
    ++buckets.start[index + 1];
  }
  if (grid.periodic) {
    // A shift combines the winding difference with the candidate bin's wrap.
    for (int axis = 0; axis < 3; ++axis) {
      const auto span = static_cast<std::uint64_t>(upper[axis]) -
                        static_cast<std::uint64_t>(lower[axis]);
      buckets.uniform_image &= span == 0;
      TORCH_CHECK(
          span <= std::numeric_limits<std::int64_t>::max() - grid.reach[axis],
          "Lattice image differences exceed int64 on axis ", axis);
    }
  }
  for (std::int64_t cell = 0; cell < cell_count; ++cell) {
    buckets.start[cell + 1] += buckets.start[cell];
  }
  buckets.atom.resize(atom_count);
  std::vector<std::int64_t> cursor(buckets.start.begin(),
                                   buckets.start.end() - 1);
  for (std::int64_t atom = 0; atom < atom_count; ++atom) {
    buckets.atom[cursor[cell_of_atom[atom]]++] =
        static_cast<std::int32_t>(atom);
  }
  return buckets;
}

/// Enumerated candidate cell, with the lattice image its wrap implies.
struct CandidateCell {
  std::int64_t index;
  std::int64_t image[3];
};

/// Prepared search state, shared by the counting and the emitting pass.
struct PreparedSearch {
  CellGrid grid;
  SearchCoordinates coordinates;
  Buckets buckets;
  double rcut_squared = 0.0;
  std::int64_t atom_count = 0;
  /// Destination offsets, one per atom plus the total.
  std::vector<std::int64_t> row_ptr;
};

/**
 * @brief Visit every neighbour of one destination atom within the cutoff.
 *
 * The visitor receives the neighbour index, the integer image relating the two
 * original coordinates, and the Cartesian displacement. Fractional positions
 * select candidate bins only. Both search and differentiable reconstruction
 * subtract Cartesian endpoints before adding the lattice translation.
 */
template <typename Visitor>
void visit_neighbors(const std::int64_t center,
                     const PreparedSearch& prepared,
                     std::vector<CandidateCell>& candidates,
                     Visitor&& visitor) {
  const CellGrid& grid = prepared.grid;
  const SearchCoordinates& coordinates = prepared.coordinates;
  const double* position = coordinates.position.const_data_ptr<double>();
  const auto* home = coordinates.bin.data() + 3 * center;
  candidates.clear();
  for (std::int64_t da = -grid.reach[0]; da <= grid.reach[0]; ++da) {
    for (std::int64_t db = -grid.reach[1]; db <= grid.reach[1]; ++db) {
      for (std::int64_t dc = -grid.reach[2]; dc <= grid.reach[2]; ++dc) {
        const std::int64_t offset[3] = {da, db, dc};
        CandidateCell candidate{0, {0, 0, 0}};
        std::int64_t index = 0;
        bool in_bounds = true;
        for (int axis = 0; axis < 3; ++axis) {
          const std::int64_t raw = home[axis] + offset[axis];
          const std::int64_t divisions = grid.divisions[axis];
          std::int64_t bin = raw;
          if (grid.periodic) {
            // Floor division carries the wrap into the lattice image.
            std::int64_t wrap = raw / divisions;
            bin = raw % divisions;
            if (bin < 0) {
              bin += divisions;
              --wrap;
            }
            candidate.image[axis] = wrap;
          } else if (raw < 0 || raw >= divisions) {
            in_bounds = false;
            break;
          }
          index = index * divisions + bin;
        }
        if (in_bounds) {
          candidate.index = index;
          candidates.push_back(candidate);
        }
      }
    }
  }

  // In a wrapped frame, all neighbors in a bin share the same translation.
  auto translate = [&](const std::int64_t* image, double* shift) {
    for (int axis = 0; axis < 3; ++axis) {
      shift[axis] = image[0] * grid.lattice[axis] +
                    image[1] * grid.lattice[3 + axis] +
                    image[2] * grid.lattice[6 + axis];
    }
  };
  for (const CandidateCell& candidate : candidates) {
    double shift[3] = {};
    if (grid.periodic && prepared.buckets.uniform_image) {
      translate(candidate.image, shift);
    }
    const std::int64_t begin = prepared.buckets.start[candidate.index];
    const std::int64_t end = prepared.buckets.start[candidate.index + 1];
    for (std::int64_t slot = begin; slot < end; ++slot) {
      const std::int64_t neighbor = prepared.buckets.atom[slot];
      if (neighbor == center && candidate.image[0] == 0 &&
          candidate.image[1] == 0 && candidate.image[2] == 0) {
        continue;
      }
      std::int64_t relative[3];
      const auto* image = candidate.image;
      if (!prepared.buckets.uniform_image) {
        for (int axis = 0; axis < 3; ++axis) {
          relative[axis] = coordinates.image[center * 3 + axis] -
                           coordinates.image[neighbor * 3 + axis] +
                           candidate.image[axis];
        }
        image = relative;
        translate(image, shift);
      }
      double displacement[3];
      for (int axis = 0; axis < 3; ++axis) {
        displacement[axis] = position[neighbor * 3 + axis] -
                             position[center * 3 + axis] + shift[axis];
      }
      const double distance_squared = displacement[0] * displacement[0] +
                                      displacement[1] * displacement[1] +
                                      displacement[2] * displacement[2];
      if (distance_squared > prepared.rcut_squared) {
        continue;
      }
      visitor(neighbor, image, displacement);
    }
  }
}

/// Bin the atoms and count each destination's neighbours.
PreparedSearch prepare_search(const char* op,
                              const torch::Tensor& coord,
                              const torch::Tensor& cell,
                              bool periodic,
                              double rcut) {
  TORCH_CHECK(coord.device().is_cpu(), op, ": coord must be on CPU");
  TORCH_CHECK(coord.dim() == 2 && coord.size(1) == 3, op,
              ": coord must have shape (N, 3)");
  TORCH_CHECK(coord.size(0) <= std::numeric_limits<std::int32_t>::max(), op,
              ": atom indices must fit in int32");
  TORCH_CHECK(rcut > 0.0 && std::isfinite(rcut), op,
              ": rcut must be finite and positive");
  if (periodic) {
    TORCH_CHECK(cell.device().is_cpu(), op, ": cell must be on CPU");
    TORCH_CHECK(cell.dim() == 2 && cell.size(0) == 3 && cell.size(1) == 3, op,
                ": cell must have shape (3, 3)");
  }
  PreparedSearch prepared;
  prepared.atom_count = coord.size(0);
  prepared.rcut_squared = rcut * rcut;
  prepared.row_ptr.assign(prepared.atom_count + 1, 0);
  TORCH_CHECK(coord.scalar_type() == torch::kFloat64 ||
                  coord.scalar_type() == torch::kFloat32,
              op, ": coord must be float32 or float64");
  if (prepared.atom_count == 0) {
    return prepared;
  }
  const auto position = coord.to(torch::kFloat64).contiguous();
  // Projecting and scaling two endpoints independently can move their bins
  // apart at an integral cutoff-to-slab ratio. Allow for the two three-term
  // projections in candidate selection only. The distance test is unchanged.
  const auto* values = position.const_data_ptr<double>();
  double scale = rcut;
  for (std::int64_t i = 0; i < position.numel(); ++i) {
    TORCH_CHECK(std::isfinite(values[i]), op,
                ": non-finite coordinate for atom ", i / 3);
    scale = std::max(scale, std::abs(values[i]));
  }
  const double radius =
      rcut + 8 * std::numeric_limits<double>::epsilon() * scale;
  if (periodic) {
    const auto host_cell = cell.to(torch::kFloat64).contiguous();
    prepared.grid = make_periodic_grid(host_cell.const_data_ptr<double>(),
                                       prepared.atom_count, radius, op);
  } else {
    prepared.grid = make_nonperiodic_grid(values, prepared.atom_count, radius);
  }
  prepared.coordinates = prepare_coordinates(position, prepared.grid);
  prepared.buckets =
      bucket_atoms(prepared.coordinates, prepared.atom_count, prepared.grid);
  std::int64_t* row_ptr = prepared.row_ptr.data();
  at::parallel_for(0, prepared.atom_count, 1,
                   [&](std::int64_t begin, std::int64_t end) {
                     std::vector<CandidateCell> candidates;
                     for (std::int64_t center = begin; center < end; ++center) {
                       std::int64_t found = 0;
                       visit_neighbors(center, prepared, candidates,
                                       [&](std::int64_t, const std::int64_t*,
                                           const double*) { ++found; });
                       row_ptr[center + 1] = found;
                     }
                   });
  for (std::int64_t center = 0; center < prepared.atom_count; ++center) {
    row_ptr[center + 1] += row_ptr[center];
  }
  return prepared;
}

/// Walk the candidates again, handing each survivor its output slot.
template <typename Emitter>
void emit_pairs(const PreparedSearch& prepared, Emitter&& emitter) {
  at::parallel_for(
      0, prepared.atom_count, 1, [&](std::int64_t begin, std::int64_t end) {
        std::vector<CandidateCell> candidates;
        for (std::int64_t center = begin; center < end; ++center) {
          std::int64_t cursor = prepared.row_ptr[center];
          visit_neighbors(center, prepared, candidates,
                          [&](std::int64_t neighbor, const std::int64_t* image,
                              const double* displacement) {
                            emitter(cursor, center, neighbor, image,
                                    displacement);
                            ++cursor;
                          });
        }
      });
}

}  // namespace

/**
 * @brief Find every pair within a cutoff, grouped by destination atom.
 *
 * @param coord Coordinates with shape ``(N, 3)``.
 * @param cell Lattice matrix with shape ``(3, 3)``, rows being the lattice
 *   vectors. Ignored when the system is not periodic.
 * @param periodic Whether the lattice wraps.
 * @param rcut Cutoff radius.
 *
 * @return ``(destination, source, image)``: the center of each pair, its
 *   neighbour, and the integer lattice image such that
 *   ``coord[source] - coord[destination] + image @ cell`` is the displacement.
 *   Pairs are grouped by destination and destinations appear in order.
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> neighbor_search(
    torch::Tensor coord, torch::Tensor cell, bool periodic, double rcut) {
  const auto prepared =
      prepare_search("neighbor_search", coord, cell, periodic, rcut);
  const auto index_options = torch::TensorOptions().dtype(torch::kInt64);
  const std::int64_t edge_count = prepared.row_ptr[prepared.atom_count];

  torch::Tensor destination = torch::empty({edge_count}, index_options);
  torch::Tensor source = torch::empty({edge_count}, index_options);
  torch::Tensor image = torch::empty({edge_count, 3}, index_options);
  auto* destination_data = destination.data_ptr<std::int64_t>();
  auto* source_data = source.data_ptr<std::int64_t>();
  auto* image_data = image.data_ptr<std::int64_t>();
  emit_pairs(prepared,
             [&](std::int64_t slot, std::int64_t center, std::int64_t neighbor,
                 const std::int64_t* shift, const double*) {
               destination_data[slot] = center;
               source_data[slot] = neighbor;
               image_data[slot * 3] = shift[0];
               image_data[slot * 3 + 1] = shift[1];
               image_data[slot * 3 + 2] = shift[2];
             });
  return {destination, source, image};
}

/**
 * @brief Build a destination-major neighbor graph with both CSR views.
 *
 * The displacements come from the search rather than from a second gather
 * through the coordinates, and the destination grouping is structural, so the
 * destination permutation is the identity and its row pointers come from the
 * search's own counts. Only the source permutation costs a pass of its own.
 *
 * Nonempty node sets have two masked guard slots. An empty node axis
 * has no valid endpoint for a guard.
 *
 * @param coord Coordinates with shape ``(N, 3)``.
 * @param cell Lattice matrix with shape ``(3, 3)``.
 * @param periodic Whether the lattice wraps.
 * @param rcut Cutoff radius.
 * @param edge_dtype Scalar type of the returned displacements.
 *
 * @return ``(edge_index, edge_vec, edge_mask, destination_row_ptr,
 *   source_order, source_row_ptr)``.
 */
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
neighbor_graph(torch::Tensor coord,
               torch::Tensor cell,
               bool periodic,
               double rcut,
               at::ScalarType edge_dtype) {
  TORCH_CHECK(edge_dtype == torch::kFloat32 || edge_dtype == torch::kFloat64,
              "neighbor_graph: edge_dtype must be float32 or float64");
  const auto prepared =
      prepare_search("neighbor_graph", coord, cell, periodic, rcut);
  const auto node_count = prepared.atom_count;
  const std::int64_t real_edges = prepared.row_ptr[node_count];
  const std::int64_t edge_count = node_count ? real_edges + 2 : 0;

  const auto index_options = torch::TensorOptions().dtype(torch::kInt64);
  torch::Tensor edge_index = torch::zeros({2, edge_count}, index_options);
  torch::Tensor edge_vec =
      torch::zeros({edge_count, 3}, torch::TensorOptions().dtype(edge_dtype));
  torch::Tensor edge_mask =
      torch::zeros({edge_count}, torch::TensorOptions().dtype(torch::kBool));
  auto* source_data = edge_index.data_ptr<std::int64_t>();
  auto* destination_data = source_data + edge_count;
  auto* mask_data = edge_mask.data_ptr<bool>();
  float* vec_f32 =
      edge_dtype == torch::kFloat32 ? edge_vec.data_ptr<float>() : nullptr;
  double* vec_f64 =
      edge_dtype == torch::kFloat32 ? nullptr : edge_vec.data_ptr<double>();
  emit_pairs(prepared,
             [&](std::int64_t slot, std::int64_t center, std::int64_t neighbor,
                 const std::int64_t*, const double* displacement) {
               source_data[slot] = neighbor;
               destination_data[slot] = center;
               mask_data[slot] = true;
               if (vec_f32 != nullptr) {
                 vec_f32[slot * 3] = static_cast<float>(displacement[0]);
                 vec_f32[slot * 3 + 1] = static_cast<float>(displacement[1]);
                 vec_f32[slot * 3 + 2] = static_cast<float>(displacement[2]);
               } else {
                 vec_f64[slot * 3] = displacement[0];
                 vec_f64[slot * 3 + 1] = displacement[1];
                 vec_f64[slot * 3 + 2] = displacement[2];
               }
             });

  auto destination_row_ptr = torch::empty({node_count + 1}, index_options);
  std::copy(prepared.row_ptr.begin(), prepared.row_ptr.end(),
            destination_row_ptr.data_ptr<std::int64_t>());
  auto [source_order, source_row_ptr] =
      build_source_csr(edge_index, node_count, real_edges);
  return {edge_index,          edge_vec,     edge_mask,
          destination_row_ptr, source_order, source_row_ptr};
}

TORCH_LIBRARY_IMPL(deepmd, CPU, library) {
  library.impl("neighbor_search", &neighbor_search);
  library.impl("neighbor_graph", &neighbor_graph);
}

}  // namespace deepmd
