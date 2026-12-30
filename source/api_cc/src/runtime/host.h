// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "SimulationRegion.h"
#include "common.h"
#include "errors.h"
#include "graph_assembly.h"
#include "graph_tensors.h"
#include "neighbor_list.h"
#include "utilities.h"

namespace deepmd::runtime {

// The graph ABI reports one row per node. A folded graph already includes
// the image forces in its local rows. A distributed graph returns all ghost
// rows for reverse communication, but only its owned energies contribute.
struct FrameOutputs {
  const std::map<std::string, at::Tensor>& values;
  std::int64_t owned;
  bool reduce_owned = false;

  // Rows follow the retained input order. Only external graphs can return
  // distinct ghost rows for reverse communication.
  struct Rows {
    const std::vector<int>& indices;
    std::size_t size;
  };

  // An empty partition or a frame containing only padding has no model rows.
  template <typename T>
  static void zero(std::size_t size,
                   std::vector<ENERGYTYPE>& energy,
                   std::vector<T>& force,
                   std::vector<T>& virial,
                   std::vector<T>& atom_energy,
                   std::vector<T>& atom_virial,
                   bool atomic,
                   std::vector<T>* magnetic = nullptr) {
    energy.assign(1, 0);
    force.assign(size * 3, T{});
    virial.assign(9, T{});
    if (magnetic) {
      magnetic->assign(size * 3, T{});
    }
    if (atomic) {
      atom_energy.assign(size, T{});
      atom_virial.assign(size * 9, T{});
    }
  }

  template <typename T>
  void copy(const Rows& rows,
            std::vector<ENERGYTYPE>& energy,
            std::vector<T>& force,
            std::vector<T>& virial,
            std::vector<T>& atom_energy,
            std::vector<T>& atom_virial,
            bool atomic,
            std::vector<T>* magnetic = nullptr) const {
    if (reduce_owned) {
      copy_field(energy,
                 values.at("atom_energy").narrow(0, 0, owned).sum(at::kDouble));
    } else {
      copy_field(energy, values.at("energy"));
    }
    copy_field(virial, values.at("virial"));
    copy_rows<3>(rows, force, values.at("force"));
    if (magnetic) {
      copy_rows<3>(rows, *magnetic, values.at("force_mag"));
    }
    if (atomic) {
      copy_rows<1>(rows, atom_energy,
                   values.at("atom_energy").narrow(0, 0, owned));
      copy_rows<9>(rows, atom_virial, values.at("atom_virial"));
    }
  }

  template <typename T>
  static void copy_field(std::vector<T>& out, const at::Tensor& field) {
    const auto cpu =
        field.to(at::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
    const T* data = cpu.template data_ptr<T>();
    out.assign(data, data + cpu.numel());
  }

  template <int Width, typename T>
  static void copy_rows(const Rows& rows,
                        std::vector<T>& out,
                        const at::Tensor& field) {
    const auto count = static_cast<std::size_t>(field.numel() / Width);
    if (field.numel() % Width || count > rows.indices.size()) {
      throw deepmd_exception("Invalid atomic output shape for the graph");
    }
    if (!count) {
      out.assign(rows.size * Width, T{});
      return;
    }
    const auto cpu =
        field.to(at::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
    const T* src = cpu.template data_ptr<T>();
    if (count == rows.size) {
      out.assign(src, src + cpu.numel());
      return;
    }
    out.assign(rows.size * Width, T{});
    for (std::size_t i = 0; i < count; ++i) {
      const auto dest = static_cast<std::size_t>(rows.indices[i]) * Width;
      std::copy_n(src + i * Width, Width, out.data() + dest);
    }
  }
};

/// One directed edge: local endpoints and the extended neighbor's coordinates.
struct ReciprocalEdge {
  int center;
  int source;
  int neighbor;
};

/** Match equal-size image lists of opposite directions for one node pair.
 * Displacements are recomputed in double precision from the original
 * coordinates, avoiding edge-sized geometry storage. Their tolerance includes
 * the input rounding of all four coordinates: epsilon(Value) times their
 * absolute values bounds cancellation in two independently rounded images.
 */
template <typename Value>
inline bool reciprocal_images_match(const ReciprocalEdge* forward,
                                    const ReciprocalEdge* reverse,
                                    size_t count,
                                    const std::vector<Value>& coord) {
  const auto opposite = [&](const ReciprocalEdge& a, const ReciprocalEdge& b) {
    for (size_t axis = 0; axis < 3; ++axis) {
      const double ac = coord[3 * static_cast<size_t>(a.center) + axis];
      const double an = coord[3 * static_cast<size_t>(a.neighbor) + axis];
      const double bc = coord[3 * static_cast<size_t>(b.center) + axis];
      const double bn = coord[3 * static_cast<size_t>(b.neighbor) + axis];
      const double av = an - ac, bv = bn - bc;
      if (!std::isfinite(av) || !std::isfinite(bv)) {
        throw deepmd_exception(
            "multi-block DPA4C requires finite edge displacements");
      }
      const double eps = std::numeric_limits<Value>::epsilon();
      const double rounding = eps * std::abs(ac) + eps * std::abs(an) +
                              eps * std::abs(bc) + eps * std::abs(bn);
      if (std::abs(av + bv) >
          2e-6 * (1.0 + std::max(std::abs(av), std::abs(bv))) + rounding) {
        return false;
      }
    }
    return true;
  };
  if (std::equal(forward, forward + count, reverse, opposite)) {
    return true;
  }
  // Tolerance is not a strict ordering. Augmenting paths match images
  // one-to-one even when several candidates fit, preserving multiplicities.
  std::vector<std::vector<size_t>> adjacent(count);
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < count; ++j) {
      if (opposite(forward[i], reverse[j])) {
        adjacent[i].push_back(j);
      }
    }
  }
  std::vector<size_t> owner(count, count);
  std::function<bool(size_t, std::vector<bool>&)> augment =
      [&](size_t node, std::vector<bool>& seen) {
        for (const size_t target : adjacent[node]) {
          if (seen[target]) {
            continue;
          }
          seen[target] = true;
          if (owner[target] == count || augment(owner[target], seen)) {
            owner[target] = node;
            return true;
          }
        }
        return false;
      };
  for (size_t node = 0; node < count; ++node) {
    std::vector<bool> seen(count, false);
    if (!augment(node, seen)) {
      return false;
    }
  }
  return true;
}

/** Check the global reverse-edge contract at a single-domain list rebuild.
 * Two stable counting passes group unordered local node pairs and separate
 * their directions in linear time. Equal direction counts and
 * a one-to-one displacement match establish reciprocity, including duplicate
 * periodic images. Self-image edges match against their own negated group.
 * The topology builder validates the local-owner mapping before this check.
 * Domain-decomposed lists are checked by their producer across ranks instead.
 */
template <typename Value>
inline void check_reciprocal_nlist(const std::vector<std::vector<int>>& nlist,
                                   const std::vector<int>& centers,
                                   const std::vector<std::int64_t>& mapping,
                                   const std::vector<Value>& coord,
                                   int nloc,
                                   int nall) {
  const auto visit = [&](auto consume) {
    for (size_t row = 0; row < nlist.size() && row < centers.size(); ++row) {
      const int center = centers[row];
      if (center < 0 || center >= nloc) {
        continue;
      }
      for (const int neighbor : nlist[row]) {
        if (neighbor >= 0 && neighbor < nall) {
          consume(ReciprocalEdge{center, static_cast<int>(mapping[neighbor]),
                                 neighbor});
        }
      }
    }
  };
  const auto upper = [](const ReciprocalEdge& e) {
    return 2 * static_cast<size_t>(std::max(e.center, e.source)) +
           (e.center > e.source);
  };
  const auto lower = [](const ReciprocalEdge& e) {
    return static_cast<size_t>(std::min(e.center, e.source));
  };
  // The upper endpoint and direction form the minor key. Both histograms
  // can be counted on the original list before either scatter.
  const auto nodes = static_cast<size_t>(nloc);
  std::vector<size_t> hi(2 * nodes + 1), lo(nodes + 1);
  visit([&](const ReciprocalEdge& e) {
    ++hi[upper(e) + 1];
    ++lo[lower(e) + 1];
  });
  std::partial_sum(hi.begin(), hi.end(), hi.begin());
  std::partial_sum(lo.begin(), lo.end(), lo.begin());
  std::vector<ReciprocalEdge> edges(lo.back());
  {
    std::vector<ReciprocalEdge> by_upper(hi.back());
    visit([&](const ReciprocalEdge& e) { by_upper[hi[upper(e)]++] = e; });
    for (const auto& e : by_upper) {
      edges[lo[lower(e)]++] = e;
    }
  }
  for (size_t begin = 0; begin < edges.size();) {
    const auto endpoints =
        std::minmax(edges[begin].center, edges[begin].source);
    size_t end = begin + 1;
    while (end < edges.size() &&
           std::minmax(edges[end].center, edges[end].source) == endpoints) {
      ++end;
    }
    size_t split = begin;
    size_t count = end - begin;
    if (endpoints.first != endpoints.second) {
      while (split < end && edges[split].center == endpoints.first) {
        ++split;
      }
      count = split - begin;
    }
    if (count != end - split ||
        !reciprocal_images_match(edges.data() + begin, edges.data() + split,
                                 count, coord)) {
      throw deepmd_exception(
          "multi-block DPA4C requires a globally bidirectional graph: "
          "each edge must have a reverse edge with opposite displacement");
    }
    begin = end;
  }
}

// Cartesian CPU tensors may borrow the frame storage until evaluation ends.
template <typename T>
at::Tensor cartesian_tensor(std::vector<T>& values,
                            const torch::Device& device,
                            torch::ScalarType dtype = torch::kFloat64) {
  return torch::from_blob(values.data(),
                          {static_cast<std::int64_t>(values.size() / 3), 3},
                          c10::CppTypeToScalarType<T>::value)
      .to(device, dtype);
}

inline at::Tensor type_tensor(std::vector<int>& types,
                              std::int64_t count,
                              const torch::Device& device) {
  return torch::from_blob(types.data(), {count}, torch::kInt32)
      .to(device, torch::kInt64);
}

/**
 * @brief Derive the frame count carried by a per-atom Cartesian input.
 *
 * The standalone entry points take the frame count nowhere in their
 * signature; it is the coordinates that hold it, as a whole multiple of the
 * atom count.
 */
template <typename VALUETYPE>
int frame_count(const std::vector<VALUETYPE>& coord,
                const std::size_t atom_count) {
  if (atom_count == 0) {
    throw deepmd::deepmd_exception(
        "standalone inference requires at least one atom");
  }
  const std::size_t stride = atom_count * 3;
  if (coord.size() % stride != 0 || coord.empty()) {
    throw deepmd::deepmd_exception(
        "coord holds " + std::to_string(coord.size()) +
        " values, which is not a whole number of frames of " +
        std::to_string(atom_count) + " atoms");
  }
  if (coord.size() / stride > std::numeric_limits<int>::max()) {
    throw deepmd_exception("Frame count exceeds the supported range.");
  }
  return static_cast<int>(coord.size() / stride);
}

// A shared field keeps its original storage. A per-frame field reuses a
// single contiguous block for the duration of each synchronous evaluation.
template <typename T>
class FrameField {
 public:
  FrameField(const std::vector<T>& values,
             int nframes,
             std::size_t stride,
             const char* name,
             bool broadcast = false)
      : values_(values), stride_(stride) {
    const auto expected = static_cast<std::size_t>(nframes) * stride;
    if (!values.empty() && values.size() != expected &&
        !(broadcast && values.size() == stride)) {
      throw deepmd_exception(std::string(name) + " holds " +
                             std::to_string(values.size()) + " values but " +
                             std::to_string(nframes) + " frames require " +
                             std::to_string(expected));
    }
  }

  const std::vector<T>& read(int frame) {
    if (values_.size() <= stride_) {
      return values_;
    }
    const auto first = values_.begin() + frame * stride_;
    block_.assign(first, first + stride_);
    return block_;
  }

 private:
  const std::vector<T>& values_;
  std::size_t stride_;
  std::vector<T> block_;
};

// A standalone batch and each of its frames have the same input fields.
// Only mixed-type batches supply separate type arrays for each frame.
template <typename T>
struct FrameInputs {
  const std::vector<T>& coord;
  const std::vector<int>& atype;
  const std::vector<T>& box;
  const std::vector<T>& fparam;
  const std::vector<T>& aparam;
  const std::vector<double>& charge_spin;
  const std::vector<T>& spin;
};

template <typename T>
struct FrameResults {
  std::vector<ENERGYTYPE> energy;
  std::vector<T> force, magnetic, virial, atom_energy, atom_virial;
};

// Each frame builds its own image list. Reuse the output buffers after
// appending the folded local rows to their respective batch arrays.
template <typename T, typename Model, typename Evaluate>
void compute_frames(const Model& model,
                    int nframes,
                    const FrameInputs<T>& inputs,
                    Evaluate evaluate,
                    std::vector<ENERGYTYPE>& energy,
                    std::vector<T>& force,
                    std::vector<T>& virial,
                    std::vector<T>& atom_energy,
                    std::vector<T>& atom_virial,
                    bool atomic,
                    std::vector<T>* magnetic = nullptr) {
  const auto atoms =
      inputs.coord.size() / (3 * static_cast<std::size_t>(nframes));
  FrameField<T> xyz(inputs.coord, nframes, 3 * atoms, "coord");
  FrameField<int> types(inputs.atype, nframes, atoms, "atype", true);
  FrameField<T> cells(inputs.box, nframes, 9, "box");
  FrameField<T> frames(inputs.fparam, nframes, model.dim_fparam(), "fparam",
                       true);
  FrameField<T> sites(inputs.aparam, nframes, atoms * model.dim_aparam(),
                      "aparam", true);
  FrameField<double> states(inputs.charge_spin, nframes, model.dim_chg_spin(),
                            "charge_spin", true);
  FrameField<T> spins(inputs.spin, nframes, 3 * atoms, "spin");

  energy.clear();
  force.clear();
  virial.clear();
  if (magnetic) {
    magnetic->clear();
  }
  if (atomic) {
    atom_energy.clear();
    atom_virial.clear();
  }

  const auto append = [](auto& batch, const auto& field) {
    batch.insert(batch.end(), field.begin(), field.end());
  };
  FrameResults<T> frame;
  for (int i = 0; i < nframes; ++i) {
    const FrameInputs<T> block{xyz.read(i),    types.read(i), cells.read(i),
                               frames.read(i), sites.read(i), states.read(i),
                               spins.read(i)};
    evaluate(frame, block);
    append(energy, frame.energy);
    append(force, frame.force);
    append(virial, frame.virial);
    if (magnetic) {
      append(*magnetic, frame.magnetic);
    }
    if (atomic) {
      append(atom_energy, frame.atom_energy);
      append(atom_virial, frame.atom_virial);
    }
  }
}

inline void check_frame_size(const char* name,
                             std::size_t size,
                             std::size_t expected) {
  if (size != expected) {
    throw deepmd_exception(
        std::string(name) + " holds " + std::to_string(size) +
        " values but one frame requires " + std::to_string(expected) + ".");
  }
}

inline void check_frame_box(std::size_t size) {
  if (size) {
    check_frame_size("box", size, 9);
  }
}

// The signed volume determines handedness. Normalizing by the product of
// the lattice lengths tests independence without imposing a length scale.
inline double checked_cell_volume(const std::vector<double>& cell) {
  double normal[3];
  cprod(cell.data() + 3, cell.data() + 6, normal);
  const double volume = dot3(cell.data(), normal);
  double lengths = 1.;
  for (int axis = 0; axis < 3; ++axis) {
    const double* vector = cell.data() + 3 * axis;
    lengths *= std::sqrt(dot3(vector, vector));
  }
  if (!std::isfinite(volume) || !(std::abs(volume) > 1e-6 * lengths)) {
    throw deepmd_exception(
        "A periodic cell requires three finite, independent lattice vectors. "
        "Pass no cell for a non-periodic system.");
  }
  return volume;
}

template <typename T>
bool finite_position(const T* position) {
  return std::isfinite(position[0]) && std::isfinite(position[1]) &&
         std::isfinite(position[2]);
}

template <typename T>
std::vector<T> gather_rows(const std::vector<T>& input,
                           const std::vector<int>& indices,
                           std::size_t count,
                           int width) {
  std::vector<T> values(count * width);
  for (std::size_t i = 0; i < count; ++i) {
    std::copy_n(input.data() + static_cast<std::size_t>(indices[i]) * width,
                width, values.data() + i * width);
  }
  return values;
}

// Both host entry points retain the neighbor list's destination grouping.
// Apply type exclusions with the cutoff so that each CSR view is built once.
struct HostGraph {
  const std::vector<int>& exclusions;
  int ntypes;
  double cutoff;
  bool fp32;
  bool source_csr;

  template <typename T>
  GraphTensorPack assemble(const SkinTopology& topology,
                           const std::vector<T>& coord,
                           std::vector<int>& types,
                           const at::Tensor& nodes,
                           const at::Tensor& owned) const {
    const auto host = type_tensor(types, topology.node_count, torch::kCPU);
    auto pack = assembleGraph(topology, coord.data(),
                              host.const_data_ptr<std::int64_t>(),
                              exclusions.empty() ? nullptr : exclusions.data(),
                              ntypes, cutoff, fp32, source_csr, nodes.device());
    pack.atype = host.to(nodes.device());
    pack.n_node = nodes;
    pack.n_local = owned;
    return pack;
  }
};

// The auxiliary cell is local to neighbor construction. A non-periodic
// long-range program must still receive the caller's empty cell.
struct StandaloneFrame {
  std::vector<double> coord;
  std::vector<int> types, mapping;
  std::vector<std::int64_t> owners;
  std::vector<std::int64_t> shift_rank;
  std::vector<std::vector<int>> neighbors;
  const std::size_t size;
  int owned = 0;

  template <typename T>
  StandaloneFrame(const std::vector<T>& positions,
                  const std::vector<int>& atype,
                  const std::vector<T>& box,
                  int ntypes,
                  double rcut,
                  bool ranked,
                  const T* spin = nullptr,
                  const double* virtual_scale = nullptr)
      : size(atype.size()) {
    if (!size || positions.size() != size * 3) {
      throw deepmd_exception(
          "A standalone frame requires three coordinates per atom and at "
          "least one atom.");
    }
    check_frame_box(box.size());
    // Padding has no position or magnetic moment. Only real atoms determine
    // the search region and the maximum displacement of a virtual spin site.
    double max_offset_squared = 0.;
    for (std::size_t i = 0; i < atype.size(); ++i) {
      const int type = atype[i];
      if (type < -1 || type >= ntypes) {
        throw deepmd_exception("Atom type " + std::to_string(type) +
                               " is outside the model type map of size " +
                               std::to_string(ntypes) +
                               ". Only -1 is valid for padding.");
      }
      if (type == -1) {
        continue;
      }
      if (!finite_position(positions.data() + 3 * i)) {
        throw deepmd_exception("Non-finite coordinates for atom " +
                               std::to_string(i) + ".");
      }
      ++owned;
      if (spin) {
        const double scale = virtual_scale[type];
        const double x = spin[3 * i], y = spin[3 * i + 1], z = spin[3 * i + 2];
        max_offset_squared = std::max(max_offset_squared,
                                      scale * scale * (x * x + y * y + z * z));
      }
    }
    if (!owned) {
      return;
    }
    std::vector<double> xyz;
    std::vector<int> original, real_types;
    if (static_cast<std::size_t>(owned) == size) {
      xyz.assign(positions.begin(), positions.end());
    } else {
      original.reserve(owned);
      real_types.reserve(owned);
      xyz.reserve(3 * static_cast<std::size_t>(owned));
      for (std::size_t i = 0; i < size; ++i) {
        if (atype[i] >= 0) {
          original.push_back(static_cast<int>(i));
          real_types.push_back(atype[i]);
          xyz.insert(xyz.end(), positions.begin() + 3 * i,
                     positions.begin() + 3 * i + 3);
        }
      }
    }
    // The two sites of a spin pair can move toward each other.
    rcut += 2 * std::sqrt(max_offset_squared);
    if (rcut == 0) {
      coord = std::move(xyz);
      types = original.empty() ? atype : std::move(real_types);
      owners.resize(owned);
      std::iota(owners.begin(), owners.end(), 0);
      if (original.empty()) {
        mapping.assign(owners.begin(), owners.end());
      } else {
        mapping = std::move(original);
      }
      return;
    }
    // The cell list tests a strict upper bound. Graph assembly applies
    // the inclusive model cutoff to the current physical displacements.
    rcut = std::nextafter(rcut, std::numeric_limits<double>::infinity());
    std::vector<double> cell(box.begin(), box.end());
    if (cell.empty()) {
      // A cutoff on each side isolates the cluster from its periodic images.
      cell.resize(9, 0.0);
      for (int axis = 0; axis < 3; ++axis) {
        double lo = xyz[axis], hi = lo;
        for (std::size_t i = axis; i < xyz.size(); i += 3) {
          lo = std::min(lo, xyz[i]);
          hi = std::max(hi, xyz[i]);
        }
        for (std::size_t i = axis; i < xyz.size(); i += 3) {
          xyz[i] += rcut - lo;
        }
        cell[4 * axis] = hi - lo + 2.0 * rcut;
      }
    }

    // Ranked neighborhoods use the input lattice axes to break ties
    // between images, including for left-handed cells.
    const bool left_handed = checked_cell_volume(cell) < 0;
    if (left_handed && !ranked) {
      std::swap_ranges(cell.begin(), cell.begin() + 3, cell.begin() + 3);
    }
    SimulationRegion<double> region;
    region.reinitBox(cell.data());
    if (left_handed && ranked) {
      // SimulationRegion divides cofactors by the unsigned volume.
      auto* inverse = region.getRecBoxTensor();
      std::transform(inverse, inverse + 9, inverse, std::negate<double>{});
    }
    if (!box.empty()) {
      // Image generation assumes every owner lies in the primary cell.
      // Subtract whole lattice vectors so in-cell positions stay unchanged.
      for (std::size_t i = 0; i < xyz.size(); i += 3) {
        double image[3];
        region.phys2Inter(image, xyz.data() + i);
        for (int axis = 0; axis < 3; ++axis) {
          image[axis] =
              ranked ? site_cell_index(image[axis], xyz.data() + i,
                                       region.getRecBoxTensor() + 3 * axis)
                     : std::floor(image[axis]);
        }
        if (image[0] == 0 && image[1] == 0 && image[2] == 0) {
          continue;
        }
        double shift[3];
        region.inter2Phys(shift, image);
        for (int d = 0; d < 3; ++d) {
          xyz[i + d] -= shift[d];
        }
      }
    }
    std::vector<int> cells, ghosts;
    copy_coord(coord, types, mapping, cells, ghosts, xyz,
               original.empty() ? atype : real_types, rcut, region);
    if (ranked && !box.empty() &&
        mapping.size() > static_cast<std::size_t>(owned)) {
      rank_translations(region);
    }
    // The model indexes the compact node axis. Host fields and outputs
    // index the original slots, including for periodic images.
    owners.assign(mapping.begin(), mapping.end());
    if (!original.empty()) {
      for (auto& index : mapping) {
        index = original[index];
      }
    }

    std::vector<int> start(3, 0), begin(3), end(3);
    for (int axis = 0; axis < 3; ++axis) {
      begin[axis] = -ghosts[axis];
      end[axis] = cells[axis] + ghosts[axis];
    }
    std::vector<std::vector<int>> outer;
    build_nlist(neighbors, outer, coord, owned, rcut, rcut, start, cells, begin,
                end, region, cells);
    if (box.empty()) {
      // Only the search uses the auxiliary origin. Rounding translated
      // endpoints to descriptor precision can change their difference.
      for (int i = 0; i < owned; ++i) {
        std::copy_n(positions.data() + 3 * mapping[i], 3, coord.data() + 3 * i);
      }
    }
  }

  // Rank only translations present in the search halo. Equal integer
  // shells follow lexicographic order along the input lattice axes.
  void rank_translations(const SimulationRegion<double>& region) {
    using Key = std::array<std::int64_t, 4>;
    std::map<Key, std::int64_t> shifts;
    std::vector<decltype(shifts)::iterator> images;
    images.reserve(mapping.size() - owned);
    for (std::size_t i = owned; i < mapping.size(); ++i) {
      const auto owner = static_cast<std::size_t>(mapping[i]);
      double delta[3], shift[3];
      for (int d = 0; d < 3; ++d) {
        delta[d] = coord[3 * i + d] - coord[3 * owner + d];
      }
      region.phys2Inter(shift, delta);
      Key key{};
      for (int d = 0; d < 3; ++d) {
        key[d + 1] = std::llround(shift[d]);
        key[0] += key[d + 1] * key[d + 1];
      }
      images.push_back(shifts.try_emplace(key, 0).first);
    }
    // The primary cell precedes every nonzero translation.
    std::int64_t rank = 0;
    for (auto& item : shifts) {
      item.second = ++rank;
    }
    shift_rank.resize(mapping.size());
    for (std::size_t i = 0; i < images.size(); ++i) {
      shift_rank[owned + i] = images[i]->second;
    }
  }

  // Image priority is discrete. At a cell face the fractional dot
  // product can round below an integer, especially in a skew lattice.
  static double site_cell_index(double value,
                                const double* point,
                                const double* reciprocal) {
    const double norm =
        std::abs(point[0]) + std::abs(point[1]) + std::abs(point[2]);
    const double scale =
        std::max({std::abs(reciprocal[0]), std::abs(reciprocal[1]),
                  std::abs(reciprocal[2])});
    const double error =
        8 * std::numeric_limits<double>::epsilon() * norm * scale;
    const double nearest = std::round(value);
    return std::abs(value - nearest) <= error ? nearest : std::floor(value);
  }

  // Local rows precede their images in the owner map. Unpadded frames
  // borrow the caller's storage, including empty fields of width zero.
  template <typename T>
  const std::vector<T>& local_field(const char* name,
                                    const std::vector<T>& values,
                                    int width,
                                    std::vector<T>& storage) const {
    check_frame_size(name, values.size(), size * width);
    if (!width || static_cast<std::size_t>(owned) == size) {
      return values;
    }
    storage = gather_rows(values, mapping, owned, width);
    return storage;
  }

  SkinTopology skin() const {
    return buildSkinTopology(neighbors, owners, owned,
                             static_cast<int>(types.size()), owned, nullptr,
                             /*fold_to_local=*/true);
  }

  GraphTensorPack graph(const HostGraph& model, const torch::Device& device) {
    const auto topology = skin();
    const auto nodes =
        torch::full({1}, owned, torch::dtype(torch::kInt64).device(device));
    return model.assemble(topology, coord, types, nodes, nodes);
  }
};

// Folded graphs read local owners, extended graphs retain image forces,
// and paired graphs expand physical candidates into real and virtual sites.
enum class SourceRows { Folded, Extended, Paired };

// The selected atom order is shared by coordinates, types, atomic
// parameters, the neighbor list, and the output scatter.
template <typename T>
struct ExternalFrame {
  std::vector<T> coord, aparam;
  std::vector<int> types, selected, original;
  int ghosts, total, owned;
  bool finite = true;

  ExternalFrame(const std::vector<T>& positions,
                const std::vector<int>& atype,
                const std::vector<T>& atomic,
                int nghost,
                int ntypes,
                int width,
                bool collective = false) {
    if (nghost < 0 || static_cast<std::size_t>(nghost) > atype.size()) {
      throw deepmd_exception("nghost must be between 0 and " +
                             std::to_string(atype.size()) + ", got " +
                             std::to_string(nghost) + ".");
    }
    // The external list describes one frame. Coordinates include ghosts,
    // whereas model atomic parameters cover the original local rows only.
    // Check both strides before selection changes the row counts.
    check_frame_size("coord", positions.size(), atype.size() * 3);
    check_frame_size("aparam", atomic.size(), (atype.size() - nghost) * width);
    select_real_atoms(selected, original, ghosts, positions, atype, nghost,
                      ntypes);
    total = static_cast<int>(original.size());
    owned = total - ghosts;
    types.resize(total);
    coord.resize(3 * original.size());
    // The producer of a distributed list guarantees finite coordinates on
    // all ranks. A rank cannot reject a frame alone before an exchange.
    // Synchronized graph rebuilds include this check in their size vote.
    for (std::size_t i = 0; i < original.size(); ++i) {
      const auto atom = static_cast<std::size_t>(original[i]);
      const auto* point = positions.data() + 3 * atom;
      if (!finite_position(point)) {
        if (!collective) {
          throw deepmd_exception("Non-finite coordinates for atom " +
                                 std::to_string(atom) + ".");
        }
        finite = false;
      }
      types[i] = atype[atom];
      std::copy_n(point, 3, coord.data() + 3 * i);
    }
    if (width) {
      aparam = gather_rows(atomic, original, owned, width);
    }
  }

  // Single-domain messages read local features by owner index. Geometry
  // may still address explicit ghost coordinates and return ghost forces.
  at::Tensor owner_index(const InputNlist& list,
                         const torch::Device& device) const {
    const auto owners = map_owners(list.mapping);
    return torch::tensor(owners, torch::kInt64).to(device);
  }

  SkinTopology skin(const InputNlist& list,
                    int nghost,
                    SourceRows layout,
                    bool reciprocal = false) const {
    const bool local = layout == SourceRows::Folded;
    const auto rows = rebuild(list, nghost, layout);
    const auto owners =
        local ? map_owners(list.mapping) : std::vector<std::int64_t>{};
    auto topology = buildSkinTopology(rows.jlist, owners, owned, total,
                                      local ? owned : total, nullptr, local);
    if (reciprocal && local) {
      check_reciprocal_nlist(rows.jlist, rows.ilist, owners, coord, owned,
                             total);
    }
    return topology;
  }

 private:
  std::vector<std::int64_t> map_owners(const int* mapping) const {
    if (ghosts > 0 && !mapping) {
      throw deepmd_exception(
          "Single-rank inference with ghosts requires 'atom_modify map yes' "
          "or an explicit InputNlist.mapping to resolve their local owners.");
    }
    std::vector<std::int64_t> owners(total);
    if (!mapping) {
      std::iota(owners.begin(), owners.end(), 0);
      return owners;
    }
    for (int i = 0; i < total; ++i) {
      const int owner = mapping[original[i]];
      if (owner < 0 || static_cast<std::size_t>(owner) >= selected.size() ||
          selected[owner] < 0 || selected[owner] >= owned) {
        throw deepmd_exception("Extended atom " + std::to_string(original[i]) +
                               " requires a retained local owner, got " +
                               std::to_string(owner) +
                               ". Under LAMMPS enable 'atom_modify map yes'.");
      }
      owners[i] = selected[owner];
    }
    return owners;
  }

  // InputNlist rows may be permuted or omit centers. Restore center order
  // without changing the relative order of candidates in the same row.
  NeighborListData rebuild(const InputNlist& list,
                           int nghost,
                           SourceRows layout) const {
    const int nlocal = static_cast<int>(selected.size()) - nghost;
    NeighborListData rows;
    rows.ilist.resize(owned);
    std::iota(rows.ilist.begin(), rows.ilist.end(), 0);
    rows.jlist.resize(owned);
    for (int row = 0; row < list.inum; ++row) {
      const int i = list.ilist[row];
      if (i < 0 || i >= nlocal || selected[i] < 0) {
        continue;
      }
      auto& neighbors = rows.jlist[selected[i]];
      const int count = list.numneigh[row];
      neighbors.reserve(count);
      for (int k = 0; k < count; ++k) {
        const int j = list.firstneigh[row][k] & list.mask;
        // Paired centers supply their own partner exactly once. Periodic
        // images have distinct indices and remain candidates.
        if (layout == SourceRows::Paired && i == j) {
          continue;
        }
        if (static_cast<std::size_t>(j) < selected.size() && selected[j] >= 0) {
          neighbors.push_back(selected[j]);
        }
      }
    }
    return rows;
  }
};

}  // namespace deepmd::runtime
