// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <algorithm>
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
#include "commonPT.h"
#include "errors.h"
#include "graph_assembly.h"
#include "neighbor_list.h"
#include "utilities.h"

namespace deepmd::ptexpt {

// The graph ABI reports one row per node. A folded graph already includes
// the image forces in its local rows. A distributed graph returns all ghost
// rows for reverse communication, but only its owned energies contribute.
struct FrameOutputs {
  const std::map<std::string, at::Tensor>& values;
  std::int64_t owned;
  bool graph;
  bool distributed = false;

  // Map each model row to its original input slot. Standalone images share
  // their owner's slot. External partitions may include a phantom prefix.
  struct Rows {
    const std::vector<int>& indices;
    std::size_t size;
    std::int64_t phantoms;
    bool fold;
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
    if (rows.phantoms) {
      // Isolated phantom sites may carry a constant energy bias.
      energy.assign(1, 0);
    } else if (graph && distributed) {
      copy_field(energy,
                 values.at("atom_energy").narrow(0, 0, owned).sum(at::kDouble));
    } else {
      copy_field(energy, values.at(graph ? "energy" : "energy_redu"));
    }
    copy_field(virial, values.at(graph ? "virial" : "energy_derv_c_redu"));
    copy_rows<3>(rows, force, values.at(graph ? "force" : "energy_derv_r"));
    if (magnetic) {
      copy_rows<3>(rows, *magnetic,
                   values.at(graph ? "force_mag" : "energy_derv_r_mag"));
    }
    if (atomic) {
      const auto& sites = values.at(graph ? "atom_energy" : "energy");
      copy_rows<1>(rows, atom_energy,
                   graph && distributed ? sites.narrow(0, 0, owned) : sites);
      copy_rows<9>(rows, atom_virial,
                   values.at(graph ? "atom_virial" : "energy_derv_c"));
    }
  }

 private:
  template <typename T>
  static void copy_field(std::vector<T>& out, const at::Tensor& field) {
    const auto cpu =
        field.to(at::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
    const T* data = cpu.template data_ptr<T>();
    out.assign(data, data + cpu.numel());
  }

  template <int Width, typename T>
  void copy_rows(const Rows& rows,
                 std::vector<T>& out,
                 const at::Tensor& field) const {
    const auto count = field.numel() / Width - rows.phantoms;
    if (field.numel() % Width || count < 0 ||
        static_cast<std::size_t>(count) > rows.indices.size()) {
      throw deepmd_exception(
          "Invalid atomic output shape for the neighbor list");
    }
    if (!count) {
      out.assign(rows.size * Width, T{});
      return;
    }
    const auto cpu = field.reshape({-1, Width})
                         .narrow(0, rows.phantoms, count)
                         .to(at::kCPU, c10::CppTypeToScalarType<T>::value)
                         .contiguous();
    const T* src = cpu.template data_ptr<T>();
    // A standalone graph returns only owners, while a dense model can
    // return their images too. Fold and undo selection in a single pass.
    const auto retained =
        rows.fold ? static_cast<std::size_t>(owned) : rows.indices.size();
    if (retained == rows.size && static_cast<std::size_t>(count) <= retained) {
      out.assign(src, src + cpu.numel());
      out.resize(rows.size * Width, T{});
      return;
    }
    out.assign(rows.size * Width, T{});
    for (std::int64_t i = 0; i < count; ++i) {
      const auto dest = static_cast<std::size_t>(rows.indices[i]) * Width;
      for (int d = 0; d < Width; ++d) {
        out[dest + d] += src[i * Width + d];
      }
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

// Coordinates and types in a dense frame include periodic images. Views on
// CPU borrow the host buffers for the duration of a single evaluation.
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

template <typename T>
std::vector<T> gather_rows(const std::vector<T>& input,
                           const std::vector<int>& indices,
                           std::size_t count,
                           int width,
                           int phantoms = 0) {
  std::vector<T> values((count + phantoms) * width);
  for (std::size_t i = 0; i < count; ++i) {
    std::copy_n(input.data() + static_cast<std::size_t>(indices[i]) * width,
                width, values.data() + (i + phantoms) * width);
  }
  return values;
}

// A cached mapping must own its storage even on CPU. Neighbor rows are
// padded once to the larger of the actual width and the exported minimum.
inline std::pair<at::Tensor, at::Tensor> dense_topology(
    const std::vector<std::vector<int>>& rows,
    std::vector<std::int64_t>& owners,
    int nnei,
    const torch::Device& device,
    int phantoms = 0) {
  auto mapping = torch::from_blob(owners.data(),
                                  {1, static_cast<std::int64_t>(owners.size())},
                                  torch::kInt64)
                     .to(device, torch::kInt64, false, /*copy=*/true);
  auto neighbors = createNlistTensor(rows, nnei).to(device, torch::kInt64);
  if (phantoms) {
    const auto empty =
        torch::full({1, phantoms, neighbors.size(2)}, -1, neighbors.options());
    neighbors = torch::cat({empty, neighbors}, 1);
  }
  return {mapping, neighbors};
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
  std::vector<std::vector<int>> neighbors;
  const std::size_t size;
  int owned = 0;

  template <typename T>
  StandaloneFrame(const std::vector<T>& positions,
                  const std::vector<int>& atype,
                  const std::vector<T>& box,
                  int ntypes,
                  double rcut,
                  const T* spin = nullptr,
                  const double* virtual_scale = nullptr,
                  bool preserve_position = false)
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
    // Both sites of a pair can move toward each other before selection.
    rcut += 2 * std::sqrt(max_offset_squared);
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
    // A zero cutoff retains the input coordinates without an image search.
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
    } else {
      // SimulationRegion divides cofactors by the unsigned cell volume.
      // Reorder a left-handed basis without changing its lattice.
      double normal[3];
      cprod(cell.data() + 3, cell.data() + 6, normal);
      if (dot3(cell.data(), normal) < 0) {
        std::swap_ranges(cell.begin(), cell.begin() + 3, cell.begin() + 3);
      }
    }

    SimulationRegion<double> region;
    region.reinitBox(cell.data());
    if (!box.empty()) {
      // Image generation assumes every owner lies in the primary cell.
      // Subtract whole lattice vectors so in-cell positions stay unchanged.
      for (std::size_t i = 0; i < xyz.size(); i += 3) {
        double image[3];
        region.phys2Inter(image, xyz.data() + i);
        for (double& component : image) {
          component = std::floor(component);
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
    if (preserve_position && box.empty()) {
      // The open-frame search has no contributing periodic images.
      for (int i = 0; i < owned; ++i) {
        std::copy_n(positions.data() + 3 * mapping[i], 3, coord.data() + 3 * i);
      }
    }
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

// The selected atom order is shared by coordinates, types, atomic
// parameters, the neighbor list, and the output scatter.
template <typename T>
struct ExternalFrame {
  std::vector<T> coord, aparam;
  std::vector<int> types, selected, original;
  int ghosts, total, owned;
  int phantoms = 0;

  ExternalFrame(const std::vector<T>& positions,
                const std::vector<int>& atype,
                const std::vector<T>& atomic,
                int nghost,
                int ntypes,
                int width) {
    if (nghost < 0 || static_cast<std::size_t>(nghost) > atype.size()) {
      throw deepmd_exception("nghost must be between 0 and " +
                             std::to_string(atype.size()) + ", got " +
                             std::to_string(nghost) + ".");
    }
    // The external list describes one frame. Coordinates include ghosts,
    // whereas PT-expt atomic parameters cover the original local rows only.
    // Check both strides before selection changes the row counts.
    check_frame_size("coord", positions.size(), atype.size() * 3);
    check_frame_size("aparam", atomic.size(), (atype.size() - nghost) * width);
    select_real_atoms_coord(coord, types, aparam, ghosts, selected, original,
                            total, owned, positions, atype, atomic, nghost,
                            ntypes, 1, width, static_cast<int>(atype.size()),
                            /*aparam_nall=*/false);
  }

  // The dense program requires a nonempty local axis. Even ranks
  // without ghosts participate in the forward and reverse halo exchanges.
  void pad_empty_partition(std::size_t width) {
    if (owned == 0) {
      phantoms = 2;
      coord.insert(coord.begin(), phantoms * 3, T{});
      types.insert(types.begin(), phantoms, 0);
      aparam.insert(aparam.begin(), phantoms * width, T{});
      owned = phantoms;
      total += phantoms;
    }
  }

  // A neighbor-list rebuild invalidates all row and owner indices together.
  void rebuild(NeighborListData& rows,
               const InputNlist& list,
               int nghost,
               std::vector<std::int64_t>& owners,
               bool local_features) const {
    rebuild_rows(rows, list, nghost);
    map_owners(owners, list.mapping, local_features ? owned : total);
  }

  // A single-domain program can exchange features through local owners
  // while evaluating image coordinates and returning separate image forces.
  at::Tensor owner_index(const InputNlist& list,
                         const torch::Device& device) const {
    std::vector<std::int64_t> owners;
    map_owners(owners, list.mapping, owned);
    return torch::tensor(owners, torch::kInt64).to(device);
  }

  SkinTopology skin(const InputNlist& list,
                    int nghost,
                    bool reciprocal,
                    bool fold = true) const {
    const bool local = fold && list.nprocs <= 1;
    NeighborListData rows;
    rebuild_rows(rows, list, nghost);
    std::vector<std::int64_t> owners;
    if (local) {
      map_owners(owners, list.mapping, owned);
    }
    auto topology = buildSkinTopology(rows.jlist, owners, owned, total,
                                      local ? owned : total, nullptr, local);
    if (reciprocal && local) {
      check_reciprocal_nlist(rows.jlist, rows.ilist, owners, coord, owned,
                             total);
    }
    return topology;
  }

 private:
  // The owner must survive atom selection and belong to the requested node
  // axis. An explicit image axis permits identity mapping for dense lists.
  void map_owners(std::vector<std::int64_t>& owners,
                  const int* mapping,
                  int nodes) const {
    owners.resize(total);
    if (!mapping) {
      if (total > nodes) {
        throw deepmd_exception(
            "Single-rank inference with ghosts requires 'atom_modify map yes' "
            "or an explicit InputNlist.mapping to resolve their local owners.");
      }
      std::iota(owners.begin(), owners.end(), 0);
      return;
    }
    std::iota(owners.begin(), owners.begin() + phantoms, 0);
    for (std::size_t i = 0; i < original.size(); ++i) {
      const int owner = mapping[original[i]];
      if (owner < 0 || static_cast<std::size_t>(owner) >= selected.size() ||
          selected[owner] < 0 || selected[owner] + phantoms >= nodes) {
        throw deepmd_exception(
            "Invalid owner index " + std::to_string(owner) +
            " for extended atom " + std::to_string(original[i]) +
            ". Expected a retained atom in the feature table of size " +
            std::to_string(nodes) + ".");
      }
      owners[i + phantoms] = selected[owner] + phantoms;
    }
  }

  void rebuild_rows(NeighborListData& rows,
                    const InputNlist& list,
                    int nghost) const {
    // InputNlist rows may be permuted or omit local atoms. Dense programs
    // index rows by selected center, and graph programs use the same order
    // for their destination offsets. An omitted center has an empty row.
    const int nlocal = static_cast<int>(selected.size()) - nghost;
    const int centers = owned - phantoms;
    rows.ilist.resize(centers);
    std::iota(rows.ilist.begin(), rows.ilist.end(), 0);
    rows.jlist.resize(centers);
    for (auto& neighbors : rows.jlist) {
      neighbors.clear();
    }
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
        if (static_cast<std::size_t>(j) < selected.size() && selected[j] >= 0) {
          neighbors.push_back(selected[j]);
        }
      }
    }
  }
};

}  // namespace deepmd::ptexpt
