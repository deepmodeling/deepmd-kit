// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "deepmd/canonical_graph.h"
#include "domain.h"
#include "error.h"
#include "kokkos_type.h"
#include "neigh_list_kokkos.h"
#include "neighbor.h"
#include "pointers.h"

namespace LAMMPS_NS {

template <class View>
size_t compact_view_bytes(const View& view) {
  return view.is_allocated()
             ? view.span() * sizeof(typename View::non_const_value_type)
             : 0;
}

template <class Dual>
size_t compact_dual_bytes(const Dual& view) {
  const auto host = view.view_host();
  const auto device = view.view_device();
  return compact_view_bytes(host) +
         (host.data() == device.data() ? 0 : compact_view_bytes(device));
}

struct ModelPeriodicImage {
  int a, b, c;
};

struct ModelNeighborBond {
  int atom, source;
  double dx, dy, dz, length2;

  KOKKOS_INLINE_FUNCTION
  bool inside(double cutsq) const { return source >= 0 && length2 < cutsq; }

  template <class View>
  KOKKOS_INLINE_FUNCTION void write(const View& edge_vec,
                                    std::int64_t edge,
                                    double inv_dist) const {
    edge_vec(3 * edge + 0) = dx * inv_dist;
    edge_vec(3 * edge + 1) = dy * inv_dist;
    edge_vec(3 * edge + 2) = dz * inv_dist;
  }
};

// For an image of j at xj + t, the reverse row uses the image of i at
// xi - t. Translate both images to the same half-cell before subtraction.
// Cartesian communication applies translations in lattice-axis order.
// Reproducing that order avoids rounding the two directions differently
// at a corner of a triclinic cell.
template <class DeviceType>
struct ModelNeighborGeometry {
  using Coordinates = std::decay_t<
      decltype(std::declval<AtomKokkos&>().k_x.template view<DeviceType>())>;
  Kokkos::View<typename Coordinates::data_type,
               typename Coordinates::array_layout,
               typename Coordinates::device_type,
               Kokkos::MemoryUnmanaged>
      x;
  const int *sources, *owners;
  const ModelPeriodicImage* shifts;
  const double* projected;
  int first_image;
  Kokkos::Array<double, 6> h;

  KOKKOS_INLINE_FUNCTION
  static double displacement(
      double center, double image, double u, double v = 0., double w = 0.) {
    const double opposite = center + u + v + w;
    const double half = 0.5 * (u + v + w);
    return (image + half) - (opposite - half);
  }

  KOKKOS_INLINE_FUNCTION
  ModelNeighborBond operator()(int i, int entry) const {
    const int atom = entry & NEIGHMASK;
    const int source = sources[atom];
    double dx, dy, dz;
    if (atom < first_image) {
      dx = static_cast<double>(x(atom, 0)) - x(i, 0);
      dy = static_cast<double>(x(atom, 1)) - x(i, 1);
      dz = static_cast<double>(x(atom, 2)) - x(i, 2);
    } else {
      const auto k = static_cast<std::size_t>(atom - first_image);
      const auto shift = shifts[k];
      const auto* point = projected ? projected + 3 * k : nullptr;
      dx = displacement(x(i, 0), point ? point[0] : x(atom, 0), shift.a * h[0],
                        shift.b * h[5], shift.c * h[4]);
      dy = displacement(x(i, 1), point ? point[1] : x(atom, 1), shift.b * h[1],
                        shift.c * h[3]);
      dz = displacement(x(i, 2), point ? point[2] : x(atom, 2), shift.c * h[2]);
    }
    return {atom, source, dx, dy, dz, dx * dx + dy * dy + dz * dz};
  }
};

// Real atoms occupy contiguous model rows, with owners before sources.
// An extended domain keeps the ghost suffix. With image folding it keeps
// only the first copy of each remote tag. A single rank instead resolves
// every image to its owner while retaining its physical displacement.
template <class DeviceType>
class CanonicalNodesKokkos : protected Pointers {
  using AT = ArrayTypes<DeviceType>;
  static constexpr auto execution_space =
      ExecutionSpaceFromDevice<DeviceType>::space;

 public:
  explicit CanonicalNodesKokkos(LAMMPS* lmp) : Pointers(lmp) {}

  // Both maps are the identity on the owned prefix unless a NULL type is
  // present. Only physical slots with model rows have an inverse.
  int owned = 0;
  int total = 0;
  bool refreshed = false;
  bool extended = false;
  bool unique_sources = false;
  bool has_null_types = false;
  Kokkos::View<int*, DeviceType> d_type_map;
  DAT::tdual_int_1d k_model2loc;
  typename AT::t_int_1d d_loc2model, d_model2loc, d_candidate_to_model;

  struct Candidates {
    int longest = -1;
    std::int64_t total = 0;
  } candidates;

  // A replicated domain retains the original candidate slots and image
  // coordinates. Its prefix of centers is followed by source-only nodes.
  struct Selection {
    typename AT::t_int_1d model2loc, candidate_to_model;
    int centers, nodes, longest;
  };

  // The physical slots of a replica are borrowed until its evaluation
  // completes. Its center prefix can be shorter than the local atom list.
  void select(const Selection& subset) {
    refreshed = true;
    owned = subset.centers;
    total = subset.nodes;
    d_model2loc = subset.model2loc;
    d_candidate_to_model = d_loc2model = subset.candidate_to_model;
    candidates.longest = subset.longest;
  }

  // Settings invalidate the physical membership on every rank. The cached
  // type table depends only on the one-based pair_coeff type mapping.
  void setup(const std::vector<int>& type_idx_map,
             bool multi_rank,
             bool fold_images) {
    extended = multi_rank;
    unique_sources =
        extended && fold_images && atom->map_style != Atom::MAP_NONE;
    cached_nlocal_ = cached_nghost_ = -1;
    cached_build_ = -1;
    candidates = {};
    refreshed = false;
    if (d_type_map.is_allocated() && host_type_map == type_idx_map) {
      return;
    }
    host_type_map = type_idx_map;
    mapped_types.clear();
    has_null_types = false;
    const int ntypes = static_cast<int>(host_type_map.size());
    d_type_map =
        Kokkos::View<int*, DeviceType>("compact_canonical:type_map", ntypes);
    auto h_type_map = Kokkos::create_mirror_view(d_type_map);
    for (int t = 0; t < ntypes; ++t) {
      const int type = host_type_map[t];
      h_type_map(t) = type;
      if (type < 0) {
        has_null_types = true;
      } else {
        mapped_types.push_back(type);
      }
    }
    Kokkos::deep_copy(d_type_map, h_type_map);
    std::sort(mapped_types.begin(), mapped_types.end());
    mapped_types.erase(std::unique(mapped_types.begin(), mapped_types.end()),
                       mapped_types.end());
  }

  const DAT::tdual_int_1d* halo_mapping() const {
    return has_null_types || unique_sources ? &k_loc2model : nullptr;
  }

  // A staged consumer can still select compact tables when a stable host
  // mapping is known. No force or callback storage is required for this.
  void bind_types(DP_CanonicalStep& step) const {
    step.mapped_types = mapped_types.data();
    step.mapped_count = mapped_types.size();
  }

  // CUDA host stubs name the reduction functor directly.
  struct CountCandidates {
    typename AT::t_int_1d ilist, numneigh, loc2model;

    KOKKOS_INLINE_FUNCTION
    void operator()(const int ii, int& longest, std::int64_t& total) const {
      const int i = ilist(ii);
      const int count = loc2model(i) >= 0 ? numneigh(i) : 0;
      longest = count > longest ? count : longest;
      total += count;
    }
  };

  // A neighbor list bounds every fill until its centers or their membership
  // change. The longest list selects the kernel and the total bounds storage.
  void prepare(const NeighListKokkos<DeviceType>& list) {
    refresh(true);
    if (refreshed || candidates.longest < 0) {
      Kokkos::parallel_reduce(
          "compact_canonical:candidates",
          Kokkos::RangePolicy<DeviceType>(0, list.inum),
          CountCandidates{list.d_ilist, list.d_numneigh, d_loc2model},
          Kokkos::Max<int>(candidates.longest),
          Kokkos::Sum<std::int64_t>(candidates.total));
      // An empty partition has no rows to replace the reduction identity.
      candidates.longest = std::max(0, candidates.longest);
    }
  }

  // Local indices can change on migration, and type edits can add or remove
  // model nodes between two LAMMPS neighbor-list rebuilds.
  void refresh(bool sync_membership) {
    const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
    // An intermittent pair may miss the step on which the list was built.
    const bool rebuild =
        cached_build_ != neighbor->ncalls || neighbor->ago == 0;
    bool need =
        rebuild || cached_nlocal_ != nlocal || cached_nghost_ != atom->nghost;
    if (!need && has_null_types && nall > 0) {
      atomKK->sync(execution_space, TYPE_MASK);
      const auto type = atomKK->k_type.template view<DeviceType>();
      const auto map = d_type_map;
      const auto nodes = d_loc2model;
      const bool keep_ghosts = extended;
      int changed = 0;
      Kokkos::parallel_reduce(
          "compact_canonical:membership",
          Kokkos::RangePolicy<DeviceType>(0, nall),
          KOKKOS_LAMBDA(int i, int& value) {
            const bool member =
                (i < nlocal || keep_ghosts) && map(type(i) - 1) >= 0;
            const int mismatch = member != (nodes(i) >= 0);
            if (mismatch > value) {
              value = mismatch;
            }
          },
          Kokkos::Max<int>(changed));
      need = changed != 0;
    }
    // A local type edit changes a distributed plan even on ranks where the
    // input mapping was unchanged. Empty ranks join the same rebuild vote.
    if (sync_membership && extended && has_null_types && neighbor->ago != 0) {
      int changed = need;
      MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, world);
      need = changed != 0;
    }
    refreshed = need;
    if (!need) {
      return;
    }
    if (halo_mapping()) {
      project_nodes(nlocal, nall);
    } else {
      index_nodes(nlocal, nall);
    }

    // Extended nodes already include every mapped image. Only a folded
    // single rank needs a separate candidate-to-owner gather.
    if (extended || nlocal == nall) {
      d_candidate_to_model = d_loc2model;
    } else {
      fold_images(nlocal, nall);
    }
    // Ghost translations belong to the physical border list. A local type
    // change can alter model membership without replacing that list. Only
    // the shared rebuild exchanges owners, even on ranks without model rows.
    if (extended && rebuild && periodic()) {
      exchange_positions();
      atomKK->sync(execution_space, X_MASK);
      prepare_images();
    }
    cached_nlocal_ = nlocal;
    cached_nghost_ = atom->nghost;
    cached_build_ = neighbor->ncalls;
  }

  // An extended domain can regain ghost rows after migration without
  // growing its allocation. Only a folded domain excludes the suffix
  // beyond the current owners.
  void index_nodes(int nlocal, int nall) {
    owned = nlocal;
    total = extended ? nall : nlocal;
    const bool grow = d_identity.extent(0) < std::size_t(nall);
    if (grow) {
      d_identity = typename AT::t_int_1d(
          Kokkos::view_alloc(Kokkos::WithoutInitializing,
                             "compact_canonical:identity"),
          nall);
    }
    if (grow || cached_nlocal_ < 0 || (!extended && cached_nlocal_ != nlocal)) {
      const auto indices = d_identity;
      const bool keep_ghosts = extended;
      Kokkos::parallel_for(
          "compact_canonical:identity",
          Kokkos::RangePolicy<DeviceType>(0, indices.extent(0)),
          KOKKOS_LAMBDA(int i) {
            indices(i) = keep_ghosts || i < nlocal ? i : -1;
          });
    }
    d_loc2model = d_model2loc = d_identity;
  }

  ModelNeighborGeometry<DeviceType> geometry() {
    // Single-rank replicas can select different owners on each evaluation.
    if (!extended && refreshed && periodic()) {
      prepare_images();
    }
    Kokkos::Array<double, 6> h;
    std::copy_n(domain->h, 6, h.data());
    return {atomKK->k_x.template view<DeviceType>(),
            d_candidate_to_model.data(),
            d_model2loc.data(),
            d_shifts.data(),
            fractional_borders() ? d_positions.data() : nullptr,
            atom->nlocal + (periodic() ? 0 : atom->nghost),
            h};
  }

  void prepare_images() {
    const int local = atom->nlocal;
    const int ghosts = atom->nghost;
    if (!ghosts) {
      return;
    }
    if (d_shifts.extent(0) < std::size_t(ghosts)) {
      d_shifts = Shifts(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                           "compact_canonical:shifts"),
                        ghosts);
    }
    const bool project = fractional_borders();
    if (project && !extended) {
      reserve_positions();
    }
    const auto x = atomKK->k_x.template view<DeviceType>();
    const auto sources = d_candidate_to_model;
    const auto owners = d_model2loc;
    const auto shifts = d_shifts;
    const auto positions = d_positions;
    const bool exchanged = extended;
    Kokkos::Array<double, 6> h;
    std::copy_n(domain->h, 6, h.data());
    Kokkos::Array<int, 3> axes;
    std::copy_n(domain->periodicity, 3, axes.data());
    // The difference from the untranslated owner is a lattice vector,
    // even if subtracting the box origin would round a point onto a face.
    // Its integer coefficients survive motion and deformation until the
    // next border rebuild.
    Kokkos::parallel_for(
        "compact_canonical:shifts", Kokkos::RangePolicy<DeviceType>(0, ghosts),
        KOKKOS_LAMBDA(int k) {
          const int j = local + k;
          if (!exchanged && sources(j) < 0) {
            shifts(k) = {};
            if (project) {
              for (int d = 0; d < 3; ++d) {
                positions(k, d) = 0.;
              }
            }
            return;
          }
          double delta[3];
          for (int d = 0; d < 3; ++d) {
            const double base =
                exchanged ? positions(k, d) : x(owners(sources(j)), d);
            delta[d] = x(j, d) - base;
            if (project) {
              positions(k, d) = base;
            }
          }
          const double z = delta[2] / h[2];
          const double y = (delta[1] - z * h[3]) / h[1];
          const double xrel = (delta[0] - y * h[5] - z * h[4]) / h[0];
          const auto period = [&](int d, double value) {
            return axes[d] ? -static_cast<int>(Kokkos::round(value)) : 0;
          };
          const int a = period(0, xrel);
          const int b = period(1, y);
          const int c = period(2, z);
          shifts(k) = {a, b, c};
          // Triclinic border construction operates in fractional space.
          // Reproduce Cartesian communication from the owner to avoid
          // roundoff from independently projecting its periodic copies.
          if (project) {
            positions(k, 0) = positions(k, 0) - a * h[0] - b * h[5] - c * h[4];
            positions(k, 1) = positions(k, 1) - b * h[1] - c * h[3];
            positions(k, 2) -= c * h[2];
          }
        });
  }

  size_t memory_usage() const {
    const auto slots = host_type_map.capacity() + representatives.capacity();
    return slots * sizeof(int) + compact_view_bytes(d_identity) +
           compact_view_bytes(d_shifts) + compact_view_bytes(d_positions) +
           compact_dual_bytes(k_loc2model) + compact_dual_bytes(k_model2loc) +
           compact_dual_bytes(k_candidate_to_model) +
           compact_view_bytes(d_type_map) +
           mapped_types.capacity() * sizeof(std::int64_t);
  }

  bool periodic() const {
    return domain->xperiodic || domain->yperiodic || domain->zperiodic;
  }

  bool fractional_borders() const {
    return domain->triclinic && neighbor->ago == 0 && periodic();
  }

 private:
  void reserve_positions() {
    if (d_positions.extent(0) < static_cast<std::size_t>(atom->nghost)) {
      d_positions = Positions(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                                 "compact_canonical:images"),
                              atom->nghost);
    }
  }

  void exchange_positions() {
    reserve_positions();
    atomKK->sync(Host, X_MASK);
    const int local = atom->nlocal;
    const int ghosts = atom->nghost;
    auto positions =
        Kokkos::subview(d_positions, Kokkos::make_pair(0, ghosts), Kokkos::ALL);
    auto host = Kokkos::create_mirror_view(positions);
    std::vector<double*> rows(local + ghosts);
    std::copy_n(atom->x, local, rows.begin());
    for (int k = 0; k < ghosts; ++k) {
      rows[local + k] = &host(k, 0);
    }
    comm->forward_comm_array(3, rows.data());
    Kokkos::deep_copy(positions, host);
  }

  // A host projection is shared by the device kernels and brick swaps.
  static typename AT::t_int_1d publish(DAT::tdual_int_1d& mapping) {
    mapping.template modify<LMPHostType>();
    mapping.template sync<DeviceType>();
    return mapping.template view<DeviceType>();
  }

  void fold_images(int nlocal, int nall) {
    if (k_candidate_to_model.extent(0) < std::size_t(nall)) {
      k_candidate_to_model =
          DAT::tdual_int_1d("compact_canonical:candidate_to_model", nall);
    }
    atomKK->sync(Host, TAG_MASK);
    auto images = k_candidate_to_model.view_host();
    const auto local = k_loc2model.view_host();
    for (int i = 0; i < nlocal; ++i) {
      images(i) = has_null_types ? local(i) : i;
    }
    for (int j = nlocal; j < nall; ++j) {
      const int owner = atom->map(atom->tag[j]);
      if (owner < 0 || owner >= nlocal) {
        error->one(FLERR, "Missing local owner for ghost atom {} at slot {}",
                   atom->tag[j], j);
      }
      images(j) = images(owner);
    }
    d_candidate_to_model = publish(k_candidate_to_model);
  }

  // Retain the physical-to-model projection on the host for brick swaps
  // and the inverse projection for atom tallies and ensemble output.
  void project_nodes(int nlocal, int nall) {
    if (k_loc2model.extent(0) < std::size_t(nall)) {
      k_loc2model = DAT::tdual_int_1d("compact_canonical:loc2model", nall);
      k_model2loc = DAT::tdual_int_1d("compact_canonical:model2loc", nall);
    }
    atomKK->sync(Host, TYPE_MASK | (unique_sources ? TAG_MASK : 0));
    auto local = k_loc2model.view_host();
    auto physical = k_model2loc.view_host();
    int m = 0;
    for (int i = 0; i < nlocal; ++i) {
      if (host_type_map[atom->type[i] - 1] >= 0) {
        local(i) = m;
        physical(m++) = i;
      } else {
        local(i) = -1;
      }
    }
    owned = m;
    // An owned slot takes priority over periodic copies. For a remote
    // tag the first valid physical receive owns the model row, independent
    // of the representative selected by the LAMMPS atom map.
    if (unique_sources) {
      representatives.assign(nall, -1);
      std::copy_n(local.data(), nlocal, representatives.begin());
    }
    for (int j = nlocal; j < nall; ++j) {
      if (!extended || host_type_map[atom->type[j] - 1] < 0) {
        local(j) = -1;
        continue;
      }
      if (unique_sources) {
        const int slot = atom->map(atom->tag[j]);
        if (slot < 0 || slot >= nall) {
          error->one(FLERR,
                     "LAMMPS atom map returned slot {} for atom ID {}. "
                     "Expected a slot in [0, {}).",
                     slot, atom->tag[j], nall);
        }
        auto& row = representatives[slot];
        if (row >= 0) {
          local(j) = row;
          continue;
        }
        row = m;
      }
      local(j) = m;
      physical(m++) = j;
    }
    total = m;
    d_loc2model = publish(k_loc2model);
    d_model2loc = publish(k_model2loc);
  }

  using Shifts = Kokkos::View<ModelPeriodicImage*, DeviceType>;
  Shifts d_shifts;
  using Positions = Kokkos::View<double* [3], Kokkos::LayoutRight, DeviceType>;
  Positions d_positions;
  bigint cached_build_ = -1;
  int cached_nlocal_ = -1, cached_nghost_ = -1;
  std::vector<int> host_type_map;
  std::vector<std::int64_t> mapped_types;
  typename AT::t_int_1d d_identity;
  std::vector<int> representatives;
  DAT::tdual_int_1d k_loc2model;
  DAT::tdual_int_1d k_candidate_to_model;
};

}  // namespace LAMMPS_NS
