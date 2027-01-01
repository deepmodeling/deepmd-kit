// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef LMP_KOKKOS
#include "pair_deepmd_kokkos.h"

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>
#include <vector>

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pt2_metadata.h"

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

using namespace LAMMPS_NS;

namespace {
// Sum over the model nodes of their nine-component virial, the components in
// one pass, as an array reduction of Kokkos.
template <class DeviceType>
struct NodeVirialSum {
  using execution_space = typename DeviceType::execution_space;
  using value_type = double[];
  const unsigned value_count = 9;
  Kokkos::View<double*, DeviceType> atom_virial;

  KOKKOS_INLINE_FUNCTION void init(double sum[]) const {
    for (unsigned k = 0; k < value_count; ++k) {
      sum[k] = 0.0;
    }
  }
  KOKKOS_INLINE_FUNCTION void join(double sum[], const double other[]) const {
    for (unsigned k = 0; k < value_count; ++k) {
      sum[k] += other[k];
    }
  }
  KOKKOS_INLINE_FUNCTION void operator()(const int m, double sum[]) const {
    for (unsigned k = 0; k < value_count; ++k) {
      sum[k] += atom_virial(9 * m + k);
    }
  }
};
}  // namespace

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::retire_models() {
  Base::retire_models();
  slabs.reset();
  // A same-size explicit graph can require a different edge precision.
  edge_capacity = 0;
  d_edge_index = {};
  d_edge_vec_float = {};
  d_edge_vec = {};
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::settings(int narg, char** arg) {
  Base::settings(narg, arg);
  const auto& model = *this->primary;
  this->canonical_graph = model.uses_canonical_graph_inference();
  edge_vec_fp32 = model.uses_fp32_edge_vectors();
  if (this->comm->nprocs == 1 && this->canonical_graph &&
      model.canonical_graph_requires_source_csr() &&
      model.canonical_graph_requires_halo() && !model.has_long_range()) {
    const auto profile = detect_canonical_slab(arg[0]);
    if (profile.hops) {
      slabs.emplace(this->lmp, profile);
    }
  }
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::init_style() {
  PairDeepMD::init_style();

  if (!this->primary->supports_device_edge_inference()) {
    this->error->all(
        FLERR,
        "pair style deepmd/kk requires a graph or compact canonical .pt2 "
        "artifact. Use pair style deepmd for an nlist artifact.");
  }
  // A local edge graph folds ghost neighbours onto their local owner through
  // the atom map; without it the fold returns -1 and corrupts the graph.
  if (this->atom->map_style == Atom::MAP_NONE) {
    this->error->all(
        FLERR,
        "pair style deepmd/kk needs an atom map; add 'atom_modify map "
        "yes' to the input.");
  }
  this->requirements = {};
  this->requirements.single_model = this->ensemble.empty();
  this->requirements.long_range = this->long_range;
  if (this->canonical_graph) {
    this->requirements.include(*this->primary);
  }
  // The further models of an ensemble evaluate the graph of the first one,
  // so they take its cutoff, its input schema and its long-range module; the
  // graph carries the source CSR, and the halo exchange is planned, when any
  // of them reads it.
  for (auto& model : this->ensemble) {
    if (model.cutoff() != this->primary->cutoff() ||
        !model.supports_device_edge_inference() ||
        model.uses_fp32_edge_vectors() != edge_vec_fp32 ||
        model.uses_canonical_graph_inference() != this->canonical_graph ||
        model.has_long_range() != this->primary->has_long_range()) {
      this->error->all(
          FLERR,
          "pair style deepmd/kk evaluates the models of an ensemble on "
          "the graph of the first one, so they must share its cutoff, "
          "input schema and long-range module.");
    }
    if (this->canonical_graph) {
      this->requirements.include(model);
    }
  }
  // PairDeepMD::init_style() has confined a model with a long-range module to
  // a system periodic in every dimension or in none. The device edge path
  // passes such a module no cell, so a periodic system reaches it through the
  // compact canonical lower alone.
  if (this->long_range && !this->canonical_graph &&
      !this->domain->nonperiodic) {
    this->error->all(
        FLERR,
        "pair style deepmd/kk evaluates a periodic system with a "
        "long-range module only through the compact canonical lower. "
        "Use pair_style deepmd for this model.");
  }
  this->init_graph();
}

template <class DeviceType>
int PairDeepMDKokkos<DeviceType>::build_edges_device() {
  const int nlocal = this->atom->nlocal;
  const int nall = this->atom->nlocal + this->atom->nghost;
  this->compact_graph.nodes.refresh(this->multi_rank &&
                                    this->global_atoms.needs_membership());
  const int nnode_model = this->compact_graph.nodes.total;

  // === Neighbor list and atom views on the device ===
  NeighListKokkos<DeviceType>* k_list =
      static_cast<NeighListKokkos<DeviceType>*>(this->list);
  const int inum = k_list->inum;
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  auto d_ilist = k_list->d_ilist;

  this->atomKK->sync(this->execution_space, X_MASK | TYPE_MASK);
  auto x = this->atomKK->k_x.template view<DeviceType>();

  const double cut = this->cutoff;
  const double cutsq = cut * cut;
  auto loc2model = this->compact_graph.nodes.d_loc2model;
  auto candidate_to_model = this->compact_graph.nodes.d_candidate_to_model;
  auto model2loc = this->compact_graph.nodes.d_model2loc;

  // === Node types in the explicit graph's index layout ===
  auto type = this->atomKK->k_type.template view<DeviceType>();
  auto type_map = this->compact_graph.nodes.d_type_map;
  if ((int)d_model_type.extent(0) < nnode_model) {
    d_model_type = Kokkos::View<int*, DeviceType>("deepmd/kk:model_type", nall);
  }
  auto model_type = d_model_type;
  Kokkos::parallel_for(
      "deepmd/kk:mtype", Kokkos::RangePolicy<DeviceType>(0, nnode_model),
      KOKKOS_LAMBDA(const int m) {
        model_type(m) = type_map(type(model2loc(m)) - 1);
      });

  if ((int)d_edge_offset.extent(0) < nlocal + 1) {
    d_edge_offset = Kokkos::View<std::int64_t*, DeviceType>(
        "deepmd/kk:edge_offset", nlocal + 1);
  }
  auto edge_offset = d_edge_offset;
  // An include group can omit centers. Their counts must be zero before
  // the scan, including when storage is reused from a larger list.
  if (inum < nlocal) {
    Kokkos::deep_copy(typename DeviceType::execution_space(), edge_offset,
                      std::int64_t{0});
  }

  // === Pass 1: per-center edge count (0 for a virtual center) ===
  // A neighbour is the ghost's owner node (folded) or the ghost's own node
  // (extended); a neighbour imaging a virtual atom is skipped.
  Kokkos::parallel_for(
      "deepmd/kk:count", Kokkos::RangePolicy<DeviceType>(0, inum),
      KOKKOS_LAMBDA(const int ii) {
        const int i = d_ilist(ii);
        if (loc2model(i) < 0) {
          edge_offset(i) = 0;
          return;
        }
        const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
        const int jnum = d_numneigh(i);
        int c = 0;
        for (int jj = 0; jj < jnum; ++jj) {
          int j = d_neighbors(i, jj);
          j &= NEIGHMASK;
          if (candidate_to_model(j) < 0) {
            continue;
          }
          const double dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
          if (dx * dx + dy * dy + dz * dz < cutsq) {
            ++c;
          }
        }
        edge_offset(i) = c;
      });

  // === Exclusive prefix sum of the counts -> edge offsets, total = nedge ===
  // An empty subdomain (nlocal == 0) has no edges and must not read the scan
  // sentinel, which the empty scan would leave uninitialized.
  std::int64_t nedge_total = 0;
  if (nlocal > 0) {
    Kokkos::parallel_scan(
        "deepmd/kk:scan", Kokkos::RangePolicy<DeviceType>(0, nlocal),
        KOKKOS_LAMBDA(const int i, std::int64_t& update, const bool final) {
          const std::int64_t c = edge_offset(i);
          if (final) {
            edge_offset(i) = update;
          }
          update += c;
          if (final && i == nlocal - 1) {
            edge_offset(nlocal) = update;
          }
        });
    Kokkos::deep_copy(nedge_total, Kokkos::subview(d_edge_offset, nlocal));
  }
  if (nedge_total > std::numeric_limits<int>::max()) {
    this->error->one(
        FLERR,
        "The DeePMD Kokkos edge count exceeds the int32 graph-index limit");
  }
  const int nedge = static_cast<int>(nedge_total);

  // Keep the edge buffers allocated (non-null) even with no physical edges, so
  // an isolated-atom step still runs the model for its per-atom energy bias.
  const int want = nedge > 0 ? nedge : 1;
  if (edge_capacity < want) {
    const std::int64_t grown = static_cast<std::int64_t>(want) + want / 8 + 64;
    edge_capacity = static_cast<int>(grown > std::numeric_limits<int>::max()
                                         ? std::numeric_limits<int>::max()
                                         : grown);
    // Size in size_t: at multi-million-atom scale 3 * edge_capacity exceeds the
    // 32-bit range even though the edge count itself still fits int.
    d_edge_index = Kokkos::View<int*, DeviceType>(
        "deepmd/kk:edge_index", static_cast<std::size_t>(edge_capacity) * 2);
    if (edge_vec_fp32) {
      d_edge_vec_float = Kokkos::View<float*, DeviceType>(
          "deepmd/kk:edge_vec_float",
          static_cast<std::size_t>(edge_capacity) * 3);
      d_edge_vec = Kokkos::View<double*, DeviceType>();
    } else {
      d_edge_vec = Kokkos::View<double*, DeviceType>(
          "deepmd/kk:edge_vec", static_cast<std::size_t>(edge_capacity) * 3);
      d_edge_vec_float = Kokkos::View<float*, DeviceType>();
    }
  }
  auto edge_index = d_edge_index;
  auto edge_vec = d_edge_vec;
  auto edge_vec_float = d_edge_vec_float;
  const bool write_fp32_edge = edge_vec_fp32;
  const double inv_dist = 1.0 / this->dist_unit_cvt_factor;
  const std::int64_t nedge_l = nedge;

  // === Pass 2: emit model-space edges (src = neighbour node, dst = center
  // node; bond = x[j] - x[i]) ===
  Kokkos::parallel_for(
      "deepmd/kk:fill", Kokkos::RangePolicy<DeviceType>(0, inum),
      KOKKOS_LAMBDA(const int ii) {
        const int i = d_ilist(ii);
        const int mi = loc2model(i);
        if (mi < 0) {
          return;
        }
        const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
        const int jnum = d_numneigh(i);
        std::int64_t e = edge_offset(i);
        for (int jj = 0; jj < jnum; ++jj) {
          int j = d_neighbors(i, jj);
          j &= NEIGHMASK;
          const int mj = candidate_to_model(j);
          if (mj < 0) {
            continue;
          }
          const double dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
          if (dx * dx + dy * dy + dz * dz < cutsq) {
            edge_index(e) = mj;            // src (model node)
            edge_index(nedge_l + e) = mi;  // dst (model node)
            if (write_fp32_edge) {
              edge_vec_float(3 * e + 0) = static_cast<float>(dx * inv_dist);
              edge_vec_float(3 * e + 1) = static_cast<float>(dy * inv_dist);
              edge_vec_float(3 * e + 2) = static_cast<float>(dz * inv_dist);
            } else {
              edge_vec(3 * e + 0) = dx * inv_dist;
              edge_vec(3 * e + 1) = dy * inv_dist;
              edge_vec(3 * e + 2) = dz * inv_dist;
            }
            ++e;
          }
        }
      });
  return nedge;
}

template <class DeviceType>
const double* PairDeepMDKokkos<DeviceType>::model_node_positions() {
  this->atomKK->sync(this->execution_space, X_MASK);
  auto x = this->atomKK->k_x.template view<DeviceType>();
  // A long-range module reads the positions relative to the origin of the
  // box, as the plain pair style passes them, since its per-atom virial in a
  // periodic cell depends on the origin; other models read them only through
  // quantities that do not. Without virtual atoms the model nodes are the
  // leading atoms, whose coordinates are already those positions in the
  // length unit of the model at a conversion factor of one.
  const double x0 = this->long_range ? this->domain->boxlo[0] : 0.0;
  const double y0 = this->long_range ? this->domain->boxlo[1] : 0.0;
  const double z0 = this->long_range ? this->domain->boxlo[2] : 0.0;
  // The model borrows only contiguous double-precision Cartesian triples.
  if constexpr (std::is_same_v<typename decltype(x)::value_type, double>) {
    if (x.stride(0) == 3 && x.stride(1) == 1 &&
        !this->compact_graph.nodes.has_null_types &&
        this->dist_unit_cvt_factor == 1.0 && x0 == 0.0 && y0 == 0.0 &&
        z0 == 0.0) {
      return x.data();
    }
  }
  const int nnode_model = this->compact_graph.nodes.total;
  const auto size = 3 * static_cast<std::size_t>(nnode_model);
  if (d_coord_model.extent(0) < size) {
    d_coord_model =
        Kokkos::View<double*, DeviceType>("deepmd/kk:coord_model", size);
  }
  auto coord_model = d_coord_model;
  auto model2loc = this->compact_graph.nodes.d_model2loc;
  const double inv_dist = 1.0 / this->dist_unit_cvt_factor;
  Kokkos::parallel_for(
      "deepmd/kk:coord", Kokkos::RangePolicy<DeviceType>(0, nnode_model),
      KOKKOS_LAMBDA(const int m) {
        const int i = model2loc(m);
        const auto offset = 3 * static_cast<std::size_t>(m);
        coord_model(offset) = (x(i, 0) - x0) * inv_dist;
        coord_model(offset + 1) = (x(i, 1) - y0) * inv_dist;
        coord_model(offset + 2) = (x(i, 2) - z0) * inv_dist;
      });
  return coord_model.data();
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::compute(int eflag, int vflag) {
  this->compute_device(*this, *this->primary, eflag, vflag);
}

template <class DeviceType>
typename PairDeepMDKokkos<DeviceType>::Inputs
PairDeepMDKokkos<DeviceType>::prepare_inputs(const ModelKokkosStep& frame) {
  Inputs input;
  auto& graph = this->compact_graph;
  input.atomic = this->step_parameters();
  if (this->canonical_graph) {
    if (this->long_range && (frame.rows || this->multi_rank)) {
      input.positions = model_node_positions();
      if (!this->domain->nonperiodic) {
        input.cell = model_cell(*this->domain, this->dist_unit_cvt_factor);
      }
    }
    return input;
  }
  // Ghost-only ranks relay model rows. Empty ranks join the graph-size
  // check before any rank enters the first feature exchange.
  if (this->multi_rank) {
    input.comm.emplace(graph.nodes.has_null_types
                           ? this->halo_exchange.projected_neighbors(
                                 *this->comm, graph, &this->world)
                           : this->make_comm_nlist());
  }
  if (graph.nodes.owned || input.comm) {
    input.positions = model_node_positions();
  }
  if (graph.nodes.has_null_types && !input.atomic.empty()) {
    // Compaction preserves owner order, so the retained rows can move
    // toward the beginning of the same parameter array.
    const auto model2loc = graph.nodes.k_model2loc.view_host();
    const auto dim = static_cast<std::size_t>(this->dim_aparam);
    for (int m = 0; m < graph.nodes.owned; ++m) {
      const int i = model2loc(m);
      if (i != m) {
        std::copy_n(input.atomic.begin() + i * dim, dim,
                    input.atomic.begin() + m * dim);
      }
    }
    input.atomic.resize(graph.nodes.owned * dim);
  }
  return input;
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::evaluate_model(
    deepmd_compat::DeepPot& model,
    const ModelKokkosStep& frame,
    const Inputs& input,
    double* atomic_virial,
    const DP_CanonicalStep* step) {
  auto& graph = this->compact_graph;
  if (frame.partitioned) {
    auto* list = static_cast<NeighListKokkos<DeviceType>*>(this->list);
    slabs->evaluate(graph, *list, this->cutoff, this->dist_unit_cvt_factor,
                    model, frame.stream, this->d_out_force, this->d_atom_energy,
                    this->d_graph_virial, this->d_atom_virial, frame.global,
                    frame.per_atom);
    return;
  }
  if (this->canonical_graph) {
    const auto [halo, source_row_ptr, source_order] =
        frame.partition.for_model(model, graph, atomic_virial != nullptr);
    void* world = (this->long_range || halo) && this->multi_rank
                      ? static_cast<void*>(&this->world)
                      : nullptr;
    const double* cell = this->long_range && !this->domain->nonperiodic
                             ? input.cell.data()
                             : nullptr;
    model.compute_canonical_graph_gpu(
        frame.energy ? this->d_atom_energy.data() : nullptr,
        step ? nullptr : this->d_out_force.data(),
        frame.global ? this->d_graph_virial.data() : nullptr, atomic_virial,
        graph.d_model_type.data(), graph.d_source.data(), DP_CANONICAL_INDEX32,
        graph.d_edge_vec.data(), graph.d_destination_row_ptr.data(),
        source_row_ptr, source_order, input.positions, world, halo, cell,
        graph.nodes.owned, frame.rows, graph.storage_count, frame.stream, step);
    return;
  }
  if (graph.nodes.owned || input.comm) {
    const auto evaluate = [&](const auto* edges) {
      model.compute_edges_gpu(
          this->d_atom_energy.data(), this->d_out_force.data(),
          frame.per_atom ? this->d_atom_virial.data() : nullptr,
          input.positions, d_model_type.data(), d_edge_index.data(), edges,
          graph.nodes.owned, frame.edges, this->fparam, input.atomic,
          graph.nodes.total, input.comm ? &*input.comm : nullptr);
    };
    if (edge_vec_fp32) {
      evaluate(d_edge_vec_float.data());
    } else {
      evaluate(d_edge_vec.data());
    }
  }
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::reduce_node_virial() {
  // Explicit edge inputs return per-node contributions over both the
  // local and extended ghost rows of this rank.
  Kokkos::parallel_reduce(
      "deepmd/kk:vsum",
      Kokkos::RangePolicy<DeviceType>(this->compact_graph.step_space(), 0,
                                      this->compact_graph.nodes.total),
      NodeVirialSum<DeviceType>{9, this->d_atom_virial}, this->d_graph_virial);
}

namespace LAMMPS_NS {
template class PairDeepMDKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairDeepMDKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
