// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef LMP_KOKKOS
#include "pair_deepmd_kokkos.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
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
PairDeepMDKokkos<DeviceType>::PairDeepMDKokkos(LAMMPS* lmp)
    : PairDeepMD(lmp),
      compact_graph(lmp),
      slabs(lmp),
      multi_rank(false),
      edge_capacity(0),
      edge_vec_fp32(false),
      canonical_graph(false),
      device_path_ok(false),
      reverse_used_host(false) {
  respa_enable = 0;
  kokkosable = 1;
  atomKK = (AtomKokkos*)atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  reverse_comm_device = 1;
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::settings(int narg, char** arg) {
  PairDeepMD::settings(narg, arg);
  halo_exchange.invalidate();
  slab_profile = {};
  if (comm->nprocs == 1 && ensemble.empty() &&
      deep_pot.uses_canonical_graph_inference() &&
      deep_pot.canonical_graph_requires_source_csr() &&
      !deep_pot.has_long_range()) {
    slab_profile = detect_canonical_slab(arg[0]);
  }
}

template <class DeviceType>
int PairDeepMDKokkos<DeviceType>::model_device() {
  return kokkos_model_device<DeviceType>(error);
}

template <class DeviceType>
int PairDeepMDKokkos<DeviceType>::pack_reverse_comm(int n,
                                                    int first,
                                                    double* buf) {
  if (ghost_fold.folds_rows()) {
    return ghost_fold.pack_rows(n, first, buf);
  }
  reverse_used_host = true;
  atomKK->sync(Host, F_MASK);
  double** f = atom->f;
  int m = 0;
  const int last = first + n;
  for (int i = first; i < last; ++i) {
    buf[m++] = f[i][0];
    buf[m++] = f[i][1];
    buf[m++] = f[i][2];
  }
  return m;
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::unpack_reverse_comm(int n,
                                                       int* list,
                                                       double* buf) {
  if (ghost_fold.folds_rows()) {
    ghost_fold.unpack_rows(n, list, buf);
    return;
  }
  reverse_used_host = true;
  atomKK->sync(Host, F_MASK);
  double** f = atom->f;
  int m = 0;
  for (int i = 0; i < n; ++i) {
    const int j = list[i];
    f[j][0] += buf[m++];
    f[j][1] += buf[m++];
    f[j][2] += buf[m++];
  }
  atomKK->modified(Host, F_MASK);
}

template <class DeviceType>
int PairDeepMDKokkos<DeviceType>::pack_reverse_comm_kokkos(
    int n, int first, DeepMDKokkosCommBuffer& buf) {
  if (ghost_fold.folds_rows()) {
    return ghost_fold.pack_rows(n, first, buf);
  }
  auto d_buf = buf.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  const int first_i = first;
  Kokkos::parallel_for(
      "deepmd/kk:pack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
      KOKKOS_LAMBDA(const int i) {
        d_buf(3 * i + 0) = f(first_i + i, 0);
        d_buf(3 * i + 1) = f(first_i + i, 1);
        d_buf(3 * i + 2) = f(first_i + i, 2);
      });
  return n * 3;
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::unpack_reverse_comm_kokkos(
    int n, DAT::tdual_int_1d list, DeepMDKokkosCommBuffer& buf) {
  if (ghost_fold.folds_rows()) {
    ghost_fold.unpack_rows(n, list, buf);
    return;
  }
  auto d_buf = buf.template view<DeviceType>();
  auto d_list = list.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  Kokkos::parallel_for(
      "deepmd/kk:unpack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
      KOKKOS_LAMBDA(const int i) {
        const int j = d_list(i);
        f(j, 0) += d_buf(3 * i + 0);
        f(j, 1) += d_buf(3 * i + 1);
        f(j, 2) += d_buf(3 * i + 2);
      });
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::init_style() {
  // Base setup and the full neighbor-list request.
  PairDeepMD::init_style();

  // The constructor runs before LAMMPS confirms that KOKKOS is enabled, so
  // the virial of the graph is allocated here, once: its address stays fixed
  // from run to run, as the replay of a graph without halo nodes keys on it.
  if (!d_graph_virial.is_allocated()) {
    d_graph_virial =
        Kokkos::View<double[9], DeviceType>("deepmd/kk:graph_virial");
  }
  device_path_ok = deep_pot.supports_device_edge_inference();
  if (!device_path_ok) {
    error->all(
        FLERR,
        "pair style deepmd/kk requires an edge-input or graph-input .pt2 "
        "artifact; use pair style deepmd for an nlist artifact.");
  }
  // Domain decomposition uses the extended (local + ghost) node set: the model
  // computes per-node forces and the reverse communication folds the ghost
  // forces onto their owners. A single rank uses the folded minimum-image node
  // set. Message-passing models additionally receive communication metadata
  // through compute_edges_gpu.
  multi_rank = (comm->nprocs > 1);
  // A local edge graph folds ghost neighbours onto their local owner through
  // the atom map; without it the fold returns -1 and corrupts the graph.
  if (atom->map_style == Atom::MAP_NONE) {
    error->all(FLERR,
               "pair style deepmd/kk needs an atom map; add 'atom_modify map "
               "yes' to the input.");
  }
  // Runtime frame (fparam) and per-atom (aparam) parameters are threaded to the
  // device edge path in compute().  A charge/spin condition needs no threading:
  // compute_edges_gpu draws it from the model, and settings() has already fixed
  // the model on the condition the pair_style line asked for.

  // Route the base full request to the Kokkos device neighbor build.
  auto request = neighbor->find_request(this);
  request->set_kokkos_device(std::is_same<DeviceType, LMPDeviceType>::value);
  request->set_kokkos_host(false);
  request->enable_full();
  edge_vec_fp32 = deep_pot.uses_fp32_edge_vectors();
  canonical_graph = deep_pot.uses_canonical_graph_inference();
  requirements = {};
  requirements.single_model = ensemble.empty();
  requirements.long_range = long_range;
  if (canonical_graph) {
    requirements.include(deep_pot);
  }
  // The further models of an ensemble evaluate the graph of the first one,
  // so they take its cutoff, its input schema and its long-range module; the
  // graph carries the source CSR, and the halo exchange is planned, when any
  // of them reads it.
  for (auto& model : ensemble) {
    if (model.cutoff() != deep_pot.cutoff() ||
        !model.supports_device_edge_inference() ||
        model.uses_fp32_edge_vectors() != edge_vec_fp32 ||
        model.uses_canonical_graph_inference() != canonical_graph ||
        model.has_long_range() != deep_pot.has_long_range()) {
      error->all(FLERR,
                 "pair style deepmd/kk evaluates the models of an ensemble on "
                 "the graph of the first one, so they must share its cutoff, "
                 "input schema and long-range module.");
    }
    if (canonical_graph) {
      requirements.include(model);
    }
  }
  // PairDeepMD::init_style() has confined a model with a long-range module to
  // a system periodic in every dimension or in none. The device edge path
  // passes such a module no cell, so a periodic system reaches it through the
  // compact canonical lower alone.
  if (long_range && !canonical_graph && !domain->nonperiodic) {
    error->all(FLERR,
               "pair style deepmd/kk evaluates a periodic system with a "
               "long-range module only through a compressed DPA4C model frozen "
               "for a CUDA device; use pair_style deepmd for this model.");
  }
  // Force exchange transfers three values per atom. Centroid per-atom virial
  // uses nine values, and the outputs of an ensemble three per model, even
  // though the Kokkos full-list request runs newton off, so comm_reverse_off
  // reserves the classic host buffer for the wider modes.
  comm_reverse = 3;
  comm_reverse_off = std::max(9, model_deviation.width());

  // The model node set is shared by both input schemas; type_idx_map is
  // populated by the base coeff().
  const bool fold_images =
      requirements.reads_halo && requirements.single_short_range();
  compact_graph.setup(type_idx_map, multi_rank, fold_images);
}

template <class DeviceType>
int PairDeepMDKokkos<DeviceType>::build_edges_device() {
  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  compact_graph.refresh_nodes(multi_rank && global_atoms.needs_membership());
  const int nnode_model = compact_graph.nnode_model;

  // === Neighbor list and atom views on the device ===
  NeighListKokkos<DeviceType>* k_list =
      static_cast<NeighListKokkos<DeviceType>*>(list);
  const int inum = k_list->inum;
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  auto d_ilist = k_list->d_ilist;

  atomKK->sync(execution_space, X_MASK | TYPE_MASK);
  auto x = atomKK->k_x.template view<DeviceType>();

  const double cut = cutoff;
  const double cutsq = cut * cut;
  auto loc2model = compact_graph.d_loc2model;
  auto candidate_to_model = compact_graph.d_candidate_to_model;
  auto model2loc = compact_graph.d_model2loc;

  // === Node types in the edge-input schema's index layout ===
  auto type = atomKK->k_type.template view<DeviceType>();
  auto type_map = compact_graph.d_type_map;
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
    error->one(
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
  const double inv_dist = 1.0 / dist_unit_cvt_factor;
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
  atomKK->sync(execution_space, X_MASK);
  auto x = atomKK->k_x.template view<DeviceType>();
  // A long-range module reads the positions relative to the origin of the
  // box, as the plain pair style passes them, since its per-atom virial in a
  // periodic cell depends on the origin; other models read them only through
  // quantities that do not. Without virtual atoms the model nodes are the
  // leading atoms, whose coordinates are already those positions in the
  // length unit of the model at a conversion factor of one.
  const double x0 = long_range ? domain->boxlo[0] : 0.0;
  const double y0 = long_range ? domain->boxlo[1] : 0.0;
  const double z0 = long_range ? domain->boxlo[2] : 0.0;
  if (!compact_graph.has_null_types && dist_unit_cvt_factor == 1.0 &&
      x0 == 0.0 && y0 == 0.0 && z0 == 0.0) {
    return x.data();
  }
  const int nnode_model = compact_graph.nnode_model;
  if ((int)d_coord_model.extent(0) < 3 * nnode_model) {
    d_coord_model = Kokkos::View<double*, DeviceType>("deepmd/kk:coord_model",
                                                      3 * nnode_model);
  }
  auto coord_model = d_coord_model;
  auto model2loc = compact_graph.d_model2loc;
  const double inv_dist = 1.0 / dist_unit_cvt_factor;
  Kokkos::parallel_for(
      "deepmd/kk:coord", Kokkos::RangePolicy<DeviceType>(0, nnode_model),
      KOKKOS_LAMBDA(const int m) {
        const int i = model2loc(m);
        coord_model(3 * m + 0) = (x(i, 0) - x0) * inv_dist;
        coord_model(3 * m + 1) = (x(i, 1) - y0) * inv_dist;
        coord_model(3 * m + 2) = (x(i, 2) - z0) * inv_dist;
      });
  return coord_model.data();
}

template <class DeviceType>
template <class T>
void PairDeepMDKokkos<DeviceType>::scatter_force(const T* force) {
  const int nodes = scatter_rows;
  const auto* model2loc =
      compact_graph.halo_mapping() ? compact_graph.d_model2loc.data() : nullptr;
  const double fscale = scale[1][1] * force_unit_cvt_factor;
  const auto destination = compact_graph.force_target;
  const auto* count = compact_graph.guarded_count();
  const auto capacity = compact_graph.storage_count;
  Kokkos::parallel_for(
      "deepmd/kk:scatter_f",
      Kokkos::RangePolicy<DeviceType>(compact_graph.step_space(), 0, nodes),
      KOKKOS_LAMBDA(const int m) {
        const auto f = destination();
        if (m >= f.nodes || (count && *count > capacity)) {
          return;
        }
        const int i = model2loc ? model2loc[m] : m;
        f(i, 0) += fscale * force[3 * m + 0];
        f(i, 1) += fscale * force[3 * m + 1];
        f(i, 2) += fscale * force[3 * m + 2];
      });
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::compute(int eflag, int vflag) {
  if (!device_path_ok) {
    error->all(FLERR,
               "pair style deepmd/kk cannot execute this model input schema.");
  }
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "6-element atomic virial is not supported. Use compute "
               "centroid/stress/atom command for 9-element atomic virial.");
  }

  const int nlocal = atom->nlocal;
  int nedge = 0;
  // The source CSR feeds the source-attributed per-atom virial, and every
  // force assembly of an artifact that groups edges by source.
  void* const model_stream =
      compact_canonical_stream(typename DeviceType::execution_space());
  const bool source_csr = requirements.source_csr || cvflag_atom;
  const bool deviation = model_deviation.due();
  // An ensemble stores each model's unscaled force for comparison. All
  // other canonical steps can consume forces on the shared stream.
  const bool direct = canonical_graph && model_stream && !deviation;
  // A short-range step with a halo retries collectively. Whether the
  // consumer also needs a source ordering is independent of that decision.
  const bool short_range = direct && !long_range;
  const bool independent =
      short_range && !multi_rank && requirements.source_csr;
  // A frame tally at a run boundary shares the same graph as force-only
  // steps. Otherwise an intermittent tally changes both output addresses.
  const bool fixed_tallies =
      requirements.source_csr || (multi_rank && canonical_graph &&
                                  (short_range || !requirements.reads_halo));
  const bool global = vflag_global || deviation || fixed_tallies;
  const bool per_atom = cvflag_atom || (!canonical_graph && global);
  auto* device_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  bool partitioned = false;
  CanonicalDomain partition;
  int model_rows = 0;
  if (canonical_graph) {
    // Membership changes rebuild the swap plan on all ranks, including
    // ranks that have no model nodes and skip the subsequent evaluation.
    const auto bounds = compact_graph.prepare(device_list, multi_rank);
    partition =
        compact_graph.partition(halo_exchange, device_list, requirements,
                                neighbor->ago == 0, direct, cvflag_atom);
    partitioned =
        independent && slabs.needed(slab_profile, compact_graph, *device_list,
                                    bounds, type_idx_map);
    if (partitioned) {
      model_rows = compact_graph.nnode_model;
    } else {
      const auto sizing = compact_graph.edge_storage(partition, independent);
      // A collective replay keeps the producer on the caller stream so
      // a change in the fill schedule cannot alter one rank's graph key.
      model_rows = compact_graph.materialize(
          device_list, cutoff, dist_unit_cvt_factor, source_csr,
          multi_rank && !partition.halo && !long_range,
          short_range && !partition.collective && !domain->box_change, sizing);
    }
#ifdef DEEPMD_CANONICAL_BINDING
    if (compact_graph.nodes_refreshed_last_build &&
        deepmd::canonical_profiling()) {
      deepmd::canonical_profile(model_device())
          << "event=geometry rank=" << comm->me
          << " owned=" << compact_graph.nloc_model << " nodes=" << model_rows
          << " images=" << atom->nghost << " candidates=" << bounds.total
          << " storage=" << compact_graph.storage_count
          << " fixed=" << compact_graph.fixed_extent
          << " replicas=" << (partitioned ? slabs.replicas() : 0) << '\n';
    }
#endif
  } else {
    nedge = build_edges_device();
    model_rows = compact_graph.nnode_model;
  }
  const int nloc_m = compact_graph.nloc_model;    // local nodes (energy)
  const int nnode_m = compact_graph.nnode_model;  // all nodes (force / virial)

  const bool fold_force = partition.fold;
  const bool collective_retry = partition.retry;
  scatter_rows = fold_force ? nloc_m : model_rows;
  global_atoms.update(deep_pot, ensemble, atom->natoms, nloc_m, world,
                      multi_rank, compact_graph.nodes_refreshed_last_build);

  // Energy is per local node; force / virial span the model node set, which is
  // the local atoms (folded) or local + real ghost atoms (extended). The two
  // extents grow independently: under domain decomposition ``nlocal`` and the
  // node count need not move together, so a shared guard could leave the
  // energy buffer short when ``nlocal`` grows while the node count does not.
  // Sized by the node set rather than by every atom, the buffers of a folded
  // run keep their addresses while the ghost count fluctuates, which lets an
  // unchanged evaluation be replayed.
  const int nall = atom->nlocal + atom->nghost;
  if ((int)d_atom_energy.extent(0) < nlocal) {
    d_atom_energy =
        Kokkos::View<double*, DeviceType>("deepmd/kk:atom_energy", nlocal);
  }
  const bool buffered = !direct || partitioned || collective_retry;
  const auto force_size = 3 * static_cast<std::size_t>(scatter_rows);
  if (buffered && d_out_force.extent(0) < force_size) {
    d_out_force =
        Kokkos::View<double*, DeviceType>("deepmd/kk:out_force", force_size);
  }
  if (per_atom &&
      d_atom_virial.extent(0) < 9 * static_cast<std::size_t>(model_rows)) {
    d_atom_virial = Kokkos::View<double*, DeviceType>(
        "deepmd/kk:atom_virial", 9 * static_cast<std::size_t>(model_rows));
  }

  // Runtime frame (fparam) and per-atom (aparam) parameters, built per step
  // from the same sources as the standalone pair (compute / fix / ttm or a
  // uniform setting). Empty vectors fall back to the model's stored defaults.
  std::vector<double> aparam_step;
  if (do_compute_aparam || do_compute_fparam) {
    prepare_parameter_computes(lmp);
  }
  if (do_compute_aparam) {
    make_aparam_from_compute(aparam_step);
  } else if (aparam.size() > 0) {
    make_uniform_aparam(aparam_step, aparam, nlocal);
  } else if (do_ttm) {
#ifdef USE_TTM
    if (dim_aparam > 0) {
      make_ttm_aparam(aparam_step);
    } else if (dim_fparam > 0) {
      make_ttm_fparam(fparam);
    }
#endif
  }
  if (do_compute_fparam) {
    make_fparam_from_compute(fparam);
  } else if (do_fix_fparam) {
    make_fparam_from_fix(fparam);
  }

  // ``aparam`` is built in LAMMPS local order; when virtual atoms drop nodes it
  // must be compacted into model-node order (the first ``nloc_model`` nodes) so
  // it aligns with the atoms the model consumes.
  if (compact_graph.has_null_types && dim_aparam > 0 && !aparam_step.empty()) {
    auto h_m2l = compact_graph.k_model2loc.view_host();
    std::vector<double> aparam_model(static_cast<std::size_t>(nloc_m) *
                                     dim_aparam);
    for (int m = 0; m < nloc_m; ++m) {
      const int i = h_m2l(m);
      for (int k = 0; k < dim_aparam; ++k) {
        aparam_model[static_cast<std::size_t>(m) * dim_aparam + k] =
            aparam_step[static_cast<std::size_t>(i) * dim_aparam + k];
      }
    }
    aparam_step.swap(aparam_model);
  }

  // Send/recv swap metadata for a message-passing model under domain
  // decomposition: ghost features are exchanged across ranks inside the forward
  // pass. It is passed only when the raw LAMMPS atom indices in the swap lists
  // match the model-node indices, i.e. when no virtual (NULL-type) atoms
  // compact the node set; otherwise the extended edge-input path is rejected.
  deepmd_compat::InputNlist comm_list;
  const deepmd_compat::InputNlist* comm_ptr = nullptr;
  if (!canonical_graph && multi_rank && !compact_graph.has_null_types) {
    comm_list = make_comm_nlist();
    comm_ptr = &comm_list;
  }

  // Every rank participates in a long-range partition, including empty ones.
  const bool joins_long_range = long_range && multi_rank;
  const bool evaluates =
      (canonical_graph && (nnode_m > 0 || joins_long_range)) ||
      (!canonical_graph && (nloc_m > 0 || comm_ptr != nullptr));
  // Every edge-input model takes the positions of the model nodes, and a
  // compact canonical model reads them only with a long-range module. Their
  // gather is enqueued before the fence of the evaluation, and on the
  // canonical path on the stream that the model shares.
  const double* coord_ptr = evaluates && (!canonical_graph || long_range)
                                ? model_node_positions()
                                : nullptr;
  // A long-range module reads the cell of a periodic system, row-major with
  // the lattice vectors as rows, in the length unit of the model, and no
  // cell for a non-periodic one.
  const double* h = domain->h;
  std::array<double, 9> cell = {h[0], 0.0,  0.0,  h[5], h[1],
                                0.0,  h[4], h[3], h[2]};
  for (double& entry : cell) {
    entry /= dist_unit_cvt_factor;
  }
  const double* cell_ptr =
      long_range && !domain->nonperiodic ? cell.data() : nullptr;

  reverse_used_host = false;
  // The KOKKOS package runs 'newton off', so the integrator's force_clear only
  // zeros the local forces (f[0, nlocal)); the ghost slots f[nlocal, nall) are
  // left untouched. The extended scatter writes ghost slots and folds them onto
  // their owners by reverse communication, so those slots must be zeroed first,
  // or their contribution accumulates across steps.
  atomKK->sync(execution_space, F_MASK);
  auto f = atomKK->k_f.template view<DeviceType>();
  compact_graph.bind_force(f);
  if (multi_rank && !fold_force) {
    Kokkos::parallel_for(
        "deepmd/kk:clear_ghost_f",
        Kokkos::RangePolicy<DeviceType>(nlocal, nall),
        KOKKOS_LAMBDA(const int m) {
          f(m, 0) = 0.0;
          f(m, 1) = 0.0;
          f(m, 2) = 0.0;
        });
  }

  DP_CanonicalStep step{};
  const auto prepare_step = [&] {
    compact_graph.prepare_step(step, step_layout,
                               scale[1][1] * force_unit_cvt_factor,
                               collective_retry ? d_out_force.data() : nullptr);
  };
  if (direct && !partitioned) {
    step.context = this;
    step.bind_stream = [](void* context, void* stream) {
      static_cast<PairDeepMDKokkos*>(context)->compact_graph.bind_stream(
          stream);
    };
    prepare_step();
    if (compact_graph.deferred) {
      step.fill = [](void* context) {
        static_cast<PairDeepMDKokkos*>(context)->compact_graph.launch_fill();
      };
    }
    if (collective_retry) {
      // A speculative submission overwrites only this pair's contribution.
      // The in-graph fold returns the owned prefix. The caller's centroid
      // fold also needs the ghost suffix after the partition accepts it.
      step.consume = [](void* context, const DP_DeviceField* fields, int) {
        auto* pair = static_cast<PairDeepMDKokkos*>(context);
        pair->compact_graph.stage_vector(fields[0], pair->d_out_force,
                                         pair->scatter_rows);
      };
    } else {
      step.consume = [](void* context, const DP_DeviceField* fields, int) {
        auto* pair = static_cast<PairDeepMDKokkos*>(context);
        if (fields[0].item_size == sizeof(float)) {
          pair->scatter_force(static_cast<const float*>(fields[0].data));
        } else {
          pair->scatter_force(static_cast<const double*>(fields[0].data));
        }
      };
    }
  }
  const auto row_bound = short_range && requirements.source_csr && !partitioned
                             ? device_list->d_neighbors.extent(1)
                             : 0;
  CanonicalHaloBindings<DeviceType> bindings(
      compact_graph, partition, world, row_bound,
      !cvflag_atom && !domain->box_change && scale[1][1] == 1.0);

  // Legacy edge inputs supply per-node contributions to the global virial.
  // Canonical inputs can request the two tallies independently.
  const auto evaluate = [&](deepmd_compat::DeepPot& model,
                            double* const atom_virial) {
    // The canonical evaluation overwrites every output entry the step reads,
    // so only its absence leaves outputs to clear; the virial of the graph
    // is read on the canonical path alone.
    if (!canonical_graph || nnode_m == 0) {
      if (!direct) {
        Kokkos::deep_copy(d_out_force, 0.0);
      }
      Kokkos::deep_copy(d_atom_energy, 0.0);
      if (per_atom) {
        Kokkos::deep_copy(d_atom_virial, 0.0);
      }
    }
    if (canonical_graph && nnode_m == 0) {
      Kokkos::deep_copy(d_graph_virial, 0.0);
    }
    if (!evaluates) {
      return;
    }
    // Fully device-resident inference: raw device pointers in and out. The
    // compact canonical model is enqueued on the Kokkos stream that builds
    // its graph and scatters its forces, so the three stay ordered without a
    // host synchronization. The edge-input models, and every model of an
    // execution space without a CUDA stream to share, run on PyTorch's own
    // stream, so the Kokkos work is fenced before the model reads the edges,
    // and the model synchronizes the device before returning its outputs.
    if (!canonical_graph || model_stream == nullptr) {
      Kokkos::fence();
    }
    const auto* model_halo = partition.for_model(model);
    void* const world_ptr = (long_range || model_halo != nullptr) && multi_rank
                                ? static_cast<void*>(&world)
                                : nullptr;
    try {
      if (partitioned) {
        slabs.evaluate(slab_profile, compact_graph, *device_list, cutoff,
                       dist_unit_cvt_factor, model, model_stream, d_out_force,
                       d_atom_energy, d_graph_virial, d_atom_virial, global,
                       per_atom);
      } else if (canonical_graph) {
        model.compute_canonical_graph_gpu(
            !direct || fixed_tallies || eflag_global || eflag_atom
                ? d_atom_energy.data()
                : nullptr,
            direct ? nullptr : d_out_force.data(),
            global ? d_graph_virial.data() : nullptr, atom_virial,
            compact_graph.d_model_type.data(), compact_graph.d_source.data(),
            DP_CANONICAL_INDEX32, compact_graph.d_edge_vec.data(),
            compact_graph.d_destination_row_ptr.data(),
            source_csr ? compact_graph.d_source_row_ptr.data() : nullptr,
            source_csr ? compact_graph.d_source_order.data() : nullptr,
            coord_ptr, world_ptr, model_halo, cell_ptr, nloc_m, model_rows,
            compact_graph.storage_count, model_stream,
            direct ? &step : nullptr);
      } else if (edge_vec_fp32) {
        model.compute_edges_gpu(
            d_atom_energy.data(), d_out_force.data(),
            per_atom ? d_atom_virial.data() : nullptr, coord_ptr,
            d_model_type.data(), d_edge_index.data(), d_edge_vec_float.data(),
            nloc_m, nedge, fparam, aparam_step, nnode_m, comm_ptr);
      } else {
        model.compute_edges_gpu(d_atom_energy.data(), d_out_force.data(),
                                per_atom ? d_atom_virial.data() : nullptr,
                                coord_ptr, d_model_type.data(),
                                d_edge_index.data(), d_edge_vec.data(), nloc_m,
                                nedge, fparam, aparam_step, nnode_m, comm_ptr);
      }
    } catch (deepmd_compat::deepmd_exception& e) {
      error->one(FLERR, e.what());
    }
  };
  double e_sum = 0.0;
  std::vector<double> model_virial;
  for (;;) {
    evaluate(deep_pot, cvflag_atom ? d_atom_virial.data() : nullptr);
#ifdef DEEPMD_CANONICAL_BINDING
    if (bindings.repeat()) {
      if (deepmd::canonical_profiling()) {
        deepmd::canonical_profile(model_device())
            << "event=retry rank=" << comm->me
            << " storage=" << compact_graph.storage_count << '\n';
      }
      prepare_step();
      continue;
    }
#endif
    if (eflag_global) {
      auto atom_energy = d_atom_energy;
      Kokkos::parallel_reduce(
          "deepmd/kk:esum", Kokkos::RangePolicy<DeviceType>(0, nloc_m),
          KOKKOS_LAMBDA(const int m, double& acc) { acc += atom_energy(m); },
          e_sum);
    }
    if (vflag_global) {
      model_virial = output_virial();
    }
    const bool tally_ready = vflag_global || (eflag_global && nloc_m > 0);
    if (!independent || partitioned || !compact_graph.overflow(tally_ready)) {
      break;
    }
    compact_graph.retry(false);
    prepare_step();
  }

  if (buffered) {
    scatter_force(d_out_force.data());
  }
  atomKK->modified(execution_space, F_MASK);
  if (multi_rank && !fold_force) {
    ghost_fold.fold(comm, world, this, 3);
    if (reverse_used_host) {
      atomKK->sync(execution_space, F_MASK);
    }
  }

  if (eflag_global) {
    eng_vdwl += scale[1][1] * e_sum * ener_unit_cvt_factor;
  }

  if (vflag_global) {
    // Map the 9-component virial to the LAMMPS global 6 (xx, yy, zz, xy, xz,
    // yz), matching the standalone pair's index map.
    const int comp[6] = {0, 4, 8, 3, 6, 7};
    for (int k = 0; k < 6; ++k) {
      virial[k] += scale[1][1] * model_virial[comp[k]] * ener_unit_cvt_factor;
    }
  }

  if (eflag_atom) {
    compact_graph.copy_local_energies(
        d_atom_energy, scale[1][1] * ener_unit_cvt_factor, eatom);
  }

  if (cvflag_atom) {
    compact_graph.add_atom_virials(d_atom_virial,
                                   scale[1][1] * ener_unit_cvt_factor, cvatom,
                                   ghost_fold, this);
  }

  // === Evaluate the further models of an ensemble ===
  // At a step that writes the model deviation the further models evaluate the
  // graph of the first one, once its outputs are consumed, into the same
  // buffers; the rows of the ghost atoms of an extended node set are folded
  // onto their owners.
  if (deviation) {
    store_outputs(0);
    for (std::size_t kk = 0; kk < ensemble.size(); ++kk) {
      evaluate(ensemble[kk], nullptr);
      store_outputs(static_cast<int>(kk) + 1);
    }
    if (multi_rank) {
      ghost_fold.fold(comm, world, this, model_deviation.rows(),
                      model_deviation.width());
    }
    model_deviation.write();
  }
}

template <class DeviceType>
std::vector<double> PairDeepMDKokkos<DeviceType>::output_virial() {
  // A compact canonical artifact returns the virial of the whole graph; the
  // per-node virial of the edge-input form sums over all nodes (local and
  // extended ghost) to the reduced virial of the edges of this rank.
  const auto space = compact_graph.step_space();
  if (!canonical_graph) {
    Kokkos::parallel_reduce(
        "deepmd/kk:vsum",
        Kokkos::RangePolicy<DeviceType>(space, 0, compact_graph.nnode_model),
        NodeVirialSum<DeviceType>{9, d_atom_virial}, d_graph_virial);
  }
  std::vector<double> result(9);
  Kokkos::View<double[9], Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
      result.data());
  Kokkos::deep_copy(space, host, d_graph_virial);
  space.fence("deepmd/kk:graph_virial");
  return result;
}

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::store_outputs(const int model) {
  const int nnode_model = compact_graph.nnode_model;
  std::vector<double> node_force(static_cast<std::size_t>(3) * nnode_model);
  Kokkos::deep_copy(
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
          node_force.data(), node_force.size()),
      Kokkos::subview(d_out_force, Kokkos::make_pair(0, 3 * nnode_model)));
  // The rows span every local and ghost atom; an atom without a model node
  // keeps a zero force.
  auto h_m2l = compact_graph.k_model2loc.view_host();
  std::vector<double> force(
      static_cast<std::size_t>(3) * (atom->nlocal + atom->nghost), 0.0);
  for (int m = 0; m < nnode_model; ++m) {
    std::copy_n(node_force.begin() + 3 * m, 3, force.begin() + 3 * h_m2l(m));
  }
  model_deviation.store(model, force, output_virial());
}

namespace LAMMPS_NS {
template class PairDeepMDKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairDeepMDKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
