// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef LMP_KOKKOS
#include "pair_deepmd_kokkos.h"

#include <algorithm>
#include <array>
#include <cstring>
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
  this->packed_images = this->pair_stress = false;
#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
  images = {};
#endif
#ifdef DEEPMD_LMP_RESIDENT
  resident_enable(false);
#endif
  slabs.reset();
  // A same-size explicit graph can require a different edge precision.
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
#ifdef DEEPMD_CANONICAL_BINDING
  this->pair_stress = this->canonical_graph && !this->long_range &&
                      this->primary->supports_direct_graph();
#ifdef KOKKOS_ENABLE_CUDA
  this->packed_images = this->pair_stress && this->requirements.single_model &&
                        !this->requirements.source_csr &&
                        !this->compact_graph.nodes.has_null_types &&
                        !(this->multi_rank && this->requirements.reads_halo) &&
                        this->dist_unit_cvt_factor == 1.0;
  images.valid = false;
#endif
#endif
#ifdef DEEPMD_LMP_RESIDENT
  resident_enable(false);
  if (!d_resident_thermo.is_allocated()) {
    d_resident_thermo =
        decltype(d_resident_thermo)("deepmd/kk:resident_thermo");
  }
#endif
}

template <class DeviceType>
double PairDeepMDKokkos<DeviceType>::memory_usage() {
  double bytes = Base::memory_usage();
#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
  bytes += images.memory_usage();
#endif
#ifdef DEEPMD_LMP_RESIDENT
  bytes += compact_view_bytes(d_resident_thermo);
#endif
  return bytes;
}

#ifdef DEEPMD_LMP_RESIDENT
template <class DeviceType>
void* PairDeepMDKokkos<DeviceType>::extract(const char* name, int& dim) {
  if (!std::strcmp(name, "resident_thermo")) {
    dim = 1;
    return d_resident_thermo.data();
  }
  return Base::extract(name, dim);
}
#endif

template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::prepare_images(
    const NeighListKokkos<DeviceType>& list, ModelKokkosStep& frame) {
#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
  const auto x = this->atomKK->k_x.template view<DeviceType>();
  const auto f = this->atomKK->k_f.template view<DeviceType>();
  if constexpr (std::is_same_v<typename DeviceType::execution_space,
                               Kokkos::Cuda> &&
                std::is_same_v<typename decltype(x)::non_const_value_type,
                               double> &&
                std::is_same_v<typename decltype(f)::non_const_value_type,
                               double>) {
    const int n = this->atom->nlocal;
    const auto& neighbor = *this->neighbor;
    // Only a complete physical full list has a reverse local bond for each
    // local edge. Image owners never establish reciprocity on their own.
    if (!n || list.inum != n || this->atom->nghost > NEIGHMASK - n ||
        this->atom->molecular || neighbor.includegroup || neighbor.exclude ||
        f.stride(0) != 3 || f.stride(1) != 1 ||
        (this->multi_rank && this->force->newton)) {
      return;
    }
    this->atomKK->sync(this->execution_space, X_MASK | TYPE_MASK);
    frame.rows = images.prepare(
        this->compact_graph, list, neighbor, x,
        this->atomKK->k_type.template view<DeviceType>(),
        n + this->atom->nghost, this->cutoff, this->requirements.reads_halo);
    if (frame.rows) {
      frame.packed_owned = images.input.owned();
      frame.energy = true;
    }
  }
#endif
}

#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
template <class DeviceType>
void PairDeepMDKokkos<DeviceType>::evaluate_images(
    deepmd_compat::DeepPot& model, const ModelKokkosStep& frame) {
  auto& graph = this->compact_graph;
  const auto& in = images.input;
  const auto f = this->atomKK->k_f.template view<DeviceType>();
  deepmd::DirectWriteback sink;
  sink.force_only = frame.force_only;
  sink.buffers = {reinterpret_cast<double*>(f.data()),
                  this->d_atom_energy.data(),
                  this->d_graph_virial.data(),
                  in.nall,
                  &in.refresh->expired,
                  this->scale[1][1] * this->force_unit_cvt_factor,
                  in.bucket ? &in.refresh->list.nlocal : nullptr};
  if (in.source_capacity < std::size_t(graph.nodes.candidates.total)) {
    sink.buffers.overflow = &in.refresh->overflow;
  }
  sink.prepare = [](void* context, void* stream,
                    const deepmd::dpa4c::DirectWorkspace& work) {
    static_cast<PairDeepMDKokkos*>(context)->images.input.update_direct(stream,
                                                                        work);
  };
  deepmd::DirectEdges edges{in.source,
                            reinterpret_cast<const int*>(in.packed),
                            in.row_ptr,
                            std::int64_t(in.source_capacity),
                            static_cast<float>(1.0 / in.position_scale),
                            this->cutoff * this->cutoff,
                            true,
                            &sink};
#ifdef DEEPMD_LMP_RESIDENT
  // A borrowed graph cannot resize its list on the next displacement.
  if (borrow && edges.storage >= graph.nodes.candidates.total) {
    edges.graphs = &graphs;
    sink.buffers.thermo = d_resident_thermo.data();
    sink.buffers.energy_scale = this->scale[1][1] * this->ener_unit_cvt_factor;
#if defined(LMP_KOKKOS_NH_BOUNDARY) && LMP_KOKKOS_STEP_BATCH >= 2
    // The direct short-range writer still has one force per physical image.
    // The driver owns the entire force array and there are no extra terms.
    // Capture the complete tally first, including after changing integrators.
    if (had_full_graph && this->multi_rank && this->vflag_global &&
        !this->eflag_global && !this->eflag_atom && !frame.per_atom &&
        !frame.deviation && !frame.buffered() &&
        sink.buffers.energy_scale != 0.0) {
      sink.force_only = true;
    }
#endif
  }
#endif
  DP_CanonicalStep step{};
  graph.nodes.bind_types(step);
  step.context = this;
  step.bind_stream = [](void* context, void* stream) {
    static_cast<PairDeepMDKokkos*>(context)->compact_graph.bind_stream(stream);
  };
  do {
    edges.source = in.source;
    edges.storage = std::int64_t(in.source_capacity);
    const auto layout = static_cast<std::int64_t>(images.generation);
    step.layout = &layout;
    step.layout_size = 1;
    deepmd::DirectEdges::Binding binding(in.source, &edges);
    model.compute_canonical_graph_gpu(
        sink.buffers.energies, this->d_out_force.data(), sink.buffers.virial,
        nullptr, in.model_type, in.source, DP_CANONICAL_INDEX32, nullptr,
        in.row_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        frame.packed_owned, frame.rows, edges.storage, frame.stream, &step);
  } while (sink.buffers.overflow && images.retry());
#if defined(DEEPMD_LMP_RESIDENT) && defined(LMP_KOKKOS_NH_BOUNDARY) && \
    LMP_KOKKOS_STEP_BATCH >= 2
  if (sink.force_only && !frame.force_only) {
    auto x = this->atomKK->k_x.template view<DeviceType>();
    deepmd_resident::image_tensor(
        frame.stream, reinterpret_cast<const double*>(x.data()),
        reinterpret_cast<const double*>(f.data()),
        this->atom->nlocal + this->atom->nghost, this->d_graph_virial.data(),
        sink.buffers.energy_scale);
  }
#endif
}
#endif

template <class DeviceType>
int PairDeepMDKokkos<DeviceType>::build_edges_device() {
  auto& graph = this->compact_graph;
  graph.nodes.refresh(this->multi_rank &&
                      this->global_atoms.needs_membership());
  this->atomKK->sync(this->execution_space, X_MASK | TYPE_MASK);
  const auto* k_list = static_cast<NeighListKokkos<DeviceType>*>(this->list);
  const int inum = k_list->inum;
  const auto x = this->atomKK->k_x.template view<DeviceType>();
  const auto d_numneigh = k_list->d_numneigh;
  const auto d_neighbors = k_list->d_neighbors;
  const auto d_ilist = k_list->d_ilist;
  const auto loc2model = graph.nodes.d_loc2model;
  const auto candidate_to_model = graph.nodes.d_candidate_to_model;
  const double cutsq = this->cutoff * this->cutoff;
  compact_reserve(d_model_type, "deepmd/kk:model_type", graph.nodes.total,
                  this->atom->nlocal + this->atom->nghost);
  const auto nedge_total = graph.count_rows(*k_list, graph.nodes.owned, inum,
                                            nullptr, cutsq, d_model_type);
  const auto edge_offset = graph.d_destination_row_ptr;
  if (nedge_total > std::numeric_limits<int>::max()) {
    this->error->one(
        FLERR,
        "The DeePMD Kokkos edge count exceeds the int32 graph-index limit");
  }
  const int nedge = static_cast<int>(nedge_total);

  // Keep the edge buffers allocated (non-null) even with no physical edges, so
  // an isolated-atom step still runs the model for its per-atom energy bias.
  const std::size_t want = std::max(1, nedge);
  const auto capacity = std::min<std::size_t>(want + want / 8 + 64,
                                              std::numeric_limits<int>::max());
  compact_reserve(d_edge_index, "deepmd/kk:edge_index", 2 * want, 2 * capacity);
  if (edge_vec_fp32) {
    compact_reserve(d_edge_vec_float, "deepmd/kk:edge_vec_float", 3 * want,
                    3 * capacity);
  } else {
    compact_reserve(d_edge_vec, "deepmd/kk:edge_vec", 3 * want, 3 * capacity);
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
        auto e = edge_offset(mi);
        const auto emit = [&](int mj, double dx, double dy, double dz) {
          edge_index(e) = mj;
          edge_index(nedge_l + e) = mi;
          const double delta[] = {dx, dy, dz};
          for (int d = 0; d < 3; ++d) {
            const double value = delta[d] * inv_dist;
            if (write_fp32_edge) {
              edge_vec_float(3 * e + d) = static_cast<float>(value);
            } else {
              edge_vec(3 * e + d) = value;
            }
          }
          ++e;
        };
        CanonicalNeighborRow::visit<false>(i, d_numneigh(i), x, d_neighbors,
                                           cutsq, candidate_to_model.data(),
                                           emit);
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
  compact_reserve(d_coord_model, "deepmd/kk:coord_model", size);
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
#ifdef DEEPMD_LMP_RESIDENT
  // Every native evaluation ends the previous borrow, including stress steps.
  had_full_graph = graphs.full != nullptr;
  graphs = {};
  // A rebuild can skip image packing on a stress step or an empty rank.
  // The next packed evaluation must drop any speculative inner list.
  if (this->neighbor->ago == 0) {
    images.valid = false;
  }
#endif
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
#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
  if (frame.packed_owned) {
    evaluate_images(model, frame);
    return;
  }
  images.valid = false;
#endif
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
#ifdef DEEPMD_CANONICAL_BINDING
    deepmd::PairVirial pair{this->d_pair_virial.data()};
    std::optional<deepmd::PairVirial::Binding> binding;
    if (atomic_virial && this->vflag_atom) {
      binding.emplace(graph.d_edge_vec.data(), &pair);
    }
#endif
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
