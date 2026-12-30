// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "canonical_halo_kokkos.h"
#include "compact_canonical_graph_kokkos.h"
#include "kokkos_base.h"
#include "model_frame.h"
#include "neigh_request.h"

namespace LAMMPS_NS {

#if LAMMPS_VERSION_NUMBER < 20250910
using ModelKokkosCommBuffer = DAT::tdual_xfloat_1d;
#else
using ModelKokkosCommBuffer = DAT::tdual_double_1d;
#endif

// Accelerator stream of an execution space, which a device-resident model
// evaluation is enqueued on so that it is ordered after the graph build and
// before the force scatter without a host synchronization. Spaces without a
// stream of their own yield null, which asks the model to synchronize.
template <class ExecutionSpace>
void* compact_canonical_stream(const ExecutionSpace&) {
  return nullptr;
}
#if defined(KOKKOS_ENABLE_CUDA)
inline void* compact_canonical_stream(const Kokkos::Cuda& space) {
  return space.cuda_stream();
}
#endif

// One submission owns the graph, halo and tally decisions for a complete
// LAMMPS step. An ensemble reuses these inputs and consumes each result
// before the next model overwrites the output buffers.
struct ModelKokkosStep {
  void* stream;
  bool direct, source_csr, energy, global, per_atom;
  bool independent = false;
  bool partitioned = false;
  std::int64_t row_bound = 0;
  CanonicalDomain partition;
  int rows = 0;
  int edges = 0;
  bool deviation = false;
  bool retain = false;
  bool force_only = false;
  int packed_owned = 0;

  bool buffered() const {
    return retain || !direct || partitioned || partition.retry;
  }
};

// The host pair supplies the model and its physical units. On the device,
// ordinary and native-spin models share the owner mapping, fill schedule,
// capacity validation and reverse communication. A magnetic model adds a
// second vector field to every force operation.
template <class DeviceType, class HostPair, bool Magnetic>
class PairModelKokkos : public HostPair, public KokkosBase {
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;
  using Values = Kokkos::View<double*, DeviceType>;
  using Buffer = ModelKokkosCommBuffer;
  static constexpr int width = Magnetic ? 6 : 3;
  static constexpr auto force_mask = Magnetic ? F_MASK | FM_MASK : F_MASK;

 public:
  using device_type = DeviceType;

  explicit PairModelKokkos(LAMMPS* lmp) : HostPair(lmp), compact_graph(lmp) {
    this->respa_enable = 0;
    this->kokkosable = 1;
    this->atomKK = static_cast<AtomKokkos*>(this->atom);
    this->execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
    this->datamask_read = X_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
    if constexpr (Magnetic) {
      this->datamask_read |= SP_MASK;
    }
    this->datamask_modify = force_mask | ENERGY_MASK | VIRIAL_MASK;
    this->reverse_comm_device = 1;
  }

  // A vector can be returned either in the atom arrays or as a contiguous
  // field in physical atom order. The two destinations need not participate
  // in the same reverse exchange.
  struct VectorReturn {
    bool position = true;
    bool magnetic = Magnetic;
    double* field = nullptr;

    KOKKOS_INLINE_FUNCTION int size() const {
      return 3 * (int(position) + int(magnetic));
    }
  };

  // Non-brick communicators provide host buffers. Packing the same device
  // views for both paths leaves ownership of the atom arrays unchanged.
  int pack_reverse_comm(int n, int first, double* buf) override {
    if (ghost_fold.folds_rows()) {
      return ghost_fold.pack_rows(n, first, buf);
    }
    if (!n) {
      return 0;
    }
    Buffer packet("deepmd/kk:send", n * reverse.size());
    const int count = pack_reverse_comm_kokkos(n, first, packet);
    packet.template modify<DeviceType>();
    packet.sync_host();
    std::copy_n(packet.view_host().data(), count, buf);
    return count;
  }

  void unpack_reverse_comm(int n, int* list, double* buf) override {
    if (ghost_fold.folds_rows()) {
      ghost_fold.unpack_rows(n, list, buf);
      return;
    }
    if (!n) {
      return;
    }
    DAT::tdual_int_1d indices("deepmd/kk:indices", n);
    Buffer packet("deepmd/kk:receive", n * reverse.size());
    std::copy_n(list, n, indices.view_host().data());
    std::copy_n(buf, n * reverse.size(), packet.view_host().data());
    indices.modify_host();
    packet.modify_host();
    indices.template sync<DeviceType>();
    packet.template sync<DeviceType>();
    unpack_reverse_comm_kokkos(n, indices, packet);
  }

  int pack_reverse_comm_kokkos(int n, int first, Buffer& buf) override {
    if (ghost_fold.folds_rows()) {
      return ghost_fold.pack_rows(n, first, buf);
    }
    auto data = buf.template view<DeviceType>();
    auto f = this->atomKK->k_f.template view<DeviceType>();
    auto fm = this->atomKK->k_fm.template view<DeviceType>();
    const auto fields = reverse;
    Kokkos::parallel_for(
        "deepmd/kk:pack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          const int j = first + i;
          const int offset = fields.size() * i;
          for (int d = 0; d < 3; ++d) {
            if (fields.position) {
              data(offset + d) = f(j, d);
            }
            if (Magnetic && fields.magnetic) {
              data(offset + 3 * fields.position + d) =
                  fields.field ? fields.field[3 * j + d] : fm(j, d);
            }
          }
        });
    return n * fields.size();
  }

  void unpack_reverse_comm_kokkos(int n,
                                  DAT::tdual_int_1d list,
                                  Buffer& buf) override {
    if (ghost_fold.folds_rows()) {
      ghost_fold.unpack_rows(n, list, buf);
      return;
    }
    auto data = buf.template view<DeviceType>();
    auto indices = list.template view<DeviceType>();
    auto f = this->atomKK->k_f.template view<DeviceType>();
    auto fm = this->atomKK->k_fm.template view<DeviceType>();
    const auto fields = reverse;
    Kokkos::parallel_for(
        "deepmd/kk:unpack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          const int j = indices(i);
          const int offset = fields.size() * i;
          for (int d = 0; d < 3; ++d) {
            if (fields.position) {
              f(j, d) += data(offset + d);
            }
            if (Magnetic && fields.magnetic) {
              const auto value = data(offset + 3 * fields.position + d);
              if (fields.field) {
                fields.field[3 * j + d] += value;
              } else {
                fm(j, d) += value;
              }
            }
          }
        });
  }

  double memory_usage() override {
    return HostPair::memory_usage() + compact_graph.memory_usage() +
           ghost_fold.memory_usage() + halo_exchange.memory_usage() +
           compact_view_bytes(d_atom_energy) + compact_view_bytes(d_out_force) +
           compact_view_bytes(d_out_force_mag) +
           compact_view_bytes(d_atom_virial) +
           compact_view_bytes(d_pair_virial) +
           compact_view_bytes(d_graph_virial) +
           compact_view_bytes(d_local_energy) + compact_view_bytes(d_target) +
           compact_view_bytes(d_magnetic_target) +
           step_layout.capacity() * sizeof(std::int64_t);
  }

  // LAMMPS can replace its force view when its ghost capacity changes.
  // Captured kernels read the current destination through a stable device
  // record. Updates precede the scatter on the same stream.
  using ForceView = std::decay_t<
      decltype(std::declval<AtomKokkos&>().k_f.template view<DeviceType>())>;

  struct ForceTarget {
    typename ForceView::value_type* data;
    std::size_t row_stride, column_stride;
    int nodes;

    bool operator==(const ForceTarget& other) const {
      return data == other.data && nodes == other.nodes &&
             row_stride == other.row_stride &&
             column_stride == other.column_stride;
    }

    KOKKOS_INLINE_FUNCTION
    auto& operator()(int i, int d) const {
      return data[i * row_stride + d * column_stride];
    }
  };

  struct MagneticTarget {
    ForceTarget fm;
    const KK_FLOAT* spin;
    std::size_t row_stride, column_stride;

    bool operator==(const MagneticTarget& other) const {
      return fm == other.fm && spin == other.spin &&
             row_stride == other.row_stride &&
             column_stride == other.column_stride;
    }
  };

  // CUDA extended lambdas require public enclosing functions.
  template <class Target>
  void bind_target(Kokkos::View<Target, DeviceType>& record,
                   Target& current,
                   const Target& next) {
    if (record.is_allocated() && current == next) {
      return;
    }
    if (!record.is_allocated()) {
      record = Kokkos::View<Target, DeviceType>("deepmd/kk:force_target");
    }
    const auto destination = record;
    Kokkos::parallel_for(
        "deepmd/kk:bind_force", Kokkos::RangePolicy<DeviceType>(0, 1),
        KOKKOS_LAMBDA(const int) { destination() = next; });
    current = next;
  }

  void bind_forces(bool reverse, bool writeback) {
    this->atomKK->sync(this->execution_space, force_mask);
    // Packed writeback adds to owners and overwrites every ghost directly.
    if (writeback) {
      return;
    }
    const auto f = this->atomKK->k_f.template view<DeviceType>();
    const int rows = compact_graph.nodes.total;
    bind_target(d_target, force_target,
                ForceTarget{f.data(), f.stride(0), f.stride(1), rows});
    if constexpr (Magnetic) {
      const auto fm = this->atomKK->k_fm.template view<DeviceType>();
      const auto sp = this->atomKK->k_sp.template view<DeviceType>();
      bind_target(d_magnetic_target, magnetic_target,
                  MagneticTarget{{fm.data(), fm.stride(0), fm.stride(1), rows},
                                 sp.data(),
                                 sp.stride(0),
                                 sp.stride(1)});
    }
    if (reverse) {
      // Newton off leaves the ghost slots uncleared between steps.
      const int local = this->atom->nlocal;
      const auto fm = this->atomKK->k_fm.template view<DeviceType>();
      Kokkos::parallel_for(
          "deepmd/kk:clear_ghost_f",
          Kokkos::RangePolicy<DeviceType>(local, local + this->atom->nghost),
          KOKKOS_LAMBDA(const int i) {
            for (int d = 0; d < 3; ++d) {
              f(i, d) = 0.;
              if (Magnetic) {
                fm(i, d) = 0.;
              }
            }
          });
    }
  }

  template <class Force, class MagneticForce>
  void scatter_force(const Force* force, const MagneticForce* force_mag) {
    const auto& nodes = compact_graph.nodes;
    const auto* model2loc =
        nodes.halo_mapping() ? nodes.d_model2loc.data() : nullptr;
    const double scale = this->scale[1][1] * this->force_unit_cvt_factor;
    const auto destination = d_target;
    const auto magnetic = d_magnetic_target;
    const auto* count = compact_graph.guarded_count();
    const auto capacity = compact_graph.storage_count;
    Kokkos::parallel_for(
        "deepmd/kk:scatter_f",
        Kokkos::RangePolicy<DeviceType>(compact_graph.step_space(), 0,
                                        scatter_rows),
        KOKKOS_LAMBDA(const int m) {
          const auto f = destination();
          if (m >= f.nodes || (count && *count > capacity)) {
            return;
          }
          const int i = model2loc ? model2loc[m] : m;
          const auto offset = 3 * static_cast<std::size_t>(m);
          for (int d = 0; d < 3; ++d) {
            f(i, d) += scale * force[offset + d];
          }
          if (Magnetic && force_mag) {
            const auto target = magnetic();
            const double magnitude =
                target.spin[i * target.row_stride + 3 * target.column_stride];
            const double factor = (scale / kSpinHBar) * magnitude;
            for (int d = 0; d < 3; ++d) {
              target.fm(i, d) += factor * force_mag[offset + d];
            }
          }
        });
  }

  double sum_energy() const {
    auto values = d_atom_energy;
    double result = 0.;
    Kokkos::parallel_reduce(
        "deepmd/kk:esum",
        Kokkos::RangePolicy<DeviceType>(compact_graph.step_space(), 0,
                                        compact_graph.nodes.owned),
        KOKKOS_LAMBDA(const int m, double& sum) { sum += values(m); }, result);
    return result;
  }

  // Pair owns the host tally and may reallocate it when atom capacity grows.
  // Model energies follow the owned-atom order with NULL types omitted.
  void copy_local_energies(double scale) {
    const int nlocal = this->atom->nlocal;
    const auto energy = d_atom_energy;
    if (nlocal == 0) {
      return;
    }
    auto values = energy;
    if (compact_graph.nodes.owned != nlocal || scale != 1.0) {
      compact_reserve(d_local_energy, "compact_canonical:eatom", nlocal);
      auto mapped = d_local_energy;
      auto loc2model = compact_graph.nodes.d_loc2model;
      Kokkos::parallel_for(
          "compact_canonical:map_local_energies",
          Kokkos::RangePolicy<DeviceType>(0, nlocal),
          KOKKOS_LAMBDA(const int i) {
            const int m = loc2model(i);
            mapped(i) = m < 0 ? 0.0 : scale * energy(m);
          });
      values = mapped;
    }
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
        this->eatom, nlocal);
    Kokkos::deep_copy(host,
                      Kokkos::subview(values, Kokkos::make_pair(0, nlocal)));
  }

 protected:
  void retire_models() override {
    compact_graph.step_space().fence("deepmd/kk:reload");
    HostPair::retire_models();
    halo_exchange.invalidate();
    compact_graph.release_edges();
  }

  int model_device() override {
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same_v<DeviceType, LMPDeviceType>) {
      return Kokkos::Cuda().cuda_device();
    }
#endif
    this->error->all(
        FLERR, "DeePMD Kokkos pair styles require a CUDA execution space");
  }

  void init_graph() {
    multi_rank = this->comm->nprocs > 1;
    auto request = this->neighbor->find_request(this);
    request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
    request->set_kokkos_host(false);
    request->enable_full();
    this->comm_reverse = width;
    this->comm_reverse_off = std::max(9, this->model_deviation.width());
    // Allocation follows Kokkos initialization. The address persists over
    // run boundaries so a frame tally can replay the same graph.
    if (!d_graph_virial.is_allocated()) {
      d_graph_virial =
          Kokkos::View<double[9], DeviceType>("deepmd/kk:graph_virial");
    }
    const bool fold_images = requirements.reads_halo &&
                             requirements.single_short_range() &&
                             this->atom->map_style != Atom::MAP_NONE;
    compact_graph.setup(this->type_idx_map, multi_rank, fold_images);
  }

  template <class Style, class Model>
  void compute_device(Style& style, Model& model, int eflag, int vflag) {
    auto frame = request_step(eflag, vflag);
    prepare_graph(style, model, frame);
    compute_frame(style, model, frame);
  }

  ModelKokkosStep request_step(int eflag, int vflag, bool retain = false) {
    this->ev_init(eflag, vflag);
    const bool atom_tally = this->cvflag_atom || this->vflag_atom;
    if (this->vflag_atom && !pair_stress) {
      this->error->all(
          FLERR,
          "Pair stress requires a compressed short-range DPA4C model. Use "
          "centroid/stress/atom command for 9-element atomic virial.");
    }
    void* const stream =
        compact_canonical_stream(typename DeviceType::execution_space());
    const bool deviation = this->model_deviation.due();
    // Retained submissions already stage both fields. A deviation sample
    // can read them without changing the collective replay's callback.
    const bool direct = canonical_graph && stream && (retain || !deviation);
    // Intermittent frame tallies must not change the addresses in a
    // collective replay or in a graph with a recorded source transpose.
    const bool fixed =
        requirements.source_csr ||
        (multi_rank && canonical_graph && (direct || !requirements.reads_halo));
    const bool global = this->vflag_global || deviation || fixed;
    const bool energy_requested =
        !direct || retain || fixed || this->eflag_global || this->eflag_atom;
    ModelKokkosStep frame{
        stream,           direct, requirements.source_csr || atom_tally,
        energy_requested, global, atom_tally || (!canonical_graph && global)};
    frame.deviation = deviation;
    frame.retain = retain;
    frame.force_only = !eflag && !vflag;
    return frame;
  }

  void fold_vectors(VectorReturn fields) {
    reverse = fields;
    ghost_fold.fold(this->comm, this->world, this, fields.size());
    reverse = {};
  }

  void apply_forces(const ModelKokkosStep& frame, bool reverse_forces) {
    if (frame.buffered()) {
      scatter_force(d_out_force.data(), d_out_force_mag.data());
    }
    if (reverse_forces) {
      fold_vectors({});
    }
  }

  // All consumers of a graph share the same submission and capacity checks.
  // A host tally can complete the outstanding device validation.
  template <class Style, class Model, class Input, class Tally>
  void evaluate_device(Style& style,
                       Model& model,
                       const ModelKokkosStep& frame,
                       const Input& input,
                       bool atomic,
                       Tally tally) {
    CanonicalHaloBindings<DeviceType> bindings(
        compact_graph, frame.partition, this->world, frame.row_bound,
        !atomic && !this->domain->box_change && this->scale[1][1] == 1.);

    DP_CanonicalStep step{};
    const auto evaluate = [&] {
      if (!canonical_graph) {
        Kokkos::deep_copy(d_out_force, 0.);
        Kokkos::deep_copy(d_atom_energy, 0.);
        if (frame.per_atom) {
          Kokkos::deep_copy(d_atom_virial, 0.);
        }
      } else if (!frame.rows) {
        // No per-node output is read on this rank. A long-range solver
        // still participates in its partition-wide evaluation.
        if (frame.global) {
          Kokkos::deep_copy(d_graph_virial, 0.);
        }
        if (!multi_rank || !requirements.long_range) {
          return;
        }
      }
      if (!canonical_graph || !frame.stream) {
        Kokkos::fence();
      }
      try {
        style.evaluate_model(
            model, frame, input, atomic ? d_atom_virial.data() : nullptr,
            frame.direct && !frame.partitioned ? &step : nullptr);
      } catch (deepmd_compat::deepmd_exception& e) {
        this->error->one(FLERR, e.what());
      }
    };

    for (;;) {
      if (frame.direct && !frame.partitioned && !frame.packed_owned) {
        prepare_step(step, frame.buffered());
      }
      evaluate();
      if (bindings.repeat()) {
#ifdef DEEPMD_CANONICAL_BINDING
        if (deepmd::canonical_profiling()) {
          deepmd::canonical_profile(model_device())
              << "event=retry rank=" << this->comm->me
              << " storage=" << compact_graph.storage_count << '\n';
        }
#endif
        continue;
      }
      const bool complete = tally();
      if (!frame.independent || frame.partitioned ||
          !compact_graph.overflow(complete)) {
        break;
      }
      compact_graph.retry(false);
    }
  }

  // Retained outputs can satisfy a later request with the same inputs.
  // Only the official evaluation updates the atom arrays and pair tallies.
  template <class Style, class Model>
  void compute_frame(Style& style,
                     Model& model,
                     const ModelKokkosStep& frame,
                     bool reuse = false) {
    using Input = decltype(style.prepare_inputs(frame));
    const auto input = reuse ? Input{} : style.prepare_inputs(frame);
    reserve_outputs(frame);
    // With either Newton flag set, LAMMPS clears and returns the shared
    // ghost forces once for all substyles, even for a full neighbor list.
    const bool reverse_forces =
        multi_rank && !frame.partition.fold && !this->force->newton;
    bind_forces(reverse_forces, frame.packed_owned != 0);

    double energy = 0.;
    std::vector<double> virial;
    const auto tally = [&] {
      if (this->eflag_global) {
        energy = sum_energy();
      }
      if (this->vflag_global || frame.deviation) {
        virial = output_virial(style);
      }
      return this->vflag_global ||
             (this->eflag_global && compact_graph.nodes.owned);
    };
    if (reuse) {
      tally();
    } else {
      evaluate_device(style, model, frame, input,
                      this->cvflag_atom || this->vflag_atom, tally);
    }
    style.apply_forces(frame, reverse_forces);
    this->atomKK->modified(this->execution_space, force_mask);

    const double scale = this->scale[1][1];
    const double unit = this->ener_unit_cvt_factor;
    if (this->eflag_global) {
      this->eng_vdwl += scale * energy * unit;
    }
    if (this->vflag_global) {
      add_model_virial(this->virial, virial.data(), scale, unit, 6);
    }
    if (this->eflag_atom) {
      copy_local_energies(scale * unit);
    }
    if (this->vflag_atom) {
      // Split each directed contribution equally between its two endpoints.
      ghost_fold.tally_virial(this->lmp, this, compact_graph.nodes,
                              d_pair_virial, 0.5 * scale * unit, this->vatom,
                              6);
    }
    if (this->cvflag_atom) {
      ghost_fold.tally_virial(this->lmp, this, compact_graph.nodes,
                              d_atom_virial, scale * unit, this->cvatom, 9);
    }
    if (frame.deviation) {
      auto& outputs = this->model_deviation;
      store_outputs(0, virial);
      for (std::size_t i = 0; i < this->ensemble.size(); ++i) {
        evaluate_device(style, this->ensemble[i], frame, input, false,
                        [] { return false; });
        store_outputs(i + 1, output_virial(style));
      }
      if (multi_rank) {
        ghost_fold.fold(this->comm, this->world, this, outputs.rows(),
                        outputs.width());
      }
      outputs.write();
    }
  }

  Graph compact_graph;
  CompactCanonicalHalo<DeviceType> halo_exchange;
  CanonicalRequirements requirements;
  bool canonical_graph = true;
  bool multi_rank = false;
  bool pair_stress = false;
  bool packed_images = false;

  Values d_atom_energy, d_out_force, d_out_force_mag, d_atom_virial,
      d_pair_virial;
  Kokkos::View<double[9], DeviceType> d_graph_virial;

  template <class Style, class Model>
  void prepare_graph(Style& style,
                     Model& model,
                     ModelKokkosStep& frame,
                     bool defer = true) {
    auto* list = static_cast<NeighListKokkos<DeviceType>*>(this->list);
    const bool short_range = frame.direct && !requirements.long_range;
    frame.independent = short_range && !multi_rank && requirements.source_csr;
    if (canonical_graph) {
      compact_graph.nodes.refresh(multi_rank);
      if constexpr (!Magnetic) {
        if (packed_images && frame.direct && !frame.source_csr) {
          style.prepare_images(*list, frame);
        }
      }
      if (!frame.packed_owned) {
        compact_graph.nodes.count_candidates(*list);
      }
      // Every independent domain returns its physical ghost forces through
      // LAMMPS, even if a rank with no centers cannot pack this step.
      if (!packed_images) {
        frame.partition =
            halo_exchange.partition(this->lmp, compact_graph, *list,
                                    requirements, frame.direct, frame.per_atom);
      }
      if constexpr (!Magnetic) {
        frame.partitioned =
            frame.independent && requirements.single_model && style.slabs &&
            style.slabs->needed(compact_graph, *list, this->type_idx_map);
      }
      if (frame.partitioned) {
        this->global_atoms.require();
        frame.rows = compact_graph.nodes.total;
      } else if (!frame.packed_owned) {
        frame.rows = compact_graph.materialize(
            list, this->cutoff, this->dist_unit_cvt_factor, frame.source_csr,
            multi_rank && !frame.partition.halo && !requirements.long_range,
            defer && short_range && !frame.partition.collective &&
                !this->domain->box_change,
            frame.partition.edge_storage(frame.independent));
        if (short_range && requirements.source_csr) {
          frame.row_bound = list->d_neighbors.extent(1);
        }
      }
#ifdef DEEPMD_CANONICAL_BINDING
      if (compact_graph.nodes.refreshed && deepmd::canonical_profiling()) {
        std::size_t replicas = 0;
        if constexpr (!Magnetic) {
          replicas = frame.partitioned ? style.slabs->replicas() : 0;
        }
        deepmd::canonical_profile(model_device())
            << "event=geometry rank=" << this->comm->me
            << " owned=" << compact_graph.nodes.owned << " nodes=" << frame.rows
            << " images=" << this->atom->nghost
            << " candidates=" << compact_graph.nodes.candidates.total
            << " storage=" << compact_graph.storage_count
            << " fixed=" << compact_graph.fixed_extent
            << " replicas=" << replicas << '\n';
      }
#endif
    } else if constexpr (!Magnetic) {
      frame.edges = style.build_edges_device();
      frame.rows = compact_graph.nodes.total;
    }
    // Every rank joins the membership vote and denominator update, including
    // ranks with no owned atoms and ranks that skip local inference.
    this->global_atoms.update(model, this->ensemble, this->atom->natoms,
                              compact_graph.nodes.owned, this->world,
                              multi_rank, compact_graph.nodes.refreshed);
  }

  void reserve_outputs(const ModelKokkosStep& frame) {
    scatter_rows =
        frame.partition.fold ? compact_graph.nodes.owned : frame.rows;
    // Ownership and total node count can grow independently. Folded force
    // buffers cover only owners, even when a model reads halo features.
    const auto local = static_cast<std::size_t>(
        std::max(this->atom->nlocal, frame.packed_owned));
    // Packed evaluations write XYZ directly to the atom view. Their
    // staging pointer holds just the scalar ownership seed.
    const auto force_size =
        (frame.packed_owned ? 1 : 3) * static_cast<std::size_t>(scatter_rows);
    const auto virial_size = 9 * static_cast<std::size_t>(frame.rows);
    if (frame.energy) {
      compact_reserve(d_atom_energy, "deepmd/kk:atom_energy", local);
    }
    if (frame.buffered() || frame.packed_owned) {
      compact_reserve(d_out_force, "deepmd/kk:out_force", force_size);
      if constexpr (Magnetic) {
        compact_reserve(d_out_force_mag, "dpa4spin/kk:out_force_mag",
                        force_size);
      }
    }
    if (frame.per_atom) {
      compact_reserve(d_atom_virial, "deepmd/kk:atom_virial", virial_size);
    }
    if (this->vflag_atom) {
      compact_reserve(d_pair_virial, "deepmd/kk:pair_virial", virial_size);
    }
  }

 private:
  // A buffered consumer isolates speculative results from the integrator.
  // Both force fields are contiguous triples in model-node order.
  void stage_vector(const DP_DeviceField& field, Values output) const {
    const int rows = scatter_rows;
    if (!rows) {
      return;
    }
    const auto size = 3 * static_cast<std::size_t>(rows);
    const auto target =
        Kokkos::subview(output, Kokkos::make_pair(std::size_t{0}, size));
    const auto copy = [&](const auto* data) {
      using Source =
          Kokkos::View<decltype(data), DeviceType, Kokkos::MemoryUnmanaged>;
      Kokkos::deep_copy(compact_graph.step_space(), target, Source(data, size));
    };
    if (field.item_size == sizeof(float)) {
      copy(static_cast<const float*>(field.data));
    } else {
      copy(static_cast<const double*>(field.data));
    }
  }

  void prepare_step(DP_CanonicalStep& step, bool buffered) {
    step.context = this;
    step.bind_stream = [](void* context, void* stream) {
      static_cast<PairModelKokkos*>(context)->compact_graph.bind_stream(stream);
    };
    // A staged consumer captures the output addresses and row extent.
    // A direct consumer captures the current atom mapping and target records.
    const auto& nodes = compact_graph.nodes;
    step_layout.clear();
    Graph::append(step_layout, buffered);
    if (buffered) {
      Graph::append(step_layout, scatter_rows);
      Graph::append(step_layout, d_out_force.data());
      if constexpr (Magnetic) {
        Graph::append(step_layout, d_out_force_mag.data());
      }
    } else {
      Graph::append(step_layout,
                    this->scale[1][1] * this->force_unit_cvt_factor);
      Graph::append(step_layout,
                    nodes.halo_mapping() ? nodes.d_model2loc.data() : nullptr);
      Graph::append(step_layout, d_target.data());
      Graph::append(step_layout, compact_graph.guarded_count());
      if constexpr (Magnetic) {
        Graph::append(step_layout, d_magnetic_target.data());
      }
    }
    compact_graph.prepare_step(step, step_layout);
    if (compact_graph.deferred) {
      step.fill = [](void* context) {
        static_cast<PairModelKokkos*>(context)->compact_graph.launch_fill();
      };
    }
    if (buffered) {
      step.consume = [](void* context, const DP_DeviceField* fields,
                        int count) {
        auto* pair = static_cast<PairModelKokkos*>(context);
        pair->check_fields(count);
        pair->stage_vector(fields[0], pair->d_out_force);
        if constexpr (Magnetic) {
          pair->stage_vector(fields[1], pair->d_out_force_mag);
        }
      };
    } else {
      step.consume = [](void* context, const DP_DeviceField* fields,
                        int count) {
        auto* pair = static_cast<PairModelKokkos*>(context);
        pair->check_fields(count);
        const auto scatter = [&](const auto* force) {
          if constexpr (Magnetic) {
            if (fields[1].item_size == sizeof(float)) {
              pair->scatter_force(force,
                                  static_cast<const float*>(fields[1].data));
            } else {
              pair->scatter_force(force,
                                  static_cast<const double*>(fields[1].data));
            }
          } else {
            pair->scatter_force(force, static_cast<const double*>(nullptr));
          }
        };
        if (fields[0].item_size == sizeof(float)) {
          scatter(static_cast<const float*>(fields[0].data));
        } else {
          scatter(static_cast<const double*>(fields[0].data));
        }
      };
    }
  }

  void check_fields(int count) {
    if (count != (Magnetic ? 2 : 1)) {
      this->error->one(FLERR, "Unexpected number of canonical force fields");
    }
  }

  template <class Style>
  std::vector<double> output_virial(Style& style) {
    if constexpr (!Magnetic) {
      if (!canonical_graph) {
        style.reduce_node_virial();
      }
    }
    std::vector<double> result(9);
    Kokkos::View<double[9], Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
        result.data());
    const auto space = compact_graph.step_space();
    Kokkos::deep_copy(space, host, d_graph_virial);
    space.fence("deepmd/kk:graph_virial");
    return result;
  }

  std::vector<double> output_rows(const Values& values) const {
    const auto count = 3 * static_cast<std::size_t>(compact_graph.nodes.total);
    const auto nall = this->atom->nlocal + this->atom->nghost;
    std::vector<double> result(3 * static_cast<std::size_t>(nall), 0.);
    if (!count) {
      return result;
    }
    std::vector<double> packed;
    if (compact_graph.nodes.halo_mapping()) {
      packed.resize(count);
    }
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
        packed.empty() ? result.data() : packed.data(), count);
    const auto rows = Kokkos::make_pair(std::size_t{0}, count);
    Kokkos::deep_copy(host, Kokkos::subview(values, rows));
    if (!packed.empty()) {
      const auto atoms = compact_graph.nodes.k_model2loc.view_host();
      for (int m = 0; m < compact_graph.nodes.total; ++m) {
        std::copy_n(packed.data() + 3 * std::size_t(m), 3,
                    result.data() + 3 * std::size_t(atoms(m)));
      }
    }
    return result;
  }

  void store_outputs(int model, const std::vector<double>& virial) {
    const auto force = output_rows(d_out_force);
    if constexpr (Magnetic) {
      this->model_deviation.store(model, force, virial,
                                  output_rows(d_out_force_mag));
    } else {
      this->model_deviation.store(model, force, virial);
    }
  }

  int scatter_rows = 0;
  VectorReturn reverse;
  Values d_local_energy;
  ForceTarget force_target{};
  Kokkos::View<ForceTarget, DeviceType> d_target;
  MagneticTarget magnetic_target{};
  Kokkos::View<MagneticTarget, DeviceType> d_magnetic_target;
  std::vector<std::int64_t> step_layout;
  CompactCanonicalGhostFold<DeviceType, Buffer> ghost_fold;
};

}  // namespace LAMMPS_NS
