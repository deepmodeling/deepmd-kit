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
#ifdef DEEPMD_CANONICAL_BINDING
#include "deepmd/canonical_profile.h"
#endif
#include "error.h"
#include "force_fields_kokkos.h"
#include "kokkos_base.h"
#include "model_common.h"
#include "neigh_request.h"
#include "reverse_comm_kokkos.h"

namespace LAMMPS_NS {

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

// One submission owns the graph, halo and output plan for a complete LAMMPS
// step. Host requests resolve once into per-member device outputs; an ensemble
// reuses the shared geometry and consumes each member before the next
// overwrites the output buffers.
struct ModelKokkosStep {
  // Device output buffers written by a single model evaluation.
  struct Outputs {
    bool energy = false;
    bool global_virial = false;
    bool atomic_virial = false;

    Outputs operator|(const Outputs& other) const {
      return {energy || other.energy, global_virial || other.global_virial,
              atomic_virial || other.atomic_virial};
    }
  };

  void* stream = nullptr;
  bool stream_submission = false;
  bool deviation = false;
  bool driving = true;
  bool independent_retry = false;
  bool partitioned = false;
  std::size_t replicas = 0;
  std::int64_t row_bound = 0;
  CanonicalDomain partition;
  int rows = 0;
  int edge_count = 0;
  Outputs outputs;
  Outputs ensemble;

  // Slabs supply their own callbacks and accumulate forces across replicas.
  // Secondary ensemble members use direct output buffers so they never scatter
  // into LAMMPS force arrays or allocate private capture pools while idle.
  bool use_callbacks() const {
    return stream_submission && !partitioned && driving;
  }
  bool stage_forces() const { return !use_callbacks() || partition.retry; }
  Outputs all_outputs() const { return outputs | ensemble; }

  ModelKokkosStep ensemble_step() const {
    ModelKokkosStep member = *this;
    member.driving = false;
    member.independent_retry = false;
    member.partition.retry = false;
    member.outputs = ensemble;
    return member;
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
  using Buffer = typename ModelGhostFold<DeviceType>::Buffer;
  static constexpr int width = Magnetic ? 6 : 3;
  static constexpr auto force_mask = Magnetic ? F_MASK | FM_MASK : F_MASK;

 public:
  using device_type = DeviceType;

  explicit PairModelKokkos(LAMMPS* lmp)
      : HostPair(lmp), compact_graph(lmp), ghost_fold(lmp->error) {
    this->respa_enable = 0;
    this->kokkosable = 1;
    this->atomKK = dynamic_cast<AtomKokkos*>(this->atom);
    this->execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
    this->datamask_read = X_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
    if constexpr (Magnetic) {
      this->datamask_read |= SP_MASK;
    }
    this->datamask_modify = force_mask | ENERGY_MASK | VIRIAL_MASK;
    this->reverse_comm_device = 1;
  }

  // Non-brick communicators provide host buffers. Packing the same device
  // views for both paths leaves ownership of the atom arrays unchanged.
  int pack_reverse_comm(int n, int first, double* buf) override {
    if (ghost_fold.folds_rows()) {
      return ghost_fold.pack_rows(n, first, buf);
    }
    if (!n) {
      return 0;
    }
    Buffer packet("deepmd/kk:send",
                  reverse_message_size(this->error, n, width));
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
    const int count = reverse_message_size(this->error, n, width);
    Buffer packet("deepmd/kk:receive", count);
    std::copy_n(list, n, indices.view_host().data());
    std::copy_n(buf, count, packet.view_host().data());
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
    const int count = reverse_message_size(this->error, n, width);
    auto data = buf.template view<DeviceType>();
    auto f = this->atomKK->k_f.template view<DeviceType>();
    auto fm = this->atomKK->k_fm.template view<DeviceType>();
    Kokkos::parallel_for(
        "deepmd/kk:pack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          const int j = first + i;
          const auto offset = static_cast<std::size_t>(i) * width;
          for (int d = 0; d < 3; ++d) {
            data(offset + d) = f(j, d);
            if (Magnetic) {
              data(offset + 3 + d) = fm(j, d);
            }
          }
        });
    return count;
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
    Kokkos::parallel_for(
        "deepmd/kk:unpack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          const int j = indices(i);
          const auto offset = static_cast<std::size_t>(i) * width;
          for (int d = 0; d < 3; ++d) {
            f(j, d) += data(offset + d);
            if (Magnetic) {
              fm(j, d) += data(offset + 3 + d);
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
    double* capture;

    bool operator==(const ForceTarget& other) const {
      return data == other.data && nodes == other.nodes &&
             row_stride == other.row_stride &&
             column_stride == other.column_stride && capture == other.capture;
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

  void bind_forces(bool reverse, bool capture) {
    this->atomKK->sync(this->execution_space, force_mask);
    const auto f = this->atomKK->k_f.template view<DeviceType>();
    const int rows = compact_graph.nodes.total;
    double* const capture_force = capture ? d_out_force.data() : nullptr;
    bind_target(
        d_target, force_target,
        ForceTarget{f.data(), f.stride(0), f.stride(1), rows, capture_force});
    if constexpr (Magnetic) {
      const auto fm = this->atomKK->k_fm.template view<DeviceType>();
      const auto sp = this->atomKK->k_sp.template view<DeviceType>();
      double* const capture_mag = capture ? d_out_force_mag.data() : nullptr;
      bind_target(d_magnetic_target, magnetic_target,
                  MagneticTarget{{fm.data(), fm.stride(0), fm.stride(1), rows,
                                  capture_mag},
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

  // The stable target records carry the physical force and spin addresses,
  // strides and active node count. Replay captures the records' addresses,
  // model row extent, unit conversions and capacity guard by value.
  struct ForceScatter {
    const ForceTarget* destination;
    const MagneticTarget* magnetic;
    const int* model2loc;
    const std::int64_t* count;
    std::int64_t capacity;
    int rows;
    double scale, precession;

    void append_layout(std::vector<std::int64_t>& layout) const {
      Graph::append(layout, destination);
      Graph::append(layout, model2loc);
      Graph::append(layout, count);
      Graph::append(layout, capacity);
      Graph::append(layout, rows);
      Graph::append(layout, scale);
      if constexpr (Magnetic) {
        Graph::append(layout, magnetic);
        Graph::append(layout, precession);
      }
    }
  };

  template <class Force, class MagneticForce>
  void scatter_force(ForceScatter scatter,
                     const Force* force,
                     const MagneticForce* force_mag) {
    Kokkos::parallel_for(
        "deepmd/kk:scatter_f",
        Kokkos::RangePolicy<DeviceType>(compact_graph.step_space(), 0,
                                        scatter.rows),
        KOKKOS_LAMBDA(const int m) {
          const auto f = *scatter.destination;
          if (m >= f.nodes ||
              (scatter.count && *scatter.count > scatter.capacity)) {
            return;
          }
          const int i = scatter.model2loc ? scatter.model2loc[m] : m;
          const auto offset = 3 * static_cast<std::size_t>(m);
          for (int d = 0; d < 3; ++d) {
            const double value = force[offset + d];
            f(i, d) += scatter.scale * value;
            if (f.capture) {
              f.capture[offset + d] = value;
            }
          }
          if (Magnetic && force_mag) {
            const auto target = *scatter.magnetic;
            const double magnitude =
                target.spin[i * target.row_stride + 3 * target.column_stride];
            const double factor = scatter.precession * magnitude;
            for (int d = 0; d < 3; ++d) {
              const double value = force_mag[offset + d];
              target.fm(i, d) += factor * value;
              if (target.fm.capture) {
                target.fm.capture[offset + d] = value;
              }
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
      if (d_local_energy.extent(0) < static_cast<std::size_t>(nlocal)) {
        d_local_energy = Kokkos::View<double*, DeviceType>(
            "compact_canonical:eatom", nlocal);
      }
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
    Error& errors = *this->error;
#ifdef KOKKOS_ENABLE_CUDA
    using Space = typename DeviceType::execution_space;
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (!this->atomKK) {
        errors.all(FLERR, "DeePMD Kokkos pair styles require -k on");
      }
      return Space().cuda_device();
    }
#endif
    errors.all(FLERR,
               "DeePMD Kokkos pair styles require a CUDA execution space. "
               "Use the unsuffixed pair style for host evaluation.");
  }

  // Validate the full ensemble. Reserve halo and transpose storage for
  // every model that can run, even on steps without a report.
  template <class Check>
  void init_graph(const Check& check) {
    requirements = {};
    requirements.single_model = !this->model_deviation.enabled();
    requirements.long_range = this->long_range;
    const auto& primary = *this->primary;
    const auto include = [&](const auto& model, std::size_t index) {
      if (index > 1 && model.cutoff() != primary.cutoff()) {
        this->error->all(FLERR, "Model {} has a different cutoff from model 1.",
                         index);
      }
      check(model, index);
      if (canonical_graph && (index == 1 || !requirements.single_model)) {
        requirements.include(model);
      }
    };
    include(primary, 1);
    for (std::size_t i = 0; i < this->ensemble.size(); ++i) {
      include(this->ensemble[i], i + 2);
    }

    multi_rank = this->comm->nprocs > 1;
    auto request = this->neighbor->find_request(this);
    request->set_kokkos_device(true);
    request->set_kokkos_host(false);
    request->enable_full();
    const int reverse_width = std::max(9, this->model_deviation.width());
    this->comm_reverse = reverse_width;
    this->comm_reverse_off = reverse_width;
    // Allocation follows Kokkos initialization. The address persists over
    // run boundaries so a frame tally can replay the same graph.
    if (!d_graph_virial.is_allocated()) {
      d_graph_virial =
          Kokkos::View<double[9], DeviceType>("deepmd/kk:graph_virial");
    }
    const bool fold_images =
        requirements.reads_halo && requirements.single_short_range();
    compact_graph.setup(this->type_idx_map, multi_rank, fold_images);
  }

  template <class Style>
  void compute_device(Style& style, int eflag, int vflag) {
    auto frame = request_step(eflag, vflag);
    prepare_graph(style, frame);
    compute_frame(style, frame);
  }

  ModelKokkosStep request_step(int eflag, int vflag) {
    this->prepare_tallies(eflag, vflag);
    ModelKokkosStep frame;
    frame.stream =
        compact_canonical_stream(typename DeviceType::execution_space());
    frame.deviation = this->model_deviation.due();
    // Stream submission keeps the primary graph and collective halo transport
    // invariant across deviation steps; the scatter record optionally captures
    // raw model-unit forces into d_out_force when deviation is due.
    frame.stream_submission = canonical_graph && frame.stream;
    // Intermittent tallies must not change the addresses in a collective
    // replay or in a graph with a recorded source transpose.
    const bool fixed = requirements.source_csr ||
                       (multi_rank && canonical_graph &&
                        (frame.stream_submission || !requirements.reads_halo));
    // Explicit graphs have no direct global-virial output and reduce the
    // per-node virial buffer instead. Direct evaluations always require an
    // atomic-energy buffer when local nodes are present.
    const auto resolve = [&](bool energy, bool global_virial,
                             bool atomic_virial, bool direct,
                             bool keep_fixed) -> ModelKokkosStep::Outputs {
      const bool virial = global_virial || keep_fixed;
      return {energy || direct || keep_fixed, canonical_graph && virial,
              atomic_virial || (!canonical_graph && virial)};
    };
    frame.outputs = resolve(this->eflag_global || this->eflag_atom,
                            this->vflag_global || frame.deviation,
                            this->cvflag_atom, !frame.stream_submission, fixed);
    if (frame.deviation) {
      frame.ensemble = resolve(false, true, false, true, false);
    }
    return frame;
  }

  // All consumers of a graph share the same submission and capacity checks.
  // A host tally can complete the outstanding device validation.
  template <class Style, class Model, class Input, class Tally>
  void evaluate_device(Style& style,
                       Model& model,
                       const ModelKokkosStep& frame,
                       const Input& input,
                       Tally tally) {
    CanonicalHaloBindings<DeviceType> bindings(
        compact_graph, frame.partition, this->world, frame.row_bound,
        !frame.outputs.atomic_virial && !this->domain->box_change &&
            this->scale[1][1] == 1.);

    DP_CanonicalStep step{};
    auto* callbacks = frame.use_callbacks() ? &step : nullptr;
    const auto evaluate = [&] {
      if (canonical_graph && !frame.rows) {
        // No per-node output is read on this rank. A long-range solver
        // still participates in its partition-wide evaluation.
        if (frame.outputs.global_virial) {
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
        style.evaluate_model(model, frame, input, callbacks);
      } catch (deepmd_compat::deepmd_exception& e) {
        this->error->one(FLERR, e.what());
      }
    };

    for (;;) {
      if (callbacks) {
        prepare_step(*callbacks, frame.stage_forces());
      }
      evaluate();
      if (frame.driving && bindings.repeat()) {
#ifdef DEEPMD_CANONICAL_BINDING
        if (deepmd::canonical_profiling()) {
          deepmd::canonical_profile(model_device())
              << "event=retry rank=" << this->comm->me
              << " storage=" << compact_graph.edge_storage << '\n';
        }
#endif
        continue;
      }
      const bool complete = tally();
      if (!frame.independent_retry || frame.partitioned ||
          !compact_graph.overflow(complete)) {
        break;
      }
      compact_graph.retry(false);
    }
  }

  template <class Style>
  void compute_frame(Style& style, const ModelKokkosStep& frame) {
    const auto input = style.prepare_inputs(frame);
    reserve_outputs(frame);
    // With either Newton flag set, LAMMPS clears and returns the shared
    // ghost forces once for all substyles, even for a full neighbor list.
    const bool reverse_forces =
        multi_rank && !frame.partition.fold && !this->force->newton;
    bind_forces(reverse_forces, frame.deviation && !frame.stage_forces());

    double energy = 0.;
    std::vector<double> virial;
    const bool read_virial = this->vflag_global || frame.deviation;
    const auto tally = [&] {
      if (this->eflag_global) {
        energy = sum_energy();
      }
      if (read_virial) {
        virial = output_virial(style);
      }
      return read_virial || (this->eflag_global && compact_graph.nodes.owned);
    };
    evaluate_device(style, *this->primary, frame, input, tally);
    if (frame.stage_forces()) {
      scatter_force(force_scatter(), d_out_force.data(),
                    d_out_force_mag.data());
    }
    if (reverse_forces) {
      ghost_fold.fold(this->comm, this->world, this, width);
    }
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
    if (this->cvflag_atom) {
      ghost_fold.tally_centroid(this->lmp, this, compact_graph.nodes,
                                d_atom_virial, scale * unit, this->cvatom);
    }
    if (frame.deviation) {
      auto& outputs = this->model_deviation;
      const int columns = outputs.width();
      ghost_fold.begin_rows(this->lmp, compact_graph.nodes, columns);
      const auto store = [&](int model, const std::vector<double>& tensor) {
        outputs.store_virial(model, tensor);
        ghost_fold.store_columns(compact_graph.nodes, columns, model * width,
                                 d_out_force.data(), d_out_force_mag.data());
      };
      store(0, virial);
      const auto member = frame.ensemble_step();
      for (std::size_t i = 0; i < this->ensemble.size(); ++i) {
        evaluate_device(style, this->ensemble[i], member, input,
                        [] { return false; });
        store(i + 1, output_virial(style));
      }
      const auto local = static_cast<std::size_t>(this->atom->nlocal);
      outputs.rows().resize(local * columns);
      ghost_fold.collect_rows(this->lmp, this, columns, outputs.rows().data());
      outputs.write(unit, this->force_unit_cvt_factor);
    }
  }

  Graph compact_graph;
  CompactCanonicalHalo<DeviceType> halo_exchange;
  CanonicalRequirements requirements;
  bool canonical_graph = true;
  bool multi_rank = false;

  Values d_atom_energy, d_out_force, d_out_force_mag, d_atom_virial;
  Kokkos::View<double[9], DeviceType> d_graph_virial;

  template <class Style>
  void prepare_graph(Style& style, ModelKokkosStep& frame) {
    auto& list = *static_cast<NeighListKokkos<DeviceType>*>(this->list);
    if (canonical_graph) {
      const auto needed = frame.all_outputs();
      const bool short_range =
          frame.stream_submission && !requirements.long_range;
      frame.independent_retry =
          short_range && !multi_rank && requirements.source_csr;
      compact_graph.nodes.prepare(list);
      frame.partition = halo_exchange.partition(
          this->lmp, compact_graph, list, requirements, frame.stream_submission,
          needed.atomic_virial);
      if constexpr (!Magnetic) {
        style.prepare_slabs(frame, list);
      }
      if (frame.partitioned) {
        this->global_atoms.require();
        frame.rows = compact_graph.nodes.total;
      } else {
        CanonicalGraphPlan plan;
        plan.source_csr = requirements.source_csr || needed.atomic_virial;
        plan.pad_nodes =
            multi_rank && !frame.partition.plan && !requirements.long_range;
        plan.defer_fill = short_range && !frame.partition.fixed_storage &&
                          !this->domain->box_change;
        plan.storage = frame.partition.storage_policy(frame.independent_retry);
        frame.rows = compact_graph.materialize(
            list, this->cutoff, this->dist_unit_cvt_factor, plan);
        if (short_range && requirements.source_csr) {
          frame.row_bound = list.d_neighbors.extent(1);
        }
      }
#ifdef DEEPMD_CANONICAL_BINDING
      if (compact_graph.nodes.refreshed && deepmd::canonical_profiling()) {
        deepmd::canonical_profile(model_device())
            << "event=geometry rank=" << this->comm->me
            << " owned=" << compact_graph.nodes.owned << " nodes=" << frame.rows
            << " images=" << this->atom->nghost
            << " candidates=" << compact_graph.nodes.candidates.total
            << " storage=" << compact_graph.edge_storage
            << " fixed=" << compact_graph.fixed_extent << " fixed_plan="
            << (frame.partition.plan && frame.partition.plan->fixed)
            << " replicas=" << frame.replicas << '\n';
      }
#endif
    } else if constexpr (!Magnetic) {
      frame.edge_count = style.build_edges_device();
      frame.rows = compact_graph.nodes.total;
    }
    // Every rank joins the membership vote and denominator update, including
    // ranks with no owned atoms and ranks that skip local inference.
    this->global_atoms.update(*this->primary, this->ensemble,
                              this->atom->natoms, compact_graph.nodes.owned,
                              this->world, multi_rank,
                              compact_graph.nodes.refreshed);
  }

  void reserve_outputs(const ModelKokkosStep& frame) {
    scatter_rows =
        frame.partition.fold ? compact_graph.nodes.owned : frame.rows;
    // Ownership and total node count can grow independently. Folded force
    // buffers cover only owners, even when a model reads halo features.
    const auto needed = frame.all_outputs();
    const auto local = static_cast<std::size_t>(this->atom->nlocal);
    const auto force_size = 3 * static_cast<std::size_t>(scatter_rows);
    const auto virial_size = 9 * static_cast<std::size_t>(frame.rows);
    if (needed.energy && d_atom_energy.extent(0) < local) {
      d_atom_energy = Values("deepmd/kk:atom_energy", local);
    }
    if ((frame.stage_forces() || frame.deviation) &&
        d_out_force.extent(0) < force_size) {
      d_out_force = Values("deepmd/kk:out_force", force_size);
      if constexpr (Magnetic) {
        d_out_force_mag = Values("dpa4spin/kk:out_force_mag", force_size);
      }
    }
    if (needed.atomic_virial && d_atom_virial.extent(0) < virial_size) {
      d_atom_virial = Values("deepmd/kk:atom_virial", virial_size);
    }
  }

 private:
  ForceScatter force_scatter() const {
    const auto& nodes = compact_graph.nodes;
    return {d_target.data(),
            d_magnetic_target.data(),
            nodes.halo_mapping() ? nodes.d_model2loc.data() : nullptr,
            compact_graph.guarded_count(),
            compact_graph.edge_storage,
            scatter_rows,
            this->scale[1][1] * this->force_unit_cvt_factor,
            this->scale[1][1] * this->precession_unit_cvt_factor};
  }

  // A staged consumer isolates speculative results from the integrator.
  // Both force fields are contiguous triples in model-node order.
  template <class T>
  void stage_vector(const T* data, Values output) const {
    if (!scatter_rows) {
      return;
    }
    const auto size = 3 * static_cast<std::size_t>(scatter_rows);
    const auto target =
        Kokkos::subview(output, Kokkos::make_pair(std::size_t{0}, size));
    using Source = Kokkos::View<const T*, DeviceType, Kokkos::MemoryUnmanaged>;
    Kokkos::deep_copy(compact_graph.step_space(), target, Source(data, size));
  }

  void prepare_step(DP_CanonicalStep& step, bool staged) {
    step.context = this;
    step.bind_stream = [](void* context, void* stream) {
      static_cast<PairModelKokkos*>(context)->compact_graph.bind_stream(stream);
    };
    step.fill = nullptr;
    step_layout.clear();
    Graph::append(step_layout, staged);
    if (staged) {
      Graph::append(step_layout, scatter_rows);
      Graph::append(step_layout, d_out_force.data());
      if constexpr (Magnetic) {
        Graph::append(step_layout, d_out_force_mag.data());
      }
      step.consume = [](void* context, const DP_DeviceField* fields,
                        int count) {
        auto* pair = static_cast<PairModelKokkos*>(context);
        consume_force_fields<Magnetic>(
            pair->error, fields, count,
            [pair](const auto* force, const auto* mag) {
              pair->stage_vector(force, pair->d_out_force);
              if constexpr (Magnetic) {
                pair->stage_vector(mag, pair->d_out_force_mag);
              }
            });
      };
    } else {
      step_scatter = force_scatter();
      step_scatter.append_layout(step_layout);
      step.consume = [](void* context, const DP_DeviceField* fields,
                        int count) {
        auto* pair = static_cast<PairModelKokkos*>(context);
        consume_force_fields<Magnetic>(
            pair->error, fields, count,
            [pair](const auto* force, const auto* mag) {
              pair->scatter_force(pair->step_scatter, force, mag);
            });
      };
    }
    compact_graph.prepare_step(step, step_layout);
    if (compact_graph.deferred) {
      step.fill = [](void* context) {
        static_cast<PairModelKokkos*>(context)->compact_graph.launch_fill();
      };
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

  int scatter_rows = 0;
  Values d_local_energy;
  ForceScatter step_scatter{};
  ForceTarget force_target{};
  Kokkos::View<ForceTarget, DeviceType> d_target;
  MagneticTarget magnetic_target{};
  Kokkos::View<MagneticTarget, DeviceType> d_magnetic_target;
  std::vector<std::int64_t> step_layout;
  ModelGhostFold<DeviceType> ghost_fold;
};

}  // namespace LAMMPS_NS
