// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "execution/halo.h"
#include "graph/external.h"
#include "host/batch.h"
#include "session/energy.h"

namespace deepmd::runtime {

// The host supplies owned atoms followed by periodic images or remote
// neighbors. Bounded models keep these rows for selection. A complete
// single domain folds the endpoints onto their owners after using the
// image coordinates. Every distributed graph returns the extended forces.
template <typename T>
struct ExternalDomain {
  const bool separate;
  const void* const world;
  const bool reduce_owned;
  ExternalFrame<T> frame;
  int nodes = 0;
  HostExchange exchange;
  at::Tensor positions;
  std::optional<CanonicalGraphTensorPack> compact;
  Program* selected = nullptr;

  template <class Validate>
  ExternalDomain(EnergySession& session,
                 ExternalTopology& topology,
                 const FrameInputs<T>& input,
                 const InputNlist& list,
                 int nghost,
                 int ago,
                 bool atomic_virial,
                 Validate validate)
      : separate(session.host_exchange(list)),
        world(list.nprocs > 1 && (separate || session.program.main_halo ||
                                  session.program.long_range)
                  ? list.world
                  : nullptr),
        reduce_owned(list.nprocs > 1 && !session.program.bounded) {
    const auto& program = session.program;
    const auto layout = source_rows(program, list.nprocs);
    const bool cached = prepare_domain(world, [&] {
      // A selection or input error on one rank must participate in the
      // same vote as its peers, including ranks with no owned atoms.
      frame =
          ExternalFrame<T>(input.coord, input.atype, input.aparam, nghost,
                           program.ntypes, session.daparam, world != nullptr);
      nodes = layout == SourceRows::Folded ? frame.owned : frame.total;
      check_frame_box(input.box.size());
      validate(frame, nodes);
      check_fparam_size(input.fparam, session.default_fparam, session.dfparam);
      if (separate) {
        if (program.spin_scheme == SpinScheme::Native) {
          throw deepmd_exception(
              "Native-spin inference requires main-halo feature exchange.");
        }
        session.check_exchange(list);
      }
      const bool main = list.nprocs > 1 && program.main_halo;
      if (separate || main) {
        exchange.prepare(list, frame.owned, frame.ghosts,
                         main ? &session.device : nullptr, &frame.selected,
                         nghost);
      }
      topology.prepare(frame, list, nghost, ago, program, session.device,
                       layout, separate);
      // Checkpoint selection depends on the actual edge extent. Bind the
      // selected program before peers can enter a feature exchange.
      if (program.canonical && nodes) {
        const auto device = session.device;
        const bool source_csr = program.needs_source_csr(atomic_virial);
        if (device.is_cuda() || program.long_range) {
          positions = cartesian_tensor(frame.coord, device);
        }
        if (device.is_cuda()) {
          compact = assembleCanonicalGraph(
              topology.index, topology.images, positions,
              type_tensor(frame.types, nodes, device), topology.nodes,
              topology.local, session.pair_exclude_table, program.ntypes,
              program.rcut, source_csr, topology.centers);
        } else {
          const HostGraph model{program, session.pair_exclude_host, source_csr};
          compact = model.assemble<CanonicalGraphTensorPack>(
              topology.host, frame.coord, frame.types, topology.nodes,
              topology.local);
        }
        selected = &session.select(nodes, compact->source.size(0));
      }
      return DomainCheck{
          frame.finite, separate && !program.bounded && !nodes,
          ago != 0 && exchange.packets.matches(topology.packets)};
    });
    if (!cached) {
      exchange.packets.check("host border exchange");
      topology.packets = std::move(exchange.packets);
    }
  }

  // A ranked communication program may have swaps even on an empty domain.
  bool empty() const { return !frame.total && !separate; }

  void copy(const EnergyOutputs& values, FrameResults<T> output) const {
    const FrameOutputs fields{values, frame.owned, nodes, reduce_owned};
    fields.copy({frame.original, frame.selected.size()}, output);
  }

 private:
  static SourceRows source_rows(const ProgramMetadata& program, int ranks) {
    if (program.spin_scheme == SpinScheme::Virtual) {
      return SourceRows::Paired;
    }
    return program.bounded || ranks > 1 ? SourceRows::Extended
                                        : SourceRows::Folded;
  }
};

// Both SDK energy interfaces expose the same metadata and session controls.
// The concrete models supply their respective host and device entry points.
template <class Interface>
class EnergyModel : public Interface {
 public:
  explicit EnergyModel(ModelPackage& package) : session_(package) {
    this->citation_keys_ =
        package.metadata.value("citation_keys", std::vector<std::string>{});
  }

  double cutoff() const override { return session_.program.rcut; }
  int numb_types() const override { return session_.program.ntypes; }
  int numb_types_spin() const override { return session_.ntypes_spin; }
  int dim_fparam() const override { return session_.dfparam; }
  int dim_aparam() const override { return session_.daparam; }
  bool has_default_fparam() const override {
    return session_.has_default_fparam;
  }
  bool is_aparam_nall() const override { return false; }
  void get_type_map(std::string& type_map) override {
    type_map = session_.program.type_map;
  }
  int dim_chg_spin() const override { return session_.condition_width; }
  void check_charge_spin(const std::vector<double>& condition) const override {
    session_.check_condition_update(condition);
  }
  void set_charge_spin(const std::vector<double>& charge_spin) override {
    translate_error([&] { session_.set_condition(charge_spin); });
  }
  bool requires_global_natoms() const override {
    return session_.requires_global_natoms();
  }
  void set_global_natoms(std::int64_t count) override {
    translate_error([&] { session_.set_global_natoms(count); });
  }
  bool uses_canonical_graph_inference() const override {
    return session_.program.canonical;
  }
  bool canonical_graph_requires_source_csr() const override {
    return session_.program.canonical && session_.program.source_csr;
  }
  bool canonical_graph_requires_halo() const override {
    return session_.program.canonical && session_.program.main_halo;
  }

 protected:
  template <typename T>
  void check_inputs(const FrameInputs<T>& inputs,
                    FrameResults<T> outputs,
                    int frames) const {
    check_atomic_virial(outputs.atomic.virial,
                        session_.program.do_atomic_virial);
    session_.check_parameters(inputs.fparam.size(), inputs.aparam.size());
    session_.check_condition(inputs.charge_spin, frames);
  }

  EnergySession session_;
  ExternalTopology topology_;
};

}  // namespace deepmd::runtime
