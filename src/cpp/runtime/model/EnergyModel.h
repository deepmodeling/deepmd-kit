// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "graph/external.h"
#include "host/batch.h"
#include "session/energy.h"

namespace deepmd::runtime {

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
