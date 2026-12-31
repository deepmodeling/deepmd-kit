// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/DeviceGuard.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "graph/tensors.h"
#include "local_node_extent.h"
#include "session/conditioning.h"
#include "session/package.h"

namespace deepmd::runtime {

class CanonicalExecution;
class CanonicalPlanner;
struct CanonicalRequest;

inline LocalNodeExtent::Tally host_tally(bool atomic) {
  return atomic ? LocalNodeExtent::Tally::Atomic
                : LocalNodeExtent::Tally::Global;
}

// One model owns its programs, mutable conditions and replay resources.
// Host evaluation and device submission both serialize on this session.
struct EnergySession {
  explicit EnergySession(ModelPackage& package);
  ~EnergySession();

  bool requires_global_natoms() const;
  void set_global_natoms(std::int64_t count);
  void check_condition_update(const std::vector<double>& condition) const;
  void set_condition(const std::vector<double>& condition);
  void check_condition(const std::vector<double>& condition, int frames) const;
  void check_parameters(std::size_t frame_values,
                        std::size_t atom_values) const {
    check_parameter_width("fparam", frame_values, dfparam);
    check_parameter_width("aparam", atom_values, daparam);
  }

  // A separate communication program consumes the swap tensors after the
  // graph and any long-range topologies. Both programs read counts last.
  bool host_exchange(const InputNlist& list) const noexcept;
  bool device_exchange(const InputNlist* list, bool extended) const noexcept;
  void check_exchange(const InputNlist& list);
  Program& prepare_graph(std::vector<at::Tensor>& inputs,
                         const std::vector<at::Tensor>& comm = {}) const {
    inputs.insert(inputs.end(), comm.begin(), comm.end());
    if (global_count) {
      global_count->append(inputs);
    }
    return *(comm.empty() ? loader : with_comm_loader);
  }
  EnergyOutputs run_prepared(
      Program& prog,
      std::vector<at::Tensor>& inputs,
      LocalNodeExtent::Tally tally = LocalNodeExtent::Tally::Global) const;
  void submit_canonical(const CanonicalRequest& call);

  EnergyOutputs read_outputs(std::vector<at::Tensor> values,
                             std::int64_t nodes) const;
  Program& select(std::int64_t nodes, std::int64_t edge_storage);

  // A canonical program keeps the default condition at a stable address.
  // A per-call override never mutates that storage.
  at::Tensor condition_tensor(const std::vector<double>& values) const {
    if (values.empty() && canonical_charge_spin.defined()) {
      return canonical_charge_spin;
    }
    return make_chg_spin_tensor(values.empty() ? current_charge_spin : values,
                                program.charge_spin_input_width, device,
                                program.coord_dtype());
  }

  // Host calls may replace topology or read constants before the forward.
  // Hold the lock until all requested fields have reached the host.
  template <class Evaluate>
  void run_synchronous(Evaluate&& evaluate) {
    translate_error([&] {
      const std::lock_guard<std::mutex> lock(mutex);
      const c10::DeviceGuard guard(device);
      wait();
      evaluate();
    });
  }

  template <class Action>
  auto with_lock(Action&& action) const {
    const std::lock_guard<std::mutex> lock(mutex);
    return action();
  }

  const ProgramMetadata program;
  const torch::Device device;
  const int dfparam;
  const int daparam;
  const bool has_default_fparam;
  std::vector<double> default_fparam;
  int ntypes_spin = 0;
  std::vector<bool> use_spin;
  std::optional<double> mesh_spacing;
  std::vector<int> pair_keep_host;
  at::Tensor pair_keep_table;

 private:
  friend struct CanonicalInputs;
  struct {
    std::size_t count, energy, atom_energy, force, virial, atom_virial,
        force_mag;
  } slots;
  std::unique_ptr<Program> loader;
  std::unique_ptr<Program> with_comm_loader;
  std::vector<double> current_charge_spin;
  std::unique_ptr<ChargeStateFold> fold;
  std::unique_ptr<CanonicalPlanner> planner;

  std::shared_ptr<PackageArchive> pending_comm;
  void wait();

  std::unique_ptr<GlobalAtomCount> global_count;
  at::Tensor canonical_charge_spin;
  std::int64_t condition_generation = 0;
  mutable std::mutex mutex;
  // Retire captured work before releasing its programs and constants.
  std::unique_ptr<CanonicalExecution> execution;
};

inline void check_feature_exchange(const InputNlist& list) {
  if (list.nprocs > 1 && !list.world) {
    throw deepmd_exception(
        "Multi-rank feature exchange requires InputNlist::world.");
  }
}

inline void check_atomic_virial(bool requested, bool available) {
  if (requested && !available) {
    throw deepmd_exception(
        "Atomic virial was requested but the .pt2 model was exported without "
        "it (do_atomic_virial=False). Regenerate the archive with "
        "dp freeze -c model.pt -o model.pt2.");
  }
}

}  // namespace deepmd::runtime
