// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "session/conditioning.h"
#include "session/package.h"

namespace deepmd::runtime {

class CanonicalExecution;
class CanonicalPlanner;

// One model owns its programs, mutable conditions and replay resources.
// Host evaluation and device submission both serialize on this session.
struct EnergySession {
  using Loader = torch::inductor::AOTIModelPackageLoader;

  explicit EnergySession(ModelPackage& package);
  ~EnergySession();

  bool requires_global_natoms() const;
  void set_global_natoms(std::int64_t count);
  void set_condition(const std::vector<double>& condition);
  void check_condition(const std::vector<double>& condition, int frames) const;
  bool use_communication(const InputNlist& list) const;
  Loader& select(std::int64_t nodes, std::int64_t edges);

  // A canonical program keeps the default condition at a stable address.
  // A per-call override never mutates that storage.
  at::Tensor condition_tensor(const std::vector<double>& values) const {
    if (values.empty() && canonical_charge_spin.defined()) {
      return canonical_charge_spin;
    }
    return make_chg_spin_tensor(values.empty() ? default_chg_spin : values,
                                program.dim_chg_spin, device,
                                program.coord_dtype());
  }

  // Host calls may replace topology or read constants before the forward.
  // Hold the lock until all requested fields have reached the host.
  template <class Evaluate>
  void run_synchronous(Evaluate&& evaluate) {
    translate_error([&] {
      const std::lock_guard<std::mutex> lock(mutex);
      wait();
      evaluate();
    });
  }

  const ProgramMetadata program;
  const torch::Device device;
  const int dfparam;
  const int daparam;
  const bool has_default_fparam;
  std::vector<double> default_fparam;
  int ntypes_spin = 0;
  std::vector<bool> use_spin;
  std::vector<std::string> output_keys;
  std::optional<double> mesh_spacing;
  std::vector<int> pair_exclude_host;
  at::Tensor pair_exclude_table;
  std::unique_ptr<Loader> loader;
  // The nested communication archive must outlive its loader.
  std::unique_ptr<TempFile> with_comm_file;
  std::unique_ptr<Loader> with_comm_loader;
  // A folded condition can remain settable without an input tensor slot.
  int condition_width;
  std::vector<double> default_chg_spin;
  std::vector<std::pair<double, double>> condition_ranges;
  std::unique_ptr<GlobalAtomCount> global_count;
  std::unique_ptr<ChargeStateFold> fold;
  at::Tensor canonical_charge_spin;
  std::int64_t condition_generation = 0;
  mutable std::mutex mutex;
  std::unique_ptr<CanonicalPlanner> planner;
  // Retire captured work before releasing its programs and constants.
  std::unique_ptr<CanonicalExecution> execution;

 private:
  void wait();
};

inline void check_atomic_virial(bool requested, bool available) {
  if (requested && !available) {
    throw deepmd_exception(
        "Atomic virial was requested but the .pt2 model was exported without "
        "it (do_atomic_virial=False). Regenerate the archive with "
        "dp freeze -c model.pt -o model.pt2.");
  }
}

}  // namespace deepmd::runtime
