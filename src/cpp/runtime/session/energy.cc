// SPDX-License-Identifier: LGPL-3.0-or-later
#include "session/energy.h"

#include <c10/core/DeviceGuard.h>

#include "execution/workspace.h"
#include "session/conditioning.h"

namespace deepmd::runtime {

class CanonicalPlanner {
 public:
  using Loader = torch::inductor::AOTIModelPackageLoader;

  CanonicalPlanner(ArchiveReader& archive, const JsonValue& metadata)
      : plan_([&](const char* key) { return metadata.at(key).get<double>(); }),
        file_(archive, "forward_lower_checkpointed.pt2") {}

  bool matches(std::int64_t nodes, std::int64_t edges) const {
    return nodes == nodes_ && edges == edges_;
  }

  Loader& select(Loader& standard,
                 int device,
                 std::int64_t nodes,
                 std::int64_t edges) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (!matches(nodes, edges)) {
      const bool use = plan_.use_checkpoint(device, nodes, edges);
      if (use && !loader_) {
        loader_ =
            std::make_unique<Loader>(file_.path(), "model", true, 1,
                                     static_cast<c10::DeviceIndex>(device));
      }
      checkpointed_ = use;
      nodes_ = nodes;
      edges_ = edges;
    }
#else
    (void)device;
    (void)nodes;
    (void)edges;
#endif
    return checkpointed_ ? *loader_ : standard;
  }

 private:
  const GraphMemoryPlan plan_;
  std::int64_t nodes_ = -1, edges_ = -1;
  bool checkpointed_ = false;
  TempFile file_;
  std::unique_ptr<Loader> loader_;
};

EnergySession::EnergySession(ModelPackage& package)
    : program(package.program),
      device(package.device()),
      dfparam(read_width(package.metadata, "dim_fparam")),
      daparam(read_width(package.metadata, "dim_aparam")),
      has_default_fparam(read_flag(package.metadata, "has_default_fparam")),
      condition_width(program.dim_chg_spin) {
  const auto& metadata = package.metadata;
  const auto kind = metadata.at("output_kind").get<std::string>();
  if (kind != "ener") {
    throw deepmd_exception("Expected an energy model, got output_kind '" +
                           kind + "'.");
  }
  if (program.spin_scheme == SpinScheme::Native &&
      (program.bounded || !program.do_atomic_virial)) {
    throw deepmd_exception(
        "Native spin requires complete neighborhoods and atomic virials.");
  }
  if (program.canonical && (dfparam || daparam)) {
    throw deepmd_exception(
        "This compact package declares fparam or aparam but has no input "
        "slot for it. Freeze the original checkpoint with --lower-kind graph. "
        "If compression requires the compact layout, omit --compress.");
  }
  if (program.spin_scheme != SpinScheme::None) {
    ntypes_spin = read_width(metadata, "ntypes_spin");
    use_spin = metadata.at("use_spin").get<std::vector<bool>>();
  }
  if (has_default_fparam) {
    default_fparam = metadata.at("default_fparam").get<std::vector<double>>();
    if (default_fparam.size() != static_cast<std::size_t>(dfparam)) {
      throw deepmd_exception(
          "default_fparam length does not match dim_fparam.");
    }
  }
  if (program.long_range) {
    for (const auto& name : metadata.at("topologies")) {
      if (name == "pme_mesh") {
        mesh_spacing = metadata.at("topology_params")
                           .at("pme_mesh")
                           .at("spacing")
                           .get<double>();
        if (!std::isfinite(*mesh_spacing) || *mesh_spacing <= 0) {
          throw deepmd_exception(
              "PME mesh spacing must be finite and positive.");
        }
      } else if (name != "all_pairs") {
        throw deepmd_exception("Unknown topology " + name.dump() +
                               " in the .pt2 metadata.");
      }
    }
  }
  const auto keys = metadata.at("output_keys").get<std::vector<std::string>>();
  slots = {
      keys.size(),
      output_slot(keys, "energy"),
      output_slot(keys, "atom_energy"),
      output_slot(keys, "force"),
      output_slot(keys, "virial"),
      output_slot(keys, "atom_virial", program.do_atomic_virial),
      output_slot(keys, "force_mag", program.spin_scheme != SpinScheme::None)};
  const c10::DeviceGuard guard(device);
  loader = package.load_program(program.spin_scheme != SpinScheme::Virtual);
  pair_exclude_host = package.load_pair_exclusions(pair_exclude_table);

  // A failed extraction leaves the single-rank program available. A
  // distributed call requires every rank to use the communication program.
  if (program.has_comm_artifact) {
    try {
      auto file = std::make_unique<TempFile>(package.archive,
                                             "forward_lower_with_comm.pt2");
      with_comm_loader = std::make_unique<Loader>(file->path(), "model", false,
                                                  1, device.index());
      with_comm_file = std::move(file);
    } catch (const c10::Error& error) {
      communication_error = error.what_without_backtrace();
    } catch (const std::exception& error) {
      communication_error = error.what();
    }
    if (!with_comm_loader) {
      std::cerr << "Failed to load the communication program ("
                << communication_error
                << "). Only single-rank inference is available." << std::endl;
    }
  }
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (program.canonical && device.is_cuda() &&
      metadata.contains("canonical_checkpoint")) {
    planner = std::make_unique<CanonicalPlanner>(
        package.archive, metadata.at("canonical_checkpoint"));
  }
#endif
  if (program.neutral_requires_count.has_value()) {
    global_count = std::make_unique<GlobalAtomCount>(
        device, *program.neutral_requires_count);
  }
  fold = ChargeStateFold::load(package.archive, metadata,
                               program.has_comm_artifact, device);
  if (fold) {
    if (!metadata.contains("default_chg_spin") ||
        metadata.at("default_chg_spin").empty()) {
      throw deepmd_exception(
          "A charge-state fold requires a nonempty default_chg_spin.");
    }
    condition_width = static_cast<int>(metadata.at("default_chg_spin").size());
  }
  default_chg_spin = read_default_chg_spin(metadata, condition_width);
  condition_ranges = read_chg_spin_table_ranges(metadata, condition_width);
  check_charge_spin_domain(default_chg_spin, condition_ranges);
  if (program.canonical && program.dim_chg_spin && !default_chg_spin.empty()) {
    canonical_charge_spin = condition_tensor({});
  }
}

EnergySession::~EnergySession() = default;

bool EnergySession::requires_global_natoms() const {
  const std::lock_guard<std::mutex> lock(mutex);
  return global_count && global_count->required(default_chg_spin);
}

void EnergySession::set_global_natoms(std::int64_t count) {
  const std::lock_guard<std::mutex> lock(mutex);
  count = std::max<std::int64_t>(count, 0);
  if (!global_count || global_count->value() == count) {
    return;
  }
  const c10::DeviceGuard guard(device);
  wait();
  global_count->set(count);
}

void EnergySession::wait() {
  if (execution) {
    execution->wait();
  }
}

void EnergySession::check_condition(const std::vector<double>& condition,
                                    int frames) const {
  if (condition.empty()) {
    if (condition_width && default_chg_spin.empty()) {
      throw deepmd_exception(
          "This model requires charge_spin. Provide a state for each frame "
          "or call set_charge_spin before inference.");
    }
    return;
  }
  const auto width = static_cast<std::size_t>(condition_width);
  const auto expected = width * frames;
  if (!width) {
    throw deepmd_exception(
        "This model does not accept charge_spin. Leave it empty.");
  }
  if (condition.size() != width && condition.size() != expected) {
    const auto lengths = frames == 1
                             ? std::to_string(width) + " values for one frame."
                             : std::to_string(width) + " shared values or " +
                                   std::to_string(expected) + " values for " +
                                   std::to_string(frames) + " frames.";
    throw deepmd_exception("charge_spin has " +
                           std::to_string(condition.size()) +
                           " values. Expected " + lengths);
  }
  check_charge_spin_domain(condition, condition_ranges);
  if (program.dim_chg_spin) {
    return;
  }
  // A folded state can be restated for any number of frames. Changing
  // it requires a synchronized update of the program constants.
  for (std::size_t i = 0; i < condition.size(); ++i) {
    if (condition[i] != default_chg_spin[i % width]) {
      throw deepmd_exception(
          "The requested charge or spin multiplicity differs from the current "
          "setting. Call set_charge_spin before inference to change it. "
          "Omit charge_spin to keep it.");
    }
  }
}

void EnergySession::check_condition_update(
    const std::vector<double>& condition) const {
  if (!condition_width) {
    throw deepmd_exception(
        "this model was not frozen with a charge/spin condition");
  }
  if (condition.size() != static_cast<std::size_t>(condition_width)) {
    throw deepmd_exception("the charge/spin condition carries " +
                           std::to_string(condition.size()) +
                           " values but the model expects " +
                           std::to_string(condition_width));
  }
  check_charge_spin_domain(condition, condition_ranges);
}

void EnergySession::set_condition(const std::vector<double>& condition) {
  check_condition_update(condition);
  // Prepare the host state before installing constants on the device.
  std::vector<double> next(condition);
  const std::lock_guard<std::mutex> lock(mutex);
  const c10::DeviceGuard guard(device);
  if (execution) {
    execution->wait();
    execution->invalidate();
  }
  if (fold) {
    fold->apply(condition, device, *loader);
  }
  // A blocking host copy publishes an explicit condition at the same address.
  if (canonical_charge_spin.defined()) {
    canonical_charge_spin.copy_(
        make_chg_spin_tensor(condition, program.dim_chg_spin, torch::kCPU));
  } else if (program.canonical && program.dim_chg_spin) {
    canonical_charge_spin = condition_tensor(condition);
  }
  ++condition_generation;
  default_chg_spin.swap(next);
}

EnergySession::Loader& EnergySession::select(std::int64_t nodes,
                                             std::int64_t edges) {
  if (!planner) {
    return *loader;
  }
  // Release obsolete graph pools before measuring available device memory.
  if (execution && !planner->matches(nodes, edges)) {
    execution->invalidate();
  }
  return planner->select(*loader, device.index(), nodes, edges);
}

// A rank without ghosts can still send features. Select the same program
// on all ranks independently of the number of local swaps.
bool EnergySession::host_exchange(const InputNlist& list) const {
  if (list.nprocs <= 1) {
    return false;
  }
  if (program.main_halo) {
    check_feature_exchange(list);
  }
  if (program.long_range && !list.world) {
    throw deepmd_exception(
        "Multi-rank long-range inference requires InputNlist::world.");
  }
  return !program.canonical && !program.main_halo &&
         (program.has_comm_artifact || program.has_message_passing);
}

bool EnergySession::device_exchange(const InputNlist* list,
                                    bool extended) const {
  // An explicit list can request the packaged communication program even
  // on one rank. Extended message-passing graphs require the list.
  const bool required =
      program.has_message_passing && (extended || (list && list->nprocs > 1));
  if (!required && !(list && program.has_comm_artifact)) {
    return false;
  }
  if (!list) {
    throw deepmd_exception(
        "Feature exchange for extended device nodes requires comm_nlist.");
  }
  return true;
}

void EnergySession::check_exchange(const InputNlist& list) const {
  if (!program.has_comm_artifact) {
    throw deepmd_exception(
        "This model has no multi-rank communication program. Run on one rank "
        "or, if the model supports MPI exchange, freeze it without "
        "--single-rank or --no-comm-artifact.");
  }
  if (!with_comm_loader) {
    throw deepmd_exception(
        "The packaged communication program failed to load: " +
        communication_error);
  }
  check_feature_exchange(list);
}

EnergyOutputs EnergySession::run_graph(
    std::vector<at::Tensor>& inputs,
    const std::vector<at::Tensor>& comm) const {
  inputs.insert(inputs.end(), comm.begin(), comm.end());
  if (global_count) {
    global_count->append(inputs);
  }
  return read_outputs((comm.empty() ? loader : with_comm_loader)->run(inputs));
}

EnergyOutputs EnergySession::read_outputs(
    std::vector<at::Tensor> values) const {
  if (values.size() != slots.count) {
    throw deepmd_exception("Model returned " + std::to_string(values.size()) +
                           " outputs but expected " +
                           std::to_string(slots.count) + " from output_keys.");
  }
  const auto take = [&](std::size_t index) {
    return index == slots.count ? at::Tensor{} : std::move(values[index]);
  };
  return {take(slots.energy), take(slots.atom_energy), take(slots.force),
          take(slots.virial), take(slots.atom_virial), take(slots.force_mag)};
}

}  // namespace deepmd::runtime
