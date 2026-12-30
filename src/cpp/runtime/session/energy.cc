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
  if (program.spin_scheme == SpinScheme::Native) {
    if (program.bounded || !program.do_atomic_virial) {
      throw deepmd_exception(
          "Native spin requires complete neighborhoods and atomic virials.");
    }
    if (program.canonical && (dfparam || daparam)) {
      throw deepmd_exception(
          "The compact native-spin program has no fparam or aparam slot. "
          "Freeze the model with the graph lower.");
    }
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
      } else if (name != "all_pairs") {
        throw deepmd_exception("Unknown topology " + name.dump() +
                               " in the .pt2 metadata.");
      }
    }
  }
  output_keys = metadata.at("output_keys").get<std::vector<std::string>>();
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
    } catch (const std::exception& error) {
      std::cerr << "Failed to load the communication program (" << error.what()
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
  if (program.canonical && program.dim_chg_spin) {
    canonical_charge_spin =
        make_chg_spin_tensor(default_chg_spin, program.dim_chg_spin, device);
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
  check_call_charge_spin(condition, frames, condition_width,
                         program.dim_chg_spin > 0, default_chg_spin,
                         condition_ranges);
}

void EnergySession::set_condition(const std::vector<double>& condition) {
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
  // Prepare the host state before installing constants on the device.
  std::vector<double> next(condition);
  const std::lock_guard<std::mutex> lock(mutex);
  if (execution) {
    execution->wait();
    execution->invalidate();
  }
  if (fold) {
    const c10::DeviceGuard guard(device);
    fold->apply(condition, device, *loader);
    if (device.is_cuda()) {
      synchronize_current_accelerator_stream(device.index());
    }
  }
  // A blocking host copy publishes an explicit condition at the same address.
  if (canonical_charge_spin.defined()) {
    canonical_charge_spin.copy_(
        make_chg_spin_tensor(condition, program.dim_chg_spin, torch::kCPU));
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

// A rank without ghosts can still supply features to a neighboring rank.
// All ranks choose the same program, independently of their local swaps.
bool EnergySession::use_communication(const InputNlist& list) const {
  if (list.nprocs <= 1 || program.canonical) {
    return false;
  }
  if (program.has_comm_artifact && !with_comm_loader) {
    throw deepmd_exception(
        "Multi-rank inference requires the with-comm artifact, but it failed "
        "to load at init time.");
  }
  if (program.has_message_passing && !program.has_comm_artifact) {
    throw deepmd_exception(
        "Multi-rank message-passing inference requires a with-comm artifact. "
        "Export the model with use_loc_mapping=False and communication "
        "enabled.");
  }
  if (program.has_comm_artifact && !list.world) {
    throw deepmd_exception(
        "Multi-rank feature exchange requires InputNlist::world.");
  }
  return program.has_comm_artifact;
}

}  // namespace deepmd::runtime
