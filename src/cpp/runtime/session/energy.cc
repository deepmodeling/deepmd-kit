// SPDX-License-Identifier: LGPL-3.0-or-later
#include "session/energy.h"

#include <c10/core/DeviceGuard.h>

#include "execution/workspace.h"
#include "session/conditioning.h"

namespace deepmd::runtime {

class CanonicalPlanner {
 public:
  CanonicalPlanner(std::shared_ptr<PackageArchive> source,
                   const JsonValue& metadata)
      : plan_([&](const char* key) { return metadata.at(key).get<double>(); }),
        source_(std::move(source)) {}

  bool matches(std::int64_t nodes, std::int64_t edge_storage) const {
    return nodes == nodes_ && edge_storage == edge_storage_;
  }

  Program& select(Program& standard,
                  const torch::Device& device,
                  std::int64_t nodes,
                  std::int64_t edge_storage) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (!matches(nodes, edge_storage)) {
      const bool use =
          plan_.use_checkpoint(device.index(), nodes, edge_storage);
      if (use && source_) {
        loader_ = bind_program(*source_, kCheckpointProgram, device, true);
        source_.reset();
      }
      checkpointed_ = use;
      nodes_ = nodes;
      edge_storage_ = edge_storage;
    }
#else
    (void)device;
    (void)nodes;
    (void)edge_storage;
#endif
    return checkpointed_ ? *loader_ : standard;
  }

 private:
  const GraphMemoryPlan plan_;
  std::int64_t nodes_ = -1, edge_storage_ = -1;
  bool checkpointed_ = false;
  std::shared_ptr<PackageArchive> source_;
  std::unique_ptr<Program> loader_;
};

EnergySession::EnergySession(ModelPackage& package)
    : program(package.program),
      device(package.device()),
      dfparam(read_width(package.metadata, "dim_fparam")),
      daparam(read_width(package.metadata, "dim_aparam")),
      has_default_fparam(read_flag(package.metadata, "has_default_fparam")),
      charge_spin_width(program.charge_spin_input_width) {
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
  if (program.long_range && metadata.at("topologies").size() == 2) {
    mesh_spacing = metadata.at("topology_params")
                       .at("pme_mesh")
                       .at("spacing")
                       .get<double>();
    if (!std::isfinite(*mesh_spacing) || *mesh_spacing <= 0) {
      throw deepmd_exception("PME mesh spacing must be finite and positive.");
    }
  }
  const auto& keys = package.output_keys;
  slots = {
      keys.size(),
      output_slot(keys, "energy"),
      output_slot(keys, "atom_energy"),
      output_slot(keys, "force"),
      output_slot(keys, "virial"),
      output_slot(keys, "atom_virial", program.do_atomic_virial),
      output_slot(keys, "force_mag", program.spin_scheme != SpinScheme::None)};
  loader = bind_program(*package.source, kPrimaryProgram, device,
                        program.spin_scheme != SpinScheme::Virtual);
  pair_keep_host = package.load_pair_keep_table(pair_keep_table);

  if (program.has_comm_artifact) {
    pending_comm = package.source;
  }
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (program.canonical && device.is_cuda() &&
      metadata.contains("canonical_checkpoint")) {
    planner = std::make_unique<CanonicalPlanner>(
        package.source, metadata.at("canonical_checkpoint"));
  }
#endif
  if (program.neutral_requires_count.has_value()) {
    global_count = std::make_unique<GlobalAtomCount>(
        device, *program.neutral_requires_count);
  }
  if (metadata.contains("charge_state_constants")) {
    charge_spin_width =
        static_cast<int>(metadata.at("default_chg_spin").size());
    fold = std::make_unique<ChargeStateFold>(
        metadata.at("charge_state_constants").get<std::vector<std::string>>(),
        bind_program(*package.source, kChargeProgram, device, false));
  }
  current_charge_spin = read_default_chg_spin(metadata, charge_spin_width);
  condition_ranges = read_chg_spin_table_ranges(metadata, charge_spin_width);
  check_charge_spin_domain(current_charge_spin, condition_ranges);
  if (program.canonical && program.charge_spin_input_width &&
      !current_charge_spin.empty()) {
    canonical_charge_spin = condition_tensor({});
  }
}

EnergySession::~EnergySession() = default;

bool EnergySession::requires_global_natoms() const {
  const std::lock_guard<std::mutex> lock(mutex);
  return global_count && global_count->required(current_charge_spin);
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
    if (charge_spin_width && current_charge_spin.empty()) {
      throw deepmd_exception(
          "This model requires charge_spin. Provide a state for each frame "
          "or call set_charge_spin before inference.");
    }
    return;
  }
  const auto width = static_cast<std::size_t>(charge_spin_width);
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
  if (program.charge_spin_input_width) {
    return;
  }
  // A folded state can be restated for any number of frames. Changing
  // it requires a synchronized update of the program constants.
  for (std::size_t i = 0; i < condition.size(); ++i) {
    if (condition[i] != current_charge_spin[i % width]) {
      throw deepmd_exception(
          "The requested charge or spin multiplicity differs from the current "
          "setting. Call set_charge_spin before inference to change it. "
          "Omit charge_spin to keep it.");
    }
  }
}

void EnergySession::check_condition_update(
    const std::vector<double>& condition) const {
  if (!charge_spin_width) {
    throw deepmd_exception(
        "this model was not frozen with a charge/spin condition");
  }
  if (condition.size() != static_cast<std::size_t>(charge_spin_width)) {
    throw deepmd_exception("the charge/spin condition carries " +
                           std::to_string(condition.size()) +
                           " values but the model expects " +
                           std::to_string(charge_spin_width));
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
    canonical_charge_spin.copy_(make_chg_spin_tensor(
        condition, program.charge_spin_input_width, torch::kCPU));
  } else if (program.canonical && program.charge_spin_input_width) {
    canonical_charge_spin = condition_tensor(condition);
  }
  ++condition_generation;
  current_charge_spin.swap(next);
}

Program& EnergySession::select(std::int64_t nodes, std::int64_t edge_storage) {
  if (!planner) {
    return *loader;
  }
  // Release obsolete graph pools before measuring available device memory.
  if (execution && !planner->matches(nodes, edge_storage)) {
    execution->invalidate();
  }
  return planner->select(*loader, device, nodes, edge_storage);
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

void EnergySession::check_exchange(const InputNlist& list) {
  if (!program.has_comm_artifact) {
    throw deepmd_exception(
        "This model has no multi-rank communication program. Run on one rank "
        "or, if the model supports MPI exchange, freeze it without "
        "--single-rank or --no-comm-artifact.");
  }
  // The first distributed request binds its program under the session lock
  // before any rank can enter an exchange. A local request never extracts it.
  if (pending_comm) {
    const auto failure = [](const char* reason) {
      return deepmd_exception(
          std::string("The packaged communication program failed to load: ") +
          reason);
    };
    try {
      program.check_layout(pending_comm->metadata,
                           kCommunicationProgram.layout);
      with_comm_loader =
          bind_program(*pending_comm, kCommunicationProgram, device, false);
      pending_comm.reset();
    } catch (const c10::Error& error) {
      throw failure(error.what_without_backtrace());
    } catch (const deepmd_exception&) {
      throw;
    } catch (const std::exception& error) {
      throw failure(error.what());
    }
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
  // A virtual-spin program consumes two sites per physical atom and
  // projects both responses onto the original atom before returning.
  const auto nodes = inputs.front().size(0) /
                     (program.spin_scheme == SpinScheme::Virtual ? 2 : 1);
  return read_outputs((comm.empty() ? loader : with_comm_loader)->run(inputs),
                      nodes);
}

EnergyOutputs EnergySession::read_outputs(std::vector<at::Tensor> values,
                                          std::int64_t nodes) const {
  if (values.size() != slots.count) {
    throw deepmd_exception("Model returned " + std::to_string(values.size()) +
                           " outputs but expected " +
                           std::to_string(slots.count) + " from output_keys.");
  }
  // Check the physical axes before slicing owned rows or flattening
  // tensor components for the host and device APIs.
  const auto take = [&](std::size_t index, const char* name, std::int64_t rows,
                        std::int64_t width) {
    if (index == slots.count) {
      return at::Tensor{};
    }
    const auto shape = values[index].sizes();
    if (shape != at::IntArrayRef{rows, width} &&
        !(width == 9 && shape == at::IntArrayRef{rows, 3, 3})) {
      throw deepmd_exception(std::string(name) + " has shape " +
                             c10::str(shape) + ". Expected " +
                             std::to_string(rows) + " rows of " +
                             std::to_string(width) + " values.");
    }
    return std::move(values[index]);
  };
  return {take(slots.energy, "energy", 1, 1),
          take(slots.atom_energy, "atom_energy", nodes, 1),
          take(slots.force, "force", nodes, 3),
          take(slots.virial, "virial", 1, 9),
          take(slots.atom_virial, "atom_virial", nodes, 9),
          take(slots.force_mag, "force_mag", nodes, 3)};
}

}  // namespace deepmd::runtime
