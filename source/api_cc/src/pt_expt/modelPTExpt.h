// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <iostream>
#include <map>
#include <type_traits>

#include "commonPT.h"
#include "commonPTExpt.h"
#include "executionPTExpt.h"

namespace deepmd::ptexpt {

template <class Evaluate>
auto translate_error(Evaluate&& evaluate) {
  try {
    return evaluate();
  } catch (const deepmd_exception&) {
    throw;
  } catch (const std::exception& error) {
    throw deepmd_exception("DeePMD-kit PyTorch Exportable backend error: " +
                           std::string(error.what()));
  }
}

template <typename T>
void check_fparam_size(const std::vector<T>& input,
                       const std::vector<double>& defaults,
                       int width) {
  const auto size = input.empty() ? defaults.size() : input.size();
  if (size != static_cast<std::size_t>(width)) {
    throw deepmd_exception(
        "fparam holds " + std::to_string(size) +
        " values but the model expects dim_fparam=" + std::to_string(width) +
        ". Provide fparam explicitly or freeze the model with a default.");
  }
}

// The compiled forward omits inputs of width zero. Empty owned partitions
// of a model that does read atomic parameters retain the declared width.
template <typename T>
at::Tensor make_fparam_tensor(const std::vector<T>& input,
                              const std::vector<double>& defaults,
                              int width,
                              const torch::Device& device,
                              torch::ScalarType dtype = torch::kFloat64) {
  if (!width && input.empty()) {
    return {};
  }
  check_fparam_size(input, defaults, width);
  if (input.empty()) {
    return torch::from_blob(const_cast<double*>(defaults.data()), {1, width},
                            torch::kFloat64)
        .to(device, dtype);
  }
  return torch::from_blob(const_cast<T*>(input.data()), {1, width},
                          c10::CppTypeToScalarType<T>::value)
      .to(device, dtype);
}

template <typename T>
at::Tensor make_aparam_tensor(const std::vector<T>& values,
                              std::int64_t owned,
                              std::int64_t width,
                              const torch::Device& device,
                              torch::ScalarType dtype = torch::kFloat64) {
  if (!width && values.empty()) {
    return {};
  }
  if (static_cast<std::int64_t>(values.size()) != owned * width) {
    throw deepmd_exception("aparam has " + std::to_string(values.size()) +
                           " values, but the model expects nloc * daparam = " +
                           std::to_string(owned * width) + ".");
  }
  if (!owned) {
    return torch::empty({0, width}, torch::dtype(dtype).device(device));
  }
  return torch::from_blob(const_cast<T*>(values.data()), {owned, width},
                          c10::CppTypeToScalarType<T>::value)
      .to(device, dtype);
}

// A rank without ghosts can still supply features to a neighboring rank.
// All ranks choose the same program, independently of their local swaps.
inline bool use_communication(const InputNlist& list,
                              const ProgramMetadata& program,
                              bool loaded) {
  if (list.nprocs <= 1 || program.kind == kCanonicalLowerKind) {
    return false;
  }
  if (program.has_comm_artifact && !loaded) {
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

inline void check_atomic_virial(bool requested, bool available) {
  if (requested && !available) {
    throw deepmd_exception(
        "Atomic virial was requested but the .pt2 model was exported without "
        "it (do_atomic_virial=False). Regenerate the archive with "
        "dp freeze -c model.pt -o model.pt2.");
  }
}

// AOTInductor accepts only the tensor-valued slots of GraphInputs, in
// signature order. Complete neighborhoods carry the two CSR views. Ranked
// neighborhoods instead carry the geometry needed after edge selection.
template <class Graph>
std::vector<at::Tensor> graph_inputs(const Graph& graph,
                                     const at::Tensor& spin,
                                     const at::Tensor& fparam,
                                     const at::Tensor& aparam,
                                     const at::Tensor& condition) {
  std::vector<at::Tensor> inputs;
  inputs.reserve(16);
  inputs.push_back(graph.atype);
  inputs.push_back(graph.n_node);
  inputs.push_back(graph.n_local);
  inputs.push_back(graph.edge_index);
  inputs.push_back(graph.edge_vec);
  inputs.push_back(graph.edge_mask);
  if constexpr (std::is_same_v<Graph, GraphTensorPack>) {
    inputs.push_back(graph.destination_order);
    inputs.push_back(graph.destination_row_ptr);
    inputs.push_back(graph.source_order);
    inputs.push_back(graph.source_row_ptr);
  }
  const auto append = [&inputs](const at::Tensor& field) {
    if (field.defined()) {
      inputs.push_back(field);
    }
  };
  append(spin);
  append(fparam);
  append(aparam);
  append(condition);
  if constexpr (!std::is_same_v<Graph, GraphTensorPack>) {
    append(graph.centers);
    append(graph.displacements);
    append(graph.sources);
    append(graph.coord);
    append(graph.token_mask);
    append(graph.owner_index);
  }
  return inputs;
}

inline void extract_outputs(std::map<std::string, at::Tensor>& output,
                            const std::vector<std::string>& keys,
                            const std::vector<at::Tensor>& values) {
  if (keys.size() != values.size()) {
    throw deepmd_exception("Model returned " + std::to_string(values.size()) +
                           " outputs but expected " +
                           std::to_string(keys.size()) +
                           " (from metadata.json)");
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    output.emplace(keys[i], values[i]);
  }
}

// Temporary files and device constants belong to the backend that serves
// the archive.
class ModelPackage {
 private:
  using Loader = torch::inductor::AOTIModelPackageLoader;
  const std::string path_;
  ArchiveReader archive_;
  torch::Device device_{torch::kCPU};

 public:
  const JsonValue metadata;
  const ProgramMetadata program;

  ModelPackage(const std::string& model, int rank)
      : path_(model),
        archive_(path_),
        metadata(read_metadata(archive_)),
        program(metadata) {
    // AOTInductor resolves custom operators when loading the program.
    load_op_library();
    if (package_runs_on_cuda(model)) {
      const int count = static_cast<int>(torch::cuda::device_count());
      const int index = rank % count;
#if defined(DEEPMD_USE_CUDA) || defined(DEEPMD_USE_ROCM)
      DPErrcheck(DPSetDevice(index));
#endif
      device_ = torch::Device(torch::kCUDA, index);
      std::cout << "load model from: " << model << " to gpu " << index
                << std::endl;
    } else {
      std::cout << "load model from: " << model << " to cpu" << std::endl;
    }
  }

  const torch::Device& device() const { return device_; }

  // CUDA graph capture requires an event-free runner. Its owner serializes
  // all evaluations of the program, including replays.
  std::unique_ptr<Loader> load_program(bool single_threaded) const {
    auto loader = std::make_unique<Loader>(path_, "model", single_threaded, 1,
                                           device_.index());
    configure_threads();
    return loader;
  }

  template <class Backend>
  void load(Backend& model, bool single_threaded) const {
    const auto kind = metadata.at("output_kind").get<std::string>();
    if (kind != "ener") {
      throw deepmd_exception("Expected an energy model, got output_kind '" +
                             kind + "'.");
    }
    model.gpu_enabled = device_.is_cuda();
    model.gpu_id = device_.is_cuda() ? device_.index() : 0;
    model.rcut = program.rcut;
    model.type_map = metadata.at("type_map").get<std::vector<std::string>>();
    model.ntypes = program.ntypes;
    model.output_keys =
        metadata.at("output_keys").get<std::vector<std::string>>();
    model.citation_keys_ =
        metadata.value("citation_keys", std::vector<std::string>{});
    model.dfparam = read_width(metadata, "dim_fparam");
    model.daparam = read_width(metadata, "dim_aparam");
    model.dchgspin = program.dim_chg_spin;
    model.has_default_fparam_ = read_flag(metadata, "has_default_fparam");
    model.default_fparam_.clear();
    if (model.has_default_fparam_) {
      model.default_fparam_ =
          metadata.at("default_fparam").get<std::vector<double>>();
      if (model.default_fparam_.size() !=
          static_cast<std::size_t>(model.dfparam)) {
        throw deepmd_exception(
            "default_fparam length does not match dim_fparam.");
      }
    }

    model.loader = load_program(single_threaded);
  }

  template <class Backend>
  void load_spin(Backend& model) const {
    model.ntypes_spin = read_width(metadata, "ntypes_spin");
    model.use_spin_ = metadata.at("use_spin").get<std::vector<bool>>();
  }

  // The separate communication program serves multi-rank inference only.
  // A failed extraction leaves the independent single-rank program available.
  template <class Backend>
  void load_comm(Backend& model) {
    if (program.has_comm_artifact) {
      try {
        auto file =
            std::make_unique<TempFile>(archive_, "forward_lower_with_comm.pt2");
        model.with_comm_loader = std::make_unique<Loader>(
            file->path(), "model", false, 1, device_.index());
        model.with_comm_tempfile_ = std::move(file);
      } catch (const std::exception& error) {
        std::cerr << "Failed to load with-comm artifact (" << error.what()
                  << "); single-rank inference will still work, but multi-rank "
                     "LAMMPS dispatch will throw."
                  << std::endl;
      }
    }
  }

  template <class Backend>
  void load_condition(Backend& model, int width) const {
    model.default_chg_spin_ = read_default_chg_spin(metadata, width);
    model.chg_spin_table_ranges_ = read_chg_spin_table_ranges(metadata, width);
    check_charge_spin_domain(model.default_chg_spin_,
                             model.chg_spin_table_ranges_);
  }

  // Virtual sites occupy a second type block. Device and host assembly use
  // the same table, with a final sentinel row and column for padding.
  std::vector<int> load_pair_exclusions(at::Tensor& table) const {
    const auto pairs = metadata.value("pair_exclude_types",
                                      std::vector<std::pair<int, int>>{});
    const int blocks = program.spin_scheme == SpinScheme::Virtual ? 2 : 1;
    auto host = buildPairExcludeTable(blocks * program.ntypes, pairs);
    if (!host.empty()) {
      table = torch::tensor(host, torch::kInt32).to(device_);
    }
    return host;
  }

  template <class Backend>
  void load_graph(Backend& model) {
    model.pair_exclude_host_ = load_pair_exclusions(model.pair_exclude_table_);

    const bool canonical = program.kind == kCanonicalLowerKind;
    model.graph_edge_fp32_ = program.edge_fp32;
    model.graph_main_halo_ = program.main_halo;
    model.canonical_requires_source_csr_ = canonical && program.source_csr;
    model.canonical_requires_reciprocal_ = program.reciprocal;
    if (canonical && device_.is_cuda() &&
        metadata.contains("canonical_checkpoint")) {
      model.planner_ = std::make_unique<CanonicalPlanner>(
          archive_, metadata.at("canonical_checkpoint"));
    }
    model.global_count_ = read_global_atom_count(metadata, device_);

    // A folded condition updates the snapshot's constants. Its width is
    // independent of the compiled program's explicit conditioning slot.
    model.charge_state_fold_ = ChargeStateFold::load(
        archive_, metadata, model.gpu_enabled, model.gpu_id);
    model.settable_chgspin = model.dchgspin;
    if (model.charge_state_fold_) {
      const auto width = metadata.contains("default_chg_spin")
                             ? metadata.at("default_chg_spin").size()
                             : 0;
      if (!width) {
        throw deepmd_exception(
            "the archive ships a charge-state fold but names no "
            "default_chg_spin, so the width of a charge state is unknown");
      }
      model.settable_chgspin = static_cast<int>(width);
    }
    load_condition(model, model.settable_chgspin);
    if (canonical && model.dchgspin) {
      model.canonical_charge_spin_ = make_chg_spin_tensor(
          model.default_chg_spin_, model.dchgspin, device_);
    }
  }

  template <class Backend>
  static void set_condition(Backend& model,
                            const std::vector<double>& condition) {
    validate_condition(condition, model.settable_chgspin,
                       model.chg_spin_table_ranges_);
    const std::lock_guard<std::recursive_mutex> lock(model.evaluation_mutex_);
    // Prepare the host state before writing constants. The final swap cannot
    // fail after installing the condition on the device.
    std::vector<double> next(condition);
    if (model.canonical_execution_) {
      model.canonical_execution_->invalidate();
    }
    // The runner and captured graphs can read these buffers on any caller
    // stream. A blocking CPU copy publishes an explicit condition. A fold
    // enqueues device work and needs a second completion boundary.
    if (model.gpu_enabled &&
        (model.charge_state_fold_ || model.canonical_charge_spin_.defined())) {
      synchronize_device(model.gpu_id);
    }
    if (model.charge_state_fold_) {
      const auto device = model.gpu_enabled
                              ? torch::Device(torch::kCUDA, model.gpu_id)
                              : torch::Device(torch::kCPU);
      model.charge_state_fold_->apply(condition, device, *model.loader);
      if (model.gpu_enabled) {
        synchronize_device(model.gpu_id);
      }
    }
    if (model.canonical_charge_spin_.defined()) {
      model.canonical_charge_spin_.copy_(
          make_chg_spin_tensor(condition, model.dchgspin, torch::kCPU));
    }
    ++model.condition_generation_;
    model.default_chg_spin_.swap(next);
  }

  static void validate_condition(
      const std::vector<double>& condition,
      int width,
      const std::vector<std::pair<double, double>>& ranges) {
    if (!width) {
      throw deepmd_exception(
          "this model was not frozen with a charge/spin condition");
    }
    if (static_cast<int>(condition.size()) != width) {
      throw deepmd_exception("the charge/spin condition carries " +
                             std::to_string(condition.size()) +
                             " values but the model expects " +
                             std::to_string(width));
    }
    check_charge_spin_domain(condition, ranges);
  }

 private:
  static void configure_threads() {
    int intra, inter;
    get_env_nthreads(intra, inter);
    if (inter &&
        static_cast<std::size_t>(inter) != at::get_num_interop_threads()) {
      try {
        at::set_num_interop_threads(inter);
      } catch (const c10::Error& error) {
        // PyTorch disallows changing the pool after parallel work starts.
        std::cerr << "WARNING: " << error.what() << std::endl;
      }
    }
    if (intra) {
      at::set_num_threads(intra);
    }
  }
};

}  // namespace deepmd::ptexpt
