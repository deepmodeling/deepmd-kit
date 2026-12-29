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
void translate_error(Evaluate&& evaluate) {
  try {
    evaluate();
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

inline void append_conditions(std::vector<at::Tensor>& inputs,
                              const at::Tensor& frame,
                              const at::Tensor& atomic,
                              const at::Tensor& condition) {
  if (frame.defined()) {
    inputs.push_back(frame);
  }
  if (atomic.defined()) {
    inputs.push_back(atomic);
  }
  if (condition.defined()) {
    inputs.push_back(condition);
  }
}

// A spin simulation can use swaps on a single rank. Only nprocs selects
// the communication program. A folded graph or a single-rank message-passing
// model needs an owner for each image.
inline bool use_communication(const InputNlist& list,
                              int ghosts,
                              bool message_passing,
                              bool graph,
                              bool has_program,
                              bool loaded) {
  if (list.nprocs <= 1) {
    if ((graph || message_passing) && ghosts > 0 && !list.mapping) {
      throw deepmd_exception(
          "Single-rank inference with ghosts requires 'atom_modify map yes' "
          "or an explicit InputNlist.mapping to resolve their local owners.");
    }
    return false;
  }
  if (has_program && !loaded) {
    throw deepmd_exception(
        "Multi-rank inference requires the with-comm artifact, but it failed "
        "to load at init time.");
  }
  // A rank without ghosts can still own atoms needed by another rank.
  if (message_passing && !has_program) {
    throw deepmd_exception(
        "Multi-rank message-passing inference requires a with-comm artifact. "
        "Export the model with use_loc_mapping=False and communication "
        "enabled.");
  }
  if (has_program && !list.world) {
    throw deepmd_exception(
        "Multi-rank feature exchange requires InputNlist::world.");
  }
  return has_program;
}

inline void check_atomic_virial(bool requested, bool available) {
  if (requested && !available) {
    throw deepmd_exception(
        "Atomic virial was requested but the .pt2 model was exported without "
        "it (do_atomic_virial=False). Regenerate with "
        "dp convert-backend --atomic-virial INPUT.pth OUTPUT.pt2");
  }
}

// A dense program reads extended rows, including the spin of each image in
// the virtual-spin scheme. Virtual sites apply exclusions after selection.
inline std::vector<at::Tensor> run_dense(
    torch::inductor::AOTIModelPackageLoader& program,
    const at::Tensor& coord,
    const at::Tensor& types,
    const at::Tensor& spin,
    const at::Tensor& neighbors,
    const at::Tensor& mapping,
    const at::Tensor& keep_table,
    int ntypes,
    const at::Tensor& fparam,
    const at::Tensor& aparam,
    const at::Tensor& condition,
    const std::vector<at::Tensor>& comm = {}) {
  const auto atype = types.unsqueeze(0);
  std::vector<at::Tensor> inputs;
  inputs.reserve(8 + comm.size());
  inputs.push_back(coord.unsqueeze(0));
  inputs.push_back(atype);
  if (spin.defined()) {
    inputs.push_back(spin.unsqueeze(0));
  }
  inputs.push_back(
      applyPairExclusionNlist(neighbors, atype, keep_table, ntypes));
  inputs.push_back(mapping);
  // The dense program carries an explicit frame axis on atomic fields.
  const auto atomic = aparam.defined() ? aparam.unsqueeze(0) : aparam;
  append_conditions(inputs, fparam, atomic, condition);
  inputs.insert(inputs.end(), comm.begin(), comm.end());
  return program.run(inputs);
}

// The owned count used by the node mask resides on the model device. The
// communication program also receives a host count for its MPI control flow.
inline std::vector<at::Tensor> graph_inputs(const GraphTensorPack& graph,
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
  inputs.push_back(graph.destination_order);
  inputs.push_back(graph.destination_row_ptr);
  inputs.push_back(graph.source_order);
  inputs.push_back(graph.source_row_ptr);
  if (spin.defined()) {
    inputs.push_back(spin);
  }
  append_conditions(inputs, fparam, aparam, condition);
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

// Archive properties shared by dense and graph programs. Temporary
// files and device constants belong to the backend that serves the archive.
class ModelPackage {
 private:
  using Loader = torch::inductor::AOTIModelPackageLoader;
  const std::string path_;
  ArchiveReader archive_;
  torch::Device device_{torch::kCPU};

 public:
  const JsonValue metadata;
  const ProgramMetadata program;

  ModelPackage(const std::string& model,
               int rank,
               const std::string& file_content)
      : path_(file_path(model, file_content)),
        archive_(path_),
        metadata(read_metadata(archive_)),
        program(metadata) {
    // AOTInductor resolves custom operators when loading the program.
    load_op_library(DPBackend::PyTorchExportable);
    if (package_runs_on_cuda(model)) {
      const int count = static_cast<int>(torch::cuda::device_count());
      const int index = rank % count;
#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
      DPErrcheck(DPSetDevice(index));
#endif
      device_ = torch::Device(torch::kCUDA, index);
      std::cout << "load model from: " << model << " to gpu " << index
                << std::endl;
    } else {
      std::cout << "load model from: " << model << " to cpu" << std::endl;
    }
  }

  template <class Backend>
  std::unique_ptr<Backend> make_spin_backend() {
    auto model = std::make_unique<Backend>();
    model->load_package(*this);
    return model;
  }

  template <class Backend>
  void load(Backend& model, bool single_threaded) const {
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

    // Only backends that serialize evaluations can use the event-free
    // single-threaded runner required by CUDA graph capture.
    model.loader = std::make_unique<Loader>(path_, "model", single_threaded, 1,
                                            device_.index());
    configure_threads();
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
    model.aparam_nall = false;
    model.do_atomic_virial = program.do_atomic_virial;
    model.nnei = program.nnei;
    model.has_message_passing_ = program.has_message_passing;
    model.has_comm_artifact_ = program.has_comm_artifact;
    if (model.has_comm_artifact_) {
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
    assert(model.inited);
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
  static std::string file_path(const std::string& model,
                               const std::string& file_content) {
    if (!file_content.empty()) {
      throw deepmd_exception(
          "In-memory file_content loading is not supported for .pt2 models. "
          "Please provide a file path instead.");
    }
    return model;
  }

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
