// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/core/DeviceGuard.h>
#include <c10/util/SmallVector.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "TensorBackend.h"
#include "graph/ranked.h"
#include "host/batch.h"
#include "host/frame.h"
#include "session/aoti.h"
#include "session/package.h"

namespace deepmd::runtime {
namespace {

struct TensorOutputSlots {
  std::size_t count = 0;
  std::size_t atomic = 0;
  std::size_t global = 0;
  std::size_t force = 0;
  std::size_t virial = 0;
  std::size_t atom_virial = 0;
  std::vector<int> shape;
  int width = 0;
};

// Fitting metadata declares the tensor axes and its derivatives. The exported
// program determines the order of the corresponding tensors in the result.
TensorOutputSlots bind_tensor_outputs(const ModelPackage& package,
                                      const std::string& kind,
                                      bool atomic_virial) {
  const JsonValue* readout = nullptr;
  for (const auto& field : package.metadata.at("fitting_output_defs")) {
    if (read_flag(field, "reducible")) {
      if (readout) {
        throw deepmd_exception("DeepTensor requires one reduced tensor.");
      }
      readout = &field;
    }
  }
  if (!readout || !read_flag(*readout, "atomic") ||
      read_flag(*readout, "query") || read_flag(*readout, "magnetic") ||
      read_flag(*readout, "intensive") || read_flag(*readout, "r_hessian")) {
    throw deepmd_exception("DeepTensor requires an additive atomic tensor.");
  }
  TensorOutputSlots slots;
  const auto& axes = readout->at("shape");
  const int rank = kind == "dipole" ? 1 : 2;
  if (!axes.is_array() || axes.size() != static_cast<std::size_t>(rank) ||
      !std::all_of(axes.begin(), axes.end(), [](const JsonValue& axis) {
        return axis.is_number_integer() && axis == 3;
      })) {
    throw deepmd_exception("Invalid component axes for " + kind + ".");
  }
  slots.shape.assign(rank, 3);
  slots.width = rank == 1 ? 3 : 9;

  const auto& keys = package.output_keys;
  slots.count = keys.size();
  const bool virial = read_flag(*readout, "c_differentiable");
  slots.atomic = output_slot(keys, kind);
  slots.global = output_slot(keys, "global_" + kind);
  slots.force =
      output_slot(keys, "force", read_flag(*readout, "r_differentiable"));
  slots.virial = output_slot(keys, "virial", virial);
  slots.atom_virial = output_slot(keys, "atom_virial", virial && atomic_virial);
  return slots;
}

void check_tensor_shape(const char* name,
                        const at::Tensor& field,
                        int leading,
                        const std::vector<int>& component_shape,
                        int trailing = 0) {
  c10::SmallVector<std::int64_t, 4> expected{leading};
  expected.append(component_shape.begin(), component_shape.end());
  if (trailing) {
    expected.push_back(trailing);
  }
  if (field.sizes() != at::IntArrayRef(expected)) {
    throw deepmd_exception(std::string(name) + " has shape " +
                           c10::str(field.sizes()) + ". Expected " +
                           c10::str(at::IntArrayRef(expected)) + ".");
  }
}

// The lower returns site-major responses. Each component of a global
// tensor occupies a contiguous block of sites in the native interface.
template <typename T>
void copy_response(const char* name,
                   std::vector<T>& output,
                   const at::Tensor& field,
                   const FrameOutputs::Rows& rows,
                   int count,
                   const std::vector<int>& tensor_shape,
                   int components,
                   int width) {
  check_tensor_shape(name, field, count, tensor_shape, width);
  const auto values = field.reshape({count, components, width}).transpose(0, 1);
  if (rows.size == static_cast<std::size_t>(count)) {
    FrameOutputs::copy_field(output, values);
    return;
  }
  const auto cpu =
      values.to(at::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
  const auto* data = cpu.template data_ptr<T>();
  output.assign(rows.size * components * width, T{});
  for (int k = 0; k < components; ++k) {
    for (int i = 0; i < count; ++i) {
      const auto dest = (k * rows.size + rows.indices[i]) * width;
      std::copy_n(data, width, output.data() + dest);
      data += width;
    }
  }
}

class TensorModel final : public DeepTensorBackend {
 public:
  explicit TensorModel(ModelPackage& package)
      : program_(package.program), device_(package.device()) {
    const auto& metadata = package.metadata;
    const auto kind_it = metadata.find("output_kind");
    if (kind_it == metadata.end() || !kind_it->is_string()) {
      throw deepmd_exception(
          "Expected a string 'output_kind' in .pt2 metadata.");
    }
    const auto kind = kind_it->get<std::string>();
    if (kind != "dipole" && kind != "polar") {
      throw deepmd_exception(
          "DeepTensor expects a dipole or polar model, got " + kind + ".");
    }
    if (program_.canonical || program_.spin_scheme != SpinScheme::None ||
        program_.molecular || program_.main_halo ||
        program_.charge_spin_width || program_.long_range ||
        program_.neutral_requires_count.has_value() ||
        read_width(metadata, "dim_fparam") ||
        read_width(metadata, "dim_aparam") ||
        (metadata.contains("has_grid") && read_flag(metadata, "has_grid"))) {
      throw deepmd_exception(
          "DeepTensor requires an unconditioned atomic neighbor graph.");
    }
    slots_ = bind_tensor_outputs(package, kind, program_.do_atomic_virial);
    cutoff = program_.rcut;
    width = slots_.width;
    type_map = program_.type_map;
    // The fitting mask selects labels, while the SDK preserves every site.
    types.resize(program_.ntypes);
    std::iota(types.begin(), types.end(), 0);
    pair_keep_host_ = package.load_pair_keep_table(pair_keep_table_);
    loader_ = bind_program(*package.source, kPrimaryProgram, device_, false);
  }

  void evaluate(detail::TensorOutputs<double> output,
                const TensorFrame<double>& frame) override {
    translate_error([&] { compute(output, frame); });
  }

  void evaluate(detail::TensorOutputs<float> output,
                const TensorFrame<float>& frame) override {
    translate_error([&] { compute(output, frame); });
  }

 private:
  template <typename T>
  void compute(detail::TensorOutputs<T> output, const TensorFrame<T>& input) {
    const auto require = [&](bool requested, std::size_t slot,
                             const char* name) {
      if (requested && slot == slots_.count) {
        throw deepmd_exception(
            std::string("This tensor model does not provide ") + name +
            ". Omit that output or load a model that provides it.");
      }
    };
    require(output.force, slots_.force, "force");
    require(output.virial, slots_.virial, "virial");
    require(output.atom_virial, slots_.atom_virial, "atom_virial");
    const c10::DeviceGuard guard(device_);
    const RankedGraph ranked{program_, pair_keep_table_};
    const HostGraph full{program_, pair_keep_host_, program_.source_csr};
    const auto size = input.atype.size();
    if (!input.list) {
      StandaloneFrame frame(input.coord, input.atype, input.box,
                            program_.ntypes, cutoff, program_.bounded);
      if (!frame.owned) {
        return zero(output, size);
      }
      const FrameOutputs::Rows rows{frame.mapping, size};
      if (program_.bounded) {
        const auto xyz = cartesian_tensor(frame.coord, device_);
        run(frame.ranked_graph(ranked, xyz, device_), output, rows,
            frame.owned);
      } else {
        run(frame.graph(full, device_), output, rows, frame.owned);
      }
      return;
    }

    check_frame_box(input.box.size());
    const auto& list = *input.list;
    if (program_.has_message_passing && list.nprocs > 1) {
      throw deepmd_exception(
          "DeepTensor message passing requires a single domain.");
    }
    ExternalFrame<T> frame(input.coord, input.atype, {}, input.nghost,
                           program_.ntypes, 0);
    if (!frame.owned) {
      return zero(output, size);
    }
    // Keep a separate node for each image so its coordinate response
    // reaches the caller before any folding onto the physical atom.
    const FrameOutputs::Rows rows{frame.original, size};
    auto topology = frame.skin(list, input.nghost, SourceRows::Extended);
    if (program_.bounded) {
      const auto [index, images] = ranked.upload(std::move(topology), device_);
      auto graph =
          ranked.assemble(index, images, cartesian_tensor(frame.coord, device_),
                          type_tensor(frame.types, frame.total, device_),
                          frame.total, frame.owned);
      if (program_.reads_owner) {
        graph.owner_index = frame.owner_index(list, device_);
      }
      run(graph, output, rows, frame.owned);
    } else {
      if (program_.has_message_passing && frame.ghosts) {
        throw deepmd_exception(
            "DeepTensor full-graph message passing requires a complete frame.");
      }
      const auto options = at::TensorOptions().dtype(at::kLong).device(device_);
      const auto graph = full.assemble(topology, frame.coord, frame.types,
                                       at::full({1}, frame.total, options),
                                       at::full({1}, frame.owned, options));
      run(graph, output, rows, frame.owned);
    }
  }

  template <typename T>
  void zero(detail::TensorOutputs<T> out, std::size_t size) const {
    const auto clear = [](std::vector<T>* values, std::size_t n) {
      if (values) {
        values->assign(n, T{});
      }
    };
    clear(out.global, width);
    clear(out.atomic, size * width);
    clear(out.force, size * width * 3);
    clear(out.virial, width * 9);
    clear(out.atom_virial, size * width * 9);
  }

  template <class Graph, typename T>
  void run(const Graph& graph,
           detail::TensorOutputs<T> out,
           const FrameOutputs::Rows& rows,
           int owned) {
    auto inputs = graph_inputs(graph);
    const auto values = loader_->run(inputs);
    if (values.size() != slots_.count) {
      throw deepmd_exception("Tensor outputs differ from the .pt2 metadata.");
    }
    const int count = graph.atype.size(0);
    if (out.global) {
      check_tensor_shape("global tensor", values[slots_.global], 1,
                         slots_.shape);
      FrameOutputs::copy_field(*out.global, values[slots_.global]);
    }
    if (out.atomic) {
      check_tensor_shape("atomic tensor", values[slots_.atomic], count,
                         slots_.shape);
      const auto local = values[slots_.atomic].narrow(0, 0, owned);
      if (width == 3) {
        FrameOutputs::copy_rows<3>("atomic tensor", rows, *out.atomic, local,
                                   owned);
      } else {
        FrameOutputs::copy_rows<9>("atomic tensor", rows, *out.atomic, local,
                                   owned);
      }
    }
    if (out.force) {
      copy_response("force", *out.force, values[slots_.force], rows, count,
                    slots_.shape, width, 3);
    }
    if (out.virial) {
      check_tensor_shape("virial", values[slots_.virial], 1, slots_.shape, 9);
      FrameOutputs::copy_field(*out.virial, values[slots_.virial]);
    }
    if (out.atom_virial) {
      copy_response("atom_virial", *out.atom_virial, values[slots_.atom_virial],
                    rows, count, slots_.shape, width, 9);
    }
  }

  const ProgramMetadata program_;
  torch::Device device_;
  std::unique_ptr<Program> loader_;
  std::vector<int> pair_keep_host_;
  at::Tensor pair_keep_table_;
  TensorOutputSlots slots_;
};

}  // namespace

std::shared_ptr<DeepTensorBackend> load_tensor(ModelPackage& package) {
  return std::make_shared<TensorModel>(package);
}
}  // namespace deepmd::runtime
