// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/core/DeviceGuard.h>

#include <numeric>

#include "TensorBackend.h"
#include "modelPTExpt.h"
#include "rankedPTExpt.h"

namespace deepmd::ptexpt {
namespace {

// The lower returns site-major responses. Each component of a global
// tensor occupies a contiguous block of sites in the native interface.
template <typename T>
void copy_response(std::vector<T>& output,
                   const at::Tensor& field,
                   const FrameOutputs::Rows& rows,
                   int count,
                   int components,
                   int width) {
  if (field.sizes() != at::IntArrayRef({count, components, width})) {
    throw deepmd_exception("Invalid component-wise tensor derivative shape.");
  }
  const auto values = field.transpose(0, 1);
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
    const auto kind = metadata.at("output_kind").get<std::string>();
    if (kind != "dipole" && kind != "polar") {
      throw deepmd_exception(
          "DeepTensor expects a dipole or polar model, got " + kind + ".");
    }
    if (program_.kind != "graph" || program_.spin_scheme != SpinScheme::None ||
        program_.molecular || program_.main_halo || program_.dim_chg_spin ||
        metadata.contains("topologies") || read_width(metadata, "dim_fparam") ||
        read_width(metadata, "dim_aparam")) {
      throw deepmd_exception(
          "DeepTensor requires an unconditioned atomic neighbor graph.");
    }
    cutoff = program_.rcut;
    width = kind == "dipole" ? 3 : 9;
    const auto names = metadata.at("type_map").get<std::vector<std::string>>();
    if (names.size() != static_cast<std::size_t>(program_.ntypes)) {
      throw deepmd_exception(
          "Tensor model type_map length differs from ntypes.");
    }
    for (const auto& name : names) {
      if (!type_map.empty()) {
        type_map += " ";
      }
      type_map += name;
    }
    // The fitting mask selects labels, while the SDK preserves every site.
    types.resize(program_.ntypes);
    std::iota(types.begin(), types.end(), 0);
    const auto keys =
        metadata.at("output_keys").get<std::vector<std::string>>();
    output_count_ = keys.size();
    const auto slot = [&](const std::string& key) -> std::size_t {
      return std::find(keys.begin(), keys.end(), key) - keys.begin();
    };
    atomic_ = slot(kind);
    global_ = slot("global_" + kind);
    force_ = slot("force");
    virial_ = slot("virial");
    atom_virial_ = slot("atom_virial");
    if (atomic_ == output_count_ || global_ == output_count_) {
      throw deepmd_exception("Missing atomic or global " + kind + " output.");
    }
    host_exclusions_ = package.load_pair_exclusions(exclusions_);
    loader_ = package.load_program(/*single_threaded=*/false);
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
    if ((output.force && force_ == output_count_) ||
        (output.virial && virial_ == output_count_) ||
        (output.atom_virial && atom_virial_ == output_count_)) {
      throw deepmd_exception(
          "The tensor model does not provide the requested derivatives.");
    }
    const c10::DeviceGuard guard(device_);
    const RankedGraph ranked{program_, exclusions_};
    const HostGraph full{host_exclusions_, program_.ntypes, cutoff,
                         program_.edge_fp32, program_.source_csr};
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
        run(ranked.standalone(frame, xyz, device_), output, rows, frame.owned);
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
    auto inputs = graph_inputs(graph, {}, {}, {}, {});
    const auto values = loader_->run(inputs);
    if (values.size() != output_count_) {
      throw deepmd_exception("Tensor outputs differ from the .pt2 metadata.");
    }
    const int count = graph.atype.size(0);
    if (out.global) {
      check_frame_size("global tensor", values[global_].numel(), width);
      FrameOutputs::copy_field(*out.global, values[global_]);
    }
    if (out.atomic) {
      const auto local = values[atomic_].narrow(0, 0, owned);
      check_frame_size("atomic tensor", local.numel(),
                       static_cast<std::size_t>(owned) * width);
      if (width == 3) {
        FrameOutputs::copy_rows<3>(rows, *out.atomic, local);
      } else {
        FrameOutputs::copy_rows<9>(rows, *out.atomic, local);
      }
    }
    if (out.force) {
      copy_response(*out.force, values[force_], rows, count, width, 3);
    }
    if (out.virial) {
      check_frame_size("virial", values[virial_].numel(), width * 9);
      FrameOutputs::copy_field(*out.virial, values[virial_]);
    }
    if (out.atom_virial) {
      copy_response(*out.atom_virial, values[atom_virial_], rows, count, width,
                    9);
    }
  }

  ProgramMetadata program_;
  torch::Device device_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
  std::vector<int> host_exclusions_;
  at::Tensor exclusions_;
  std::size_t output_count_, atomic_, global_, force_, virial_, atom_virial_;
};

}  // namespace

std::shared_ptr<DeepTensorBackend> load_tensor(ModelPackage& package) {
  return std::make_shared<TensorModel>(package);
}
}  // namespace deepmd::ptexpt
