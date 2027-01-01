// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/program/binding.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/tempfile.h>
#include <torch/version.h>

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>

#include "dpa4c/frames.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <json.hpp>

#include "runtime/validation/error.h"

namespace deepmd::runtime {
namespace {

using Json = nlohmann::json;
using Loader = torch::inductor::AOTIModelPackageLoader;

// AOTInductor accepts paths. Only the selected member is extracted, and the
// reader stays pinned across replacement of the original archive path.
struct StagedProgram {
  c10::TempDir directory = c10::make_tempdir("deepmd-");
  std::string path =
      (std::filesystem::path(directory.name) / "program.pt2").string();

  ~StagedProgram() { std::remove(path.c_str()); }
};

struct CompiledProgram {
  StagedProgram file;
  std::unique_ptr<Loader> runner;
};

std::vector<std::string> output_names(const DP_EntryInfo& entry) {
  std::vector<std::string> expected;
  for (size_t i = 0; i < entry.output_count; ++i) {
    expected.emplace_back(entry.outputs[i].name);
  }
  for (size_t i = 0; i < entry.output_count; ++i) {
    if (entry.outputs[i].validity) {
      expected.emplace_back(entry.outputs[i].validity);
    }
  }
  for (size_t i = 0; i < entry.output_count; ++i) {
    if (entry.outputs[i].contributors) {
      expected.emplace_back(entry.outputs[i].contributors);
    }
  }
  return expected;
}

void check_signature(Loader& runner, const DP_EntryInfo& entry) {
  std::vector<std::string> names;
  for (size_t i = 0; i < entry.input_count; ++i) {
    if (!entry.inputs[i].fixed_values) {
      names.emplace_back(entry.inputs[i].name);
    }
  }
  const auto metadata = runner.get_metadata();
  const auto signature = metadata.find("DEEPMD_INPUT_NAMES");
  verify(signature != metadata.end() &&
             Json::parse(signature->second, nullptr, false) == names,
         "AOTInductor input names disagree with the entry.");
  const auto spec = runner.get_call_spec();
  const auto inputs = Json::parse(spec.at(0)).at(1).at("children_spec");
  const auto outputs = Json::parse(spec.at(1)).at(1);
  const auto& args = inputs.at(0).at("children_spec");
  const auto leaf = [](const Json& item) {
    return item.at("type").is_null() && item.at("children_spec").empty();
  };
  verify(inputs.size() == 2 && args.size() == names.size() &&
             std::all_of(args.begin(), args.end(), leaf) &&
             inputs.at(1).at("children_spec").empty(),
         "AOTInductor input count disagrees with the entry.");
  const auto keys = Json::parse(outputs.at("context").get<std::string>());
  const auto expected = output_names(entry);
  const auto& values = outputs.at("children_spec");
  verify(values.size() == expected.size() && keys == expected &&
             std::all_of(values.begin(), values.end(), leaf),
         "AOTInductor outputs disagree with the entry.");
}

}  // namespace

const DP_EntryInfo& select_entry(const DP_ProgramInfo& info,
                                 const char* id,
                                 DP_Device device) {
  const auto* end = info.entries + info.entry_count;
  const auto* entry = std::find_if(info.entries, end, [id](const auto& item) {
    return std::strcmp(id, item.entry_id) == 0;
  });
  if (entry == end) {
    throw Failure(DP_UNSUPPORTED,
                  std::string("Unknown deployment entry: ") + id);
  }
  if (entry->device_kind != device.kind) {
    throw Failure(DP_UNSUPPORTED,
                  std::string("Unsupported device for entry: ") + id);
  }
  return *entry;
}

Runner bind(const DP_Program& program,
            const DP_EntryInfo& entry,
            int device_index) {
  const auto& limits = program.limits(entry);
  if (entry.layout == DP_DOMAIN &&
      (limits.min_atoms || limits.max_atoms < INT64_MAX)) {
    throw Failure(DP_UNSUPPORTED,
                  "Molecular frame limits require complete frames.");
  }
  const auto& source = program.source(entry);
  if (source.torch_version != TORCH_VERSION) {
    throw Failure(DP_UNSUPPORTED,
                  std::string(entry.entry_id) + " requires PyTorch " +
                      source.torch_version + ", loaded " TORCH_VERSION ".");
  }
  const auto key = entry.device_kind == DP_CPU ? c10::DispatchKey::CPU
                                               : c10::DispatchKey::CUDA;
  auto lookup = [key](const std::string& operation) {
    const auto name = "deepmd::" + operation;
    auto handle = c10::Dispatcher::singleton().findSchema({name, ""});
    if (!handle || !handle->hasKernelForDispatchKey(key)) {
      throw Failure(DP_UNSUPPORTED, "Missing installed operator " + name);
    }
    return *handle;
  };
  Runner runner;
  if (!source.operation.empty()) {
    auto op = lookup(source.operation)
                  .typed<Tensors(const Tensors&, const Tensors&,
                                 const std::vector<std::string>&)>();
    auto state = program.constants(entry, device_index);
#ifdef DEEPMD_TORCH_HAS_CUDA
    // Candidate kernels resolve live lengths on device. Whole-frame search
    // can require a host decision before allocating edge arrays.
    if (entry.layout == DP_CANDIDATES && source.operation == "dpa4c_frames") {
      runner.replayable = true;
      if (entry.boundary == DP_PERIODIC) {
        runner.prepare_cell = deepmd_dpa4c::prepare_cell(state);
      }
    }
#endif
    runner.installed = [op, key, state = std::move(state),
                        names = output_names(entry)](const Tensors& arguments) {
      return op.redispatch(c10::DispatchKeySet(key), arguments, state, names);
    };
    return runner;
  }
  for (const auto& dependency : source.dependencies) {
    lookup(dependency);
  }
  const auto& record = source.program;
  auto compiled = std::make_shared<CompiledProgram>();
  program.extract(record, compiled->file.path);
  compiled->runner = std::make_unique<Loader>(compiled->file.path, "model",
                                              true, 1, device_index);
  const auto metadata = compiled->runner->get_metadata();
  const auto target_device = entry.device_kind == DP_CPU ? "cpu" : "cuda";
  verify(metadata.at("AOTI_DEVICE_KEY") == target_device,
         "Unexpected AOTInductor device for " + record);
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (entry.device_kind == DP_CUDA) {
    const auto* properties = at::cuda::getDeviceProperties(device_index);
    const auto target =
        std::to_string(10 * properties->major + properties->minor);
    if (metadata.at("AOTI_COMPUTE_CAPABILITY") != target) {
      throw Failure(DP_UNSUPPORTED,
                    record + " does not target CUDA capability " + target);
    }
  }
#endif
  check_signature(*compiled->runner, entry);
  runner.compiled = std::shared_ptr<Loader>(compiled, compiled->runner.get());
  return runner;
}

}  // namespace deepmd::runtime
