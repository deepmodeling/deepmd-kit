// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <memory>

#include "program_layout.h"
#include "session/archive.h"

namespace deepmd::runtime {

using Program = torch::inductor::AOTIModelPackageLoader;

// PyTorch stores the positional argument tuple and the ordered result
// dictionary in the call specification. The charge rebuild returns a tuple.
inline void check_call_spec(const std::vector<std::string>& spec,
                            const JsonValue& metadata,
                            const std::string& key) {
  const auto& layout = metadata.at(key);
  const auto input = JsonValue::parse(spec.at(0));
  const auto& args = input.at(1).at("children_spec").at(0).at("children_spec");
  if (args.size() != layout.at("inputs").size()) {
    throw deepmd_exception("AOTInductor program input count differs from " +
                           key + ".");
  }
  const auto output = JsonValue::parse(spec.at(1));
  const auto& fields = output.at(1);
  if (fields.at("children_spec").size() != layout.at("outputs").size()) {
    throw deepmd_exception("AOTInductor program output count differs from " +
                           key + ".");
  }
  if (key != kChargeProgram.layout &&
      JsonValue::parse(fields.at("context").get_ref<const std::string&>()) !=
          metadata.at("output_keys")) {
    throw deepmd_exception(
        "AOTInductor program outputs differ from output_keys.");
  }
}

// CUDA capture requires an event-free runner. Its owner serializes all
// evaluations, including replays. Every variant executes on the same target.
inline std::unique_ptr<Program> bind_program(PackageArchive& source,
                                             const ProgramRecord& record,
                                             const c10::Device& device,
                                             bool single_threaded) {
  std::optional<PackageFile> nested;
  if (record.entry) {
    nested.emplace(source.reader, record.entry);
  }
  const auto& file = nested ? *nested : source.file;
  auto program = std::make_unique<Program>(file.path(), "model",
                                           single_threaded, 1, device.index());
  const auto target = program->get_metadata().at("AOTI_DEVICE_KEY");
  if (target != (device.is_cuda() ? "cuda" : "cpu")) {
    throw deepmd_exception(
        "The .pt2 program_layout.device does not match the compiled target " +
        target + ".");
  }
  check_call_spec(program->get_call_spec(), source.metadata, record.layout);
  return program;
}

}  // namespace deepmd::runtime
