// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <functional>

#include "runtime/program/program.h"
#include "runtime/storage/atom_slots.h"

namespace deepmd::runtime {

using Tensors = std::vector<at::Tensor>;

const DP_EntryInfo& select_entry(const DP_ProgramInfo& info,
                                 const char* id,
                                 DP_Device device);

struct Runner {
  std::function<Tensors(const Tensors&)> installed;
  bool replayable = false;
  std::shared_ptr<torch::inductor::AOTIModelPackageLoader> compiled;
  // A host-side launch decision can depend on each frame's cell values.
  std::function<bool(const at::Tensor&)> prepare_cell;

  bool captures_positions(const at::Tensor& positions) const {
    return replayable && positions.is_cuda();
  }

  Tensors compute(const Tensors& arguments, void* stream) const {
    if (compiled) {
      return compiled->run(arguments, stream);
    }
    if (!captures_positions(arguments[0])) {
      return installed(arguments);
    }
    // Capture the selection so every replay sees the current padding slots.
    auto inputs = arguments;
    inputs[0] = AtomSlots{inputs[1], true, {}}.clear_padding(inputs[0]);
    return installed(inputs);
  }
};

Runner bind(const DP_Program& program,
            const DP_EntryInfo& entry,
            int device_index);

}  // namespace deepmd::runtime
