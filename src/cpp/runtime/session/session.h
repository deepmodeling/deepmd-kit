// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "runtime/session/result.h"

namespace deepmd::runtime {
class Replay;
}

struct DP_Session {
  DP_Program program;
  const DP_EntryInfo& entry;
  c10::Device device;
  int64_t source_types;
  // Each declared default or fixed condition lives on the session device.
  std::vector<at::Tensor> condition_defaults;
  deepmd::runtime::Runner runner;
  std::shared_ptr<c10::Event> produced;
  std::shared_ptr<deepmd::runtime::Readers> readers;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::unique_ptr<deepmd::runtime::Replay> replay;
#endif

  ~DP_Session();

  DP_Session(const DP_Program& source,
             const DP_EntryInfo& selected,
             DP_Device target);
  void close();

  std::vector<at::Tensor> run(const std::vector<at::Tensor>& arguments,
                              void* stream) const;

  std::unique_ptr<DP_Result> submit(const DP_Call& call);

 private:
  std::unique_ptr<DP_Result> evaluate(const DP_Call& call, void* stream);
};
