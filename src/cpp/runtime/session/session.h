// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Event.h>

#include <vector>

#include "runtime/program/program.h"

namespace deepmd::runtime {
struct Streams;
}

struct DP_Result {
  struct Output {
    DP_Quantity definition;
    at::Tensor values;
    at::Tensor valid;
    DP_View valid_view{};
    at::Tensor contributors;
    DP_View contributor_view{};
  };

  DP_Program program;
  std::vector<Output> outputs;
  std::shared_ptr<c10::Event> produced;
  std::weak_ptr<deepmd::runtime::Streams> streams;

  void wait(const DP_Stream* stream) const;
  static void release(DP_Result* result, const DP_Stream* stream);

  DP_OutputView get_output(const char* name) const;
};

struct DP_Session {
  DP_Program program;
  const DP_EntryInfo& entry;
  c10::Device device;
  // Each declared default or fixed condition lives on the session device.
  std::vector<at::Tensor> condition_defaults;
  deepmd::runtime::Runner runner;
  std::shared_ptr<deepmd::runtime::Streams> streams;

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
