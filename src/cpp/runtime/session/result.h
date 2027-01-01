// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Event.h>

#include <mutex>
#include <vector>

#include "runtime/program/binding.h"

struct DP_Session;

namespace deepmd::runtime {
class Readers;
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

  explicit DP_Result(const DP_Program& source) : program(source) {}

  DP_Program program;
  at::Tensor slots;
  at::Tensor points;
  DP_View slot_offsets{};
  DP_View point_offsets{};
  std::vector<Output> outputs;
  std::shared_ptr<c10::Event> produced;
  std::weak_ptr<deepmd::runtime::Readers> readers;
  // Unloading generated CUDA modules can synchronize the device. Keep
  // them loaded until the last result and its readers have finished.
  std::shared_ptr<torch::inductor::AOTIModelPackageLoader> compiled = nullptr;

  void wait(const DP_Stream* stream) const;
  static void release(DP_Result* result, const DP_Stream* stream);

  DP_OutputView get_output(const char* name) const;
};

namespace deepmd::runtime {

struct Arrays;
struct Batch;
struct Inputs;
struct Transfer;

struct Destination {
  size_t index;
  size_t mask;
  size_t contributors;
  std::optional<int64_t> axis;
  at::Tensor values;
  at::Tensor valid;
};

struct Pending {
  std::vector<Destination> targets;
  std::vector<Transfer> transfers;
  std::unique_ptr<DP_Result> result;
};

Pending destinations(const DP_Call& call,
                     const DP_Session& session,
                     const Batch& batch,
                     Arrays& arrays);

void collect(Pending& pending,
             const DP_Session& session,
             const DP_Call& call,
             const Batch& batch,
             int64_t first,
             const Inputs& inputs,
             Tensors predictions);

std::unique_ptr<DP_Result> deliver(Pending pending);

// Released results can complete in any order on independent streams.
class Readers {
 public:
  void retire(std::unique_ptr<DP_Result>& result, c10::Stream stream);
  void collect();
  void close();

 private:
  struct Lease {
    Lease(c10::Event event, std::unique_ptr<DP_Result> owner) noexcept
        : consumed(std::move(event)), result(std::move(owner)) {}
    c10::Event consumed;
    std::unique_ptr<DP_Result> result;
  };

  std::mutex mutex;
  std::vector<Lease> readers;
  bool closed = false;
};

}  // namespace deepmd::runtime
