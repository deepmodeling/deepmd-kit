// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/record_function.h>
#include <c10/util/ScopeExit.h>

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "graph/assembly.h"

namespace deepmd_test {

// Use the same extended coordinates in both layouts. Only source ownership
// changes when a complete domain folds periodic images onto their owners.
inline deepmd::runtime::CanonicalGraphTensorPack canonical_graph(
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<double>& coord,
    const std::vector<int>& types,
    const std::vector<int>& owners,
    int owned,
    double cutoff,
    bool fold,
    const torch::Device& device) {
  const int total = static_cast<int>(types.size());
  const int count = fold ? owned : total;
  auto skin = deepmd::runtime::build_skin_topology(
      neighbors, std::vector<std::int64_t>(owners.begin(), owners.end()), owned,
      total, fold);
  const auto [index, images] =
      deepmd::runtime::upload_skin_topology(skin, device);
  const auto integer = torch::dtype(torch::kInt64).device(device);
  const auto xyz = torch::tensor(coord, torch::kFloat64).view({total, 3});
  return deepmd::runtime::assemble_canonical_graph(
      index, images, xyz.to(device),
      torch::tensor(types, integer).narrow(0, 0, count),
      torch::full({1}, count, integer), torch::full({1}, owned, integer), {}, 0,
      cutoff, true);
}

// Delay one caller stream long enough for work submitted to an unrelated
// stream to overtake the producer.
inline constexpr std::int64_t kHoldCycles = std::int64_t{1} << 27;

inline std::vector<double> host_vector(const torch::Tensor& tensor) {
  const auto values = tensor.cpu().contiguous();
  return {values.data_ptr<double>(),
          values.data_ptr<double>() + values.numel()};
}

struct GraphEvents {
  int replays = 0;
  std::int64_t launch_rows = 0;
};

// Observe only this submission on the calling thread. A capture that runs
// its graph immediately and a subsequent reuse each emit one replay event.
template <typename Submit>
GraphEvents observe_graph(Submit submit) {
  static thread_local GraphEvents events;
  events = {};
  const auto handle = at::addThreadLocalCallback(
      at::RecordFunctionCallback([](const at::RecordFunction& event)
                                     -> std::unique_ptr<at::ObserverContext> {
        const std::string_view name(event.name());
        if (name == "deepmd::canonical_graph_replay") {
          ++events.replays;
        } else if (name == "deepmd::canonical_local_run") {
          events.launch_rows += event.inputs()[0].toInt();
        }
        return nullptr;
      })
          .needsInputs(true)
          .scopes({at::RecordScope::USER_SCOPE}));
  const auto cleanup =
      c10::make_scope_exit([&] { at::removeCallback(handle); });
  submit();
  return events;
}

}  // namespace deepmd_test
