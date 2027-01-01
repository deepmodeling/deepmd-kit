// SPDX-License-Identifier: LGPL-3.0-or-later
#include "border_plan.h"

#include <ATen/Functions.h>
#include <ATen/TensorOperators.h>
#include <c10/core/DeviceGuard.h>

#include <algorithm>
#include <limits>
#include <memory>

namespace deepmd {
namespace border {
namespace {

void delete_plan(void* plan) { delete static_cast<Plan*>(plan); }

const int* swap_at(const Tensor& swaps, int index) {
  return swaps.data_ptr<int>() + static_cast<Count>(index) * kBorderSwapColumns;
}

Count validate(const Tensor& send_nodes,
               const Tensor& swaps,
               Count node_count,
               const char* op) {
  TORCH_CHECK(swaps.device().is_cpu() && swaps.scalar_type() == at::kInt &&
                  swaps.dim() == 2 && swaps.size(1) == kBorderSwapColumns &&
                  swaps.is_contiguous() &&
                  swaps.size(0) <= std::numeric_limits<int>::max(),
              op, ": expected contiguous int32 CPU swaps of shape (nswap, ",
              static_cast<int>(kBorderSwapColumns), ")");
  TORCH_CHECK(send_nodes.dim() == 1 && send_nodes.scalar_type() == at::kInt &&
                  send_nodes.is_contiguous(),
              op, ": the border send list must be a contiguous int32 vector");
  TORCH_CHECK(node_count >= 0 && node_count <= std::numeric_limits<int>::max(),
              op, ": invalid node count for int32 indexing: ", node_count);
  const Count owned =
      swaps.size(0) == 0 ? node_count : swap_at(swaps, 0)[kBorderFirstReceive];
  Count next = owned;
  Count sent = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const int* row = swap_at(swaps, s);
    TORCH_CHECK(row[kBorderSendCount] >= 0 && row[kBorderReceiveCount] >= 0, op,
                ": swap ", s, " has a negative row count");
    TORCH_CHECK(row[kBorderSendCount] == row[kBorderReceiveCount], op,
                ": self swap ", s, " sends ", row[kBorderSendCount],
                " rows but receives ", row[kBorderReceiveCount]);
    TORCH_CHECK(!row[kBorderSendCount] ||
                    (row[kBorderSendRank] == 0 && row[kBorderReceiveRank] == 0),
                op, ": invalid partners of swap ", s, " for local exchange");
    TORCH_CHECK(row[kBorderFirstReceive] == next, op, ": swap ", s,
                " must receive starting at row ", next, ", got ",
                row[kBorderFirstReceive]);
    next += row[kBorderReceiveCount];
    sent += row[kBorderSendCount];
  }
  TORCH_CHECK(owned >= 0 && next == node_count, op,
              ": border swaps fill rows [", owned, ", ", next, ") of ",
              node_count, " rows");
  TORCH_CHECK(send_nodes.numel() >= sent, op, ": expected ", sent,
              " send indices, got ", send_nodes.numel());
  return owned;
}

void check_local(const Tensor& communicator, const char* op) {
  TORCH_CHECK(communicator.device().is_cpu() &&
                  communicator.scalar_type() == at::kLong &&
                  communicator.numel() == 1,
              op, ": expected a single int64 CPU communicator slot");
  TORCH_CHECK(*communicator.data_ptr<Count>() == 0, op,
              ": expected a zero communicator for local exchange");
}

// A requested image may itself read another image. Visiting swaps in reverse
// order propagates demand through every intermediate row before compaction.
void prune(Plan& plan, const Tensor& required) {
  TORCH_CHECK(required.numel() == plan.nodes &&
                  required.scalar_type() == at::kInt &&
                  required.is_contiguous(),
              "prepare_border_exchange: expected an int32 node mask of ",
              plan.nodes, " entries");
  const auto mask = required.cpu();
  const auto* data = mask.data_ptr<int>();
  std::vector<unsigned char> needed(plan.nodes);
  for (Count i = plan.owned; i < plan.nodes; ++i) {
    needed[i] = data[i] != 0;
  }
  for (auto it = plan.swaps.rbegin(); it != plan.swaps.rend(); ++it) {
    auto* sources = it->sources.data_ptr<int>();
    int count = 0;
    for (int k = 0; k < it->sources.numel(); ++k) {
      if (needed[it->first + k]) {
        needed[sources[k]] = 1;
        sources[count++] = sources[k];
      }
    }
    if (count != it->sources.numel()) {
      it->destinations = at::empty({count}, it->sources.options());
      auto* target = it->destinations.data_ptr<int>();
      for (int k = 0; k < it->sources.numel(); ++k) {
        if (needed[it->first + k]) {
          *target++ = it->first + k;
        }
      }
      it->sources = it->sources.narrow(0, 0, count);
    }
  }
  // Untouched rows have the identity derivative.
  if (std::find(needed.begin() + plan.owned, needed.end(), 0) != needed.end()) {
    plan.overwritten = at::from_blob(needed.data() + plan.owned,
                                     {plan.nodes - plan.owned, 1}, at::kByte)
                           .to(plan.device, at::kBool, false, true);
  }
}

void upload_indices(Plan& plan) {
  // Pack the sparse lists and stable reductions into a single device copy.
  std::vector<int> last(plan.nodes, -1);
  std::vector<Tensor> lists;
  std::vector<Tensor*> targets;
  int index = 0;
  for (auto& swap : plan.swaps) {
    const auto* sources = swap.sources.data_ptr<int>();
    for (int k = 0; k < swap.sources.numel(); ++k) {
      if (last[sources[k]] == index) {
        swap.reverse_order = reverse_order(swap.sources);
        break;
      }
      last[sources[k]] = index;
    }
    ++index;
    for (auto* tensor :
         {&swap.sources, &swap.destinations, &swap.reverse_order}) {
      if (tensor->defined()) {
        lists.push_back(*tensor);
        targets.push_back(tensor);
      }
    }
  }
  if (!lists.empty()) {
    const auto packed = at::cat(lists).to(plan.device);
    Count offset = 0;
    for (auto* tensor : targets) {
      *tensor = packed.narrow(0, offset, tensor->numel());
      offset += tensor->numel();
    }
  }
}

}  // namespace

Tensor reverse_order(const Tensor& sources) {
  return at::argsort(sources, /*stable=*/true, /*dim=*/0,
                     /*descending=*/false)
      .to(at::kInt);
}

const Plan* prepared(const Tensor& swaps) {
  auto* plan = swaps.storage().data_ptr().cast_context<Plan>(delete_plan);
  TORCH_CHECK(
      !plan || (plan->table.sizes() == swaps.sizes() &&
                plan->table.data_ptr() == swaps.data_ptr() &&
                swaps.scalar_type() == at::kInt && swaps.is_contiguous()),
      "border_exchange: a prepared table must be used in full");
  return plan;
}

Tensor prepare_border_exchange(const Tensor& send_nodes,
                               const Tensor& swaps,
                               const Tensor& communicator,
                               Count node_count,
                               const std::optional<Tensor>& required) {
  check_local(communicator, "prepare_border_exchange");
  const c10::DeviceGuard guard(send_nodes.device());
  const auto owned = validate(send_nodes, swaps, node_count, "border_exchange");
  auto plan = std::make_unique<Plan>(
      Plan{swaps.clone(), node_count, owned, send_nodes.device(), {}, {}});
  // Pruning mutates the snapshot only. The caller can reuse the same list
  // and mask storage for a different mapping on the next rebuild.
  const auto host = send_nodes.to(at::kCPU, at::kInt, false, true);
  Count offset = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const auto* row = swap_at(swaps, s);
    const int first = row[kBorderFirstReceive];
    auto sources = host.narrow(0, offset, row[kBorderSendCount]);
    const auto* indices = sources.data_ptr<int>();
    for (int k = 0; k < sources.numel(); ++k) {
      TORCH_CHECK(
          indices[k] >= 0 && indices[k] < first,
          "a border swap must send only owned or earlier-received rows");
    }
    plan->swaps.push_back({first, sources, {}, {}});
    offset += sources.numel();
  }
  if (required) {
    prune(*plan, *required);
  }
  if (plan->device.is_cuda()) {
    upload_indices(*plan);
  }
  auto* data = plan->table.data_ptr<int>();
  return at::for_blob(data, swaps.sizes())
      .context(plan.release(), delete_plan)
      .options(swaps.options())
      .make_tensor();
}

}  // namespace border

std::int64_t check_border_plan(const at::Tensor& send_nodes,
                               const at::Tensor& swaps,
                               const at::Tensor& communicator,
                               std::int64_t node_count,
                               const char* op) {
  using namespace border;
  check_local(communicator, op);
  if (const auto* plan = prepared(swaps)) {
    TORCH_CHECK(plan->device == send_nodes.device(), op,
                ": prepared plan and send list must use the same device");
    TORCH_CHECK(plan->nodes == node_count, op, ": prepared plan expects ",
                plan->nodes, " rows, got ", node_count);
    return plan->owned;
  }
  const auto owned = validate(send_nodes, swaps, node_count, op);
  Count offset = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const auto* row = swap_at(swaps, s);
    const auto indices = send_nodes.narrow(0, offset, row[kBorderSendCount]);
    at::_assert_async(
        ((indices >= 0) & (indices < row[kBorderFirstReceive])).all(),
        "a border swap must send only owned or earlier-received rows");
    offset += row[kBorderSendCount];
  }
  return owned;
}

}  // namespace deepmd
