// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <limits>

#include "border_plan.h"
#include "ops/registration/operators.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#endif

namespace deepmd {

#ifdef DEEPMD_TORCH_HAS_CUDA
template <typename T>
void exchange_rows_cuda(BorderRows<T> source,
                        const int* gather,
                        BorderRows<T> target,
                        const int* scatter,
                        const int* order,
                        int count,
                        bool add,
                        cudaStream_t stream);
#endif

namespace {
using namespace border;

template <class T>
void transfer(BorderRows<T> rows, const Swap& swap, bool reverse) {
  const int count = static_cast<int>(swap.sources.numel());
  if (!count) {
    return;
  }
  const auto* sources = swap.sources.data_ptr<int>();
  const auto* destinations =
      swap.destinations.defined() ? swap.destinations.data_ptr<int>() : nullptr;
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (swap.sources.is_cuda()) {
    auto images = rows;
    if (!destinations) {
      for (auto& field : images.fields) {
        if (field.width) {
          field.data += swap.first * field.width;
        }
      }
    }
    if (reverse) {
      const auto* order = swap.reverse_order.defined()
                              ? swap.reverse_order.data_ptr<int>()
                              : nullptr;
      exchange_rows_cuda(images, destinations, rows, sources, order, count,
                         true, at::cuda::getCurrentCUDAStream());
    } else {
      exchange_rows_cuda(rows, sources, images, destinations, nullptr, count,
                         false, at::cuda::getCurrentCUDAStream());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  for (int i = 0; i < count; ++i) {
    const int image = destinations ? destinations[i] : swap.first + i;
    for (auto& field : rows.fields) {
      if (!field.width) {
        continue;
      }
      auto* source = field.data + sources[i] * field.width;
      auto* target = field.data + image * field.width;
      if (reverse) {
        for (Count k = 0; k < field.width; ++k) {
          source[k] += target[k];
        }
      } else {
        std::copy_n(source, field.width, target);
      }
    }
  }
}

template <class T>
void execute(BorderRows<T> rows,
             const Tensor& send_nodes,
             const Tensor& swaps,
             bool reverse) {
  if (!swaps.numel()) {
    return;
  }
  Count width = 0;
  for (const auto& field : rows.fields) {
    TORCH_CHECK(field.width >= 0 &&
                    field.width <= std::numeric_limits<int>::max() - width,
                "border_exchange: invalid field width ", field.width);
    width += field.width;
  }
  if (!width) {
    return;
  }
  const c10::DeviceGuard guard(send_nodes.device());
  const auto* plan = prepared(swaps);
  const auto* table = swaps.data_ptr<int>();
  // Each swap writes the next contiguous interval, so its source offset
  // equals the number of images received by all preceding swaps.
  const int owned = table[kBorderFirstReceive];
  for (Count i = 0; i < swaps.size(0); ++i) {
    const Count index = reverse ? swaps.size(0) - 1 - i : i;
    if (plan) {
      transfer(rows, plan->swaps[index], reverse);
      continue;
    }
    const auto* row = table + index * kBorderSwapColumns;
    const int first = row[kBorderFirstReceive];
    const int count = row[kBorderSendCount];
    Swap swap{first, send_nodes.narrow(0, first - owned, count), {}, {}};
    if (reverse && send_nodes.is_cuda() && count > 1) {
      swap.reverse_order = reverse_order(swap.sources);
    }
    transfer(rows, swap, reverse);
  }
}

void execute(const Tensor& rows,
             const Tensor& send_nodes,
             const Tensor& swaps,
             bool reverse) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  const bool supported_device = rows.device().is_cpu() || rows.is_cuda();
#else
  const bool supported_device = rows.device().is_cpu();
#endif
  TORCH_CHECK(rows.dim() == 2 && rows.is_contiguous() && supported_device &&
                  rows.device() == send_nodes.device() &&
                  (rows.scalar_type() == at::kFloat ||
                   rows.scalar_type() == at::kDouble),
              "border_exchange: expected a contiguous float32 or float64 "
              "matrix on the device of the send list");
  if (rows.scalar_type() == at::kFloat) {
    execute(BorderRows<float>{{{rows.data_ptr<float>(), rows.size(1)}}},
            send_nodes, swaps, reverse);
  } else {
    execute(BorderRows<double>{{{rows.data_ptr<double>(), rows.size(1)}}},
            send_nodes, swaps, reverse);
  }
}

}  // namespace

void border_exchange(const Tensor& rows,
                     const Tensor& send_nodes,
                     const Tensor& swaps) {
  execute(rows, send_nodes, swaps, false);
}

namespace {

/// Check a border plan of ``rows`` and return its owned row count.
std::int64_t plan_rows(const torch::Tensor& rows,
                       const torch::Tensor& send_nodes,
                       const torch::Tensor& swaps,
                       const torch::Tensor& communicator,
                       const char* op) {
  TORCH_CHECK(rows.dim() == 2, op, ": the rows must form a matrix");
  TORCH_CHECK(send_nodes.device() == rows.device(), op,
              ": the border send list must be on the device of the rows");
  return check_border_plan(send_nodes, swaps, communicator, rows.size(0), op);
}

/// Replace every requested halo row by the row of the atom it images.
torch::Tensor border_exchange_op(const torch::Tensor& rows,
                                 const torch::Tensor& send_nodes,
                                 const torch::Tensor& swaps,
                                 const torch::Tensor& communicator) {
  plan_rows(rows, send_nodes, swaps, communicator, "border_exchange");
  auto refreshed = rows.clone(at::MemoryFormat::Contiguous);
  border_exchange(refreshed, send_nodes, swaps);
  return refreshed;
}

// The row kernels bypass the dispatcher's in-place bookkeeping.
// Mark each inference output before any reverse transfer can modify it.
void mark_accumulation(const Tensor& rows) {
  TORCH_CHECK(!at::GradMode::is_enabled() || !rows.requires_grad(),
              "border_accumulate_ requires inference or detached inputs");
  rows.unsafeGetTensorImpl()->bump_version();
}

/// Fold a physical quantity in place. The caller consumes only owned rows.
void border_accumulate_op(const Tensor& rows,
                          const Tensor& send_nodes,
                          const Tensor& swaps,
                          const Tensor& communicator) {
  plan_rows(rows, send_nodes, swaps, communicator, "border_accumulate_");
  mark_accumulation(rows);
  execute(rows, send_nodes, swaps, true);
}

/// Two physical fields share the same reverse traversal.
void border_accumulate_fields(const Tensor& force,
                              const Tensor& magnetic,
                              const Tensor& send_nodes,
                              const Tensor& swaps,
                              const Tensor& communicator) {
  plan_rows(force, send_nodes, swaps, communicator,
            "border_accumulate_.fields");
  TORCH_CHECK(magnetic.sizes() == force.sizes() && force.size(1) == 3 &&
                  magnetic.device() == force.device() &&
                  force.is_contiguous() && magnetic.is_contiguous() &&
                  force.scalar_type() == at::kDouble &&
                  magnetic.scalar_type() == at::kDouble,
              "Expected two contiguous FP64 force fields with shape (N, 3)");
  mark_accumulation(force);
  mark_accumulation(magnetic);
  const BorderRows<double> rows{
      {{force.data_ptr<double>(), 3}, {magnetic.data_ptr<double>(), 3}}};
  execute(rows, send_nodes, swaps, true);
}

/// Add cotangents of refreshed rows to their owners and clear only the
/// input rows that the exchange overwrites.
torch::Tensor border_exchange_backward_op(const torch::Tensor& gradient,
                                          const torch::Tensor& send_nodes,
                                          const torch::Tensor& swaps,
                                          const torch::Tensor& communicator) {
  const std::int64_t owned = plan_rows(
      gradient, send_nodes, swaps, communicator, "border_exchange_backward");
  auto accumulated = gradient.clone(at::MemoryFormat::Contiguous);
  execute(accumulated, send_nodes, swaps, true);
  auto halo = accumulated.narrow(0, owned, accumulated.size(0) - owned);
  const auto* plan = prepared(swaps);
  if (plan && plan->overwritten.defined()) {
    halo.masked_fill_(plan->overwritten, 0);
  } else {
    halo.zero_();
  }
  return accumulated;
}

}  // namespace
}  // namespace deepmd

void deepmd::define_exchange(torch::Library& m) {
  m.def(
      "prepare_border_exchange(Tensor send_nodes, Tensor swaps, "
      "Tensor communicator, int node_count, Tensor? required=None) -> Tensor");
  m.def(
      "border_exchange(Tensor rows, Tensor send_nodes, Tensor swaps, "
      "Tensor communicator) -> Tensor");
  m.def(
      "border_accumulate_(Tensor(a!) rows, Tensor send_nodes, Tensor swaps, "
      "Tensor communicator) -> ()");
  m.def(
      "border_accumulate_.fields(Tensor(a!) force, Tensor(b!) magnetic, "
      "Tensor send_nodes, Tensor swaps, Tensor communicator) -> ()");
  m.def(
      "border_exchange_backward(Tensor gradient, Tensor send_nodes, "
      "Tensor swaps, Tensor communicator) -> Tensor");
}

void deepmd::register_exchange(torch::Library& m) {
  m.impl("prepare_border_exchange", &deepmd::border::prepare_border_exchange);
  m.impl("border_exchange", &deepmd::border_exchange_op);
  m.impl("border_accumulate_", &deepmd::border_accumulate_op);
  m.impl("border_accumulate_.fields", &deepmd::border_accumulate_fields);
  m.impl("border_exchange_backward", &deepmd::border_exchange_backward_op);
}
