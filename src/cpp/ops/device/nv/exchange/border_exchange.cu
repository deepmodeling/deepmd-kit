// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "exchange/border_exchange.h"

namespace deepmd {
namespace {

constexpr int kThreads = 128;

// Each lane owns disjoint columns. Aligned feature fields transfer four
// float32 values at once. A packet can start at an arbitrary scalar offset,
// and a scalar field need not have a vector-aligned stride.
template <class T, bool Add, int Lanes>
__device__ __forceinline__ void copy_row(const T* source,
                                         T* target,
                                         std::int64_t width,
                                         int lane) {
  if constexpr (std::is_same_v<T, float>) {
    if (width % 4 == 0 && (reinterpret_cast<std::uintptr_t>(source) |
                           reinterpret_cast<std::uintptr_t>(target)) %
                                  alignof(float4) ==
                              0) {
      const auto* src = reinterpret_cast<const float4*>(source);
      auto* dst = reinterpret_cast<float4*>(target);
      for (int k = lane; k < width / 4; k += Lanes) {
        const float4 value = src[k];
        if constexpr (Add) {
          const float4 prior = dst[k];
          dst[k] = make_float4(prior.x + value.x, prior.y + value.y,
                               prior.z + value.z, prior.w + value.w);
        } else {
          dst[k] = value;
        }
      }
      return;
    }
  }
  for (std::int64_t k = lane; k < width; k += Lanes) {
    if constexpr (Add) {
      target[k] += source[k];
    } else {
      target[k] = source[k];
    }
  }
}

// A swap reads only earlier rows and writes disjoint destinations. For a
// repeated reverse destination the first row in a stable sorted run owns
// the destination. Each lane adds its columns in the original send order.
template <typename T, bool Add, int Lanes>
__global__ void exchange_rows(BorderRows<T> source,
                              const int* gather,
                              BorderRows<T> target,
                              const int* scatter,
                              const int* order,
                              int count) {
  const int lane = threadIdx.x % Lanes;
  const int first = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
  for (std::int64_t i = first; i < count; i += blockDim.x * gridDim.x / Lanes) {
    const int row = order ? order[i] : i;
    const int dst = scatter ? scatter[row] : row;
    if (order && i && scatter[order[i - 1]] == dst) {
      continue;
    }
    int j = i;
    do {
      const int k = order ? order[j] : j;
      const int src = gather ? gather[k] : k;
#pragma unroll
      for (int f = 0; f < kBorderFieldCount; ++f) {
        const auto width = source.fields[f].width;
        if (width) {
          copy_row<T, Add, Lanes>(source.fields[f].data + src * width,
                                  target.fields[f].data + dst * width, width,
                                  lane);
        }
      }
      ++j;
    } while (order && j < count && scatter[order[j]] == dst);
  }
}

}  // namespace

template <typename T>
void exchange_rows_cuda(BorderRows<T> source,
                        const int* gather,
                        BorderRows<T> target,
                        const int* scatter,
                        const int* order,
                        int count,
                        bool add,
                        cudaStream_t stream) {
  // An aligned FP32 packet with 512 columns supplies one float4 per
  // thread. Short packets preserve the parallelism of four rows per CTA.
  const auto launch = [&](auto lanes) {
    constexpr int n = decltype(lanes)::value;
    constexpr int rows = kThreads / n;
    const int blocks = std::min((count - 1) / rows + 1, 65535);
    const auto kernel =
        add ? exchange_rows<T, true, n> : exchange_rows<T, false, n>;
    kernel<<<blocks, kThreads, 0, stream>>>(source, gather, target, scatter,
                                            add ? order : nullptr, count);
  };
  std::int64_t width = 0;
  for (const auto& field : source.fields) {
    width += field.width;
  }
  if (width >= 4 * kThreads) {
    launch(std::integral_constant<int, kThreads>{});
  } else {
    launch(std::integral_constant<int, 32>{});
  }
}

template void exchange_rows_cuda<float>(BorderRows<float>,
                                        const int*,
                                        BorderRows<float>,
                                        const int*,
                                        const int*,
                                        int,
                                        bool,
                                        cudaStream_t);
template void exchange_rows_cuda<double>(BorderRows<double>,
                                         const int*,
                                         BorderRows<double>,
                                         const int*,
                                         const int*,
                                         int,
                                         bool,
                                         cudaStream_t);

}  // namespace deepmd
