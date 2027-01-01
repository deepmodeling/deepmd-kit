// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/math/reduction.cuh"
#include "pair_map.cuh"

namespace deepmd::training {

struct ReceiverCSR {
  const int64_t *src, *order, *ptr;
  ReceiverCSR(const at::Tensor& node,
              const at::Tensor& edge,
              const at::Tensor& source,
              const at::Tensor& permutation,
              const at::Tensor& starts) {
    for (auto* index : {&source, &permutation, &starts}) {
      check_same_dev_dtype(*index, node.device(), at::kLong, "index");
      check_shape1(*index, index == &starts ? node.size(0) + 1 : edge.size(0),
                   "index");
      TORCH_CHECK(index->is_contiguous(),
                  "Expected contiguous receiver indices");
    }
    src = source.data_ptr<int64_t>();
    order = permutation.data_ptr<int64_t>();
    ptr = starts.data_ptr<int64_t>();
  }
};

namespace packet {

template <class T, int Order, bool Node>
struct Row {
  using Scalar = T;
  Map<T, Order> map;
  int64_t offset;

  __device__ auto operator[](int c) const {
    if constexpr (Node) {
      return map.input(offset + c);
    } else {
      return map.weight(offset + c);
    }
  }

  template <class S>
  __device__ void add(int c, S value) const {
    if constexpr (Node) {
      atomicAdd(map.gx + offset + c, component(value));
    } else {
      map.gw[offset + c] = component(value);
    }
  }
};

template <class T, int Order>
struct Cotangent {
  const T* seed;
  __device__ typename Map<T, Order>::Scalar operator[](int c) const {
    return typename Map<T, Order>::Scalar(seed[c]);
  }
};

template <class T, int Offset, int Width>
struct Receiver {
  T sum[Width];

  template <class S>
  __device__ void add(int c, S value) {
    if (c >= Offset && c < Offset + Width) {
      sum[c - Offset] += component(value);
    }
  }
};

// The receiver variables occupy the tail of the node row. Sources may
// alias that row, so one atomic per component remains after warp reduction.
template <class Packet, class T, int Order>
struct Center : Row<T, Order, true> {
  T* sum;

  template <class S>
  __device__ void add(int c, S value) const {
    sum[c - (Packet::nodes - Packet::center_width)] += component(value);
  }
};

template <class Packet,
          bool Reverse,
          int Offset = 0,
          int Columns = Packet::width,
          class T,
          int Order>
__global__ void packet_kernel(Map<T, Order> map, ReceiverCSR rows, int64_t n) {
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (i >= n) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int64_t offset = i * Packet::width;
  constexpr int width = Packet::center_width;
  T partial[width ? width : 1]{};
  const Center<Packet, T, Order> center{{map, i * Packet::nodes}, partial};
  Receiver<T, Offset, Columns> receiver{};
  for (int64_t p = rows.ptr[i] + lane; p < rows.ptr[i + 1]; p += 32) {
    const int64_t e = rows.order[p];
    const Row<T, Order, true> source{map, rows.src[e] * Packet::nodes};
    const Row<T, Order, false> edge{map, e * Packet::edges};
    if constexpr (Reverse) {
      Cotangent<T, Order> seed{map.grad + offset};
      Packet::template apply<true>(center, source, edge, seed);
    } else {
      Packet::template apply<false>(center, source, edge, receiver);
    }
  }
  if constexpr (Reverse) {
#pragma unroll
    for (int c = 0; c < width; ++c) {
      const T value = warp_reduce(partial[c]);
      if (lane == (c & 31)) {
        atomicAdd(map.gx + (i + 1) * Packet::nodes - width + c, value);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
      const T value = warp_reduce(receiver.sum[c]);
      if (lane == (c & 31)) {
        map.y[offset + Offset + c] = value;
      }
    }
  }
}

}  // namespace packet

// Each warp reduces one CSR row. Both directions visit only valid
// entries, so discarded storage slots have a zero edge cotangent.
struct PacketReduction : GradientLayout {
  static constexpr bool zero_input = true;
  template <class Packet, class T, int Derivative>
  static void reduce(Map<T, Derivative> map,
                     cudaStream_t stream,
                     const at::Tensor& node,
                     const at::Tensor& edge,
                     int64_t width,
                     const ReceiverCSR& csr) {
    using namespace packet;
    const auto n = node.size(0);
    check_shape2(node, n, Packet::nodes, "node");
    check_shape2(edge, edge.size(0), Packet::edges, "edge");
    TORCH_CHECK(width == Packet::width, "Unexpected packet width ", width);
    if (!n) {
      return;
    }
    constexpr int threads = 128;
    const int blocks = (n + threads / 32 - 1) / (threads / 32);
    if constexpr (Derivative != 1) {
      // A full double-precision packet can exceed a thread's register file.
      // Constant column ranges let the compiler discard unused projections.
      constexpr int columns = Packet::width;
      constexpr bool split = sizeof(T) * columns > 512;
      constexpr int first = split ? columns / 2 : columns;
      packet_kernel<Packet, false, 0, first>
          <<<blocks, threads, 0, stream>>>(map, csr, n);
      if constexpr (split) {
        packet_kernel<Packet, false, first, columns - first>
            <<<blocks, threads, 0, stream>>>(map, csr, n);
      }
    }
    if constexpr (Derivative != 0) {
      packet_kernel<Packet, true><<<blocks, threads, 0, stream>>>(map, csr, n);
    }
  }
};

template <class Op, bool AllowDouble>
using PacketMap =
    TrainingMap<Op, AllowDouble, at::Tensor, at::Tensor, at::Tensor>;
}  // namespace deepmd::training
