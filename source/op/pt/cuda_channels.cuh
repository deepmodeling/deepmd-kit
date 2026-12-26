// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <type_traits>

#include "dual.cuh"

namespace deepmd {

template <class S>
__device__ float store_component(S x) {
  if constexpr (std::is_same_v<S, Dual<float>>) {
    return x.d;
  } else {
    return x;
  }
}

// An aligned packet spans four FP32 or eight reduced-precision channels.
template <class T, int Width>
struct alignas(sizeof(T) * Width < 16 ? sizeof(T) * Width : 16) ChannelVector {
  T data[Width];
};

template <class S, int Width>
struct Channels {
  S values[Width];

  template <class T = float>
  __device__ static Channels load(const float* v,
                                  const float* d,
                                  std::int64_t i) {
    using Packet = ChannelVector<T, Width>;
    Packet a = reinterpret_cast<const Packet*>(v)[i];
    Packet b{};
    if constexpr (std::is_same_v<S, Dual<float>>) {
      b = reinterpret_cast<const Packet*>(d)[i];
    }
    Channels result;
#pragma unroll
    for (int k = 0; k < Width; ++k) {
      if constexpr (std::is_same_v<S, Dual<float>>) {
        result.values[k] = {float(a.data[k]), float(b.data[k])};
      } else {
        result.values[k] = float(a.data[k]);
      }
    }
    return result;
  }

  template <class T = float, bool Reconstruct = false>
  __device__ void store(float* v, float* d, std::int64_t i) const {
    using Packet = ChannelVector<T, Width>;
    Packet dst;
#pragma unroll
    for (int k = 0; k < Width; ++k) {
      dst.data[k] = T(store_component(values[k]));
    }
    reinterpret_cast<Packet*>(std::is_same_v<S, Dual<float>> ? d : v)[i] = dst;
    if constexpr (Reconstruct && std::is_same_v<S, Dual<float>>) {
#pragma unroll
      for (int k = 0; k < Width; ++k) {
        dst.data[k] = T(values[k].v);
      }
      reinterpret_cast<Packet*>(v)[i] = dst;
    }
  }
};

}  // namespace deepmd
