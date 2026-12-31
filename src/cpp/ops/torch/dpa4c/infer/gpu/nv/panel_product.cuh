// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "block_launch.h"

namespace deepmd_dpa4c {

template <int Count>
__device__ __forceinline__ void load_floats(const float* source,
                                            float (&target)[Count]) {
  if constexpr (Count % 4 == 0) {
#pragma unroll
    for (int i = 0; i < Count; i += 4) {
      const float4 value = *reinterpret_cast<const float4*>(source + i);
      target[i] = value.x;
      target[i + 1] = value.y;
      target[i + 2] = value.z;
      target[i + 3] = value.w;
    }
  } else if constexpr (Count == 2) {
    const float2 value = *reinterpret_cast<const float2*>(source);
    target[0] = value.x;
    target[1] = value.y;
  } else {
#pragma unroll
    for (int i = 0; i < Count; ++i) {
      target[i] = source[i];
    }
  }
}

template <int Count>
__device__ __forceinline__ void load_floats_cached(const float* source,
                                                   float (&target)[Count]) {
  if constexpr (Count % 2 == 0) {
#pragma unroll
    for (int i = 0; i + 4 <= Count; i += 4) {
      const float4 value = __ldg(reinterpret_cast<const float4*>(source + i));
      target[i] = value.x;
      target[i + 1] = value.y;
      target[i + 2] = value.z;
      target[i + 3] = value.w;
    }
    if constexpr (Count % 4 == 2) {
      const float2 value =
          __ldg(reinterpret_cast<const float2*>(source + Count - 2));
      target[Count - 2] = value.x;
      target[Count - 1] = value.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < Count; ++i) {
      target[i] = __ldg(source + i);
    }
  }
}

/// Copy 16 bytes into shared memory. On sm_80 and later, copy_async_wait_all
/// completes committed copies. Earlier targets copy synchronously.
__device__ __forceinline__ void copy_async16(float* dst, const float* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address),
               "l"(src));
#else
  *reinterpret_cast<float4*>(dst) = __ldg(reinterpret_cast<const float4*>(src));
#endif
}

__device__ __forceinline__ void copy_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void copy_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

/// Whether the copies above are asynchronous: in an image compiled for compute
/// capability 8.0 or later. It describes device code; host code sees false.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
constexpr bool kAsyncCopy = true;
#else
constexpr bool kAsyncCopy = false;
#endif

/// A chunk contains 1,024 floats, or 16 rows at 64 columns.
constexpr int kWeightChunkFloats = 1024;

template <int Columns>
constexpr int weight_chunk_rows() {
  return kWeightChunkFloats / Columns;
}

/// Floats of the staging buffer of a streamed product of ``Columns`` columns:
/// two chunks.
template <int Columns>
constexpr int weight_stage_floats() {
  return 2 * weight_chunk_rows<Columns>() * Columns;
}

/// Chunks of a streamed product of depth ``Depth`` and ``Columns`` columns.
template <int Depth, int Columns>
constexpr int weight_chunks() {
  return (Depth + weight_chunk_rows<Columns>() - 1) /
         weight_chunk_rows<Columns>();
}

/// Whether the chunks of a streamed product of ``Columns`` columns move through
/// the registers of the threads (panel_product), whose loads then hide behind
/// the contraction of the chunk before. The chunks of 64 columns do. A chunk of
/// 8 rows of 128 columns contracts too briefly to hide its load behind it and
/// is copied asynchronously where the device copies asynchronously
/// (kAsyncCopy); elsewhere a copy would load and store at once, and the
/// registers carry the chunks of 128 columns as well.
template <int Columns>
constexpr bool stages_through_registers() {
  return Columns == 64 || (Columns == 128 && !kAsyncCopy);
}

/// acc[i][j] += sum over k < Depth of operand[k][e0 + i] * weight[k][c0 + j],
/// the operand feature-major in shared memory with row stride ``Stride`` and
/// the weight input-major with ``Columns`` columns. A ``Resident`` weight is in
/// shared memory. Otherwise it is in global memory and streams through
/// ``stage`` (weight_stage_floats) in chunks of weight_chunk_rows, which the
/// threads of the block move cooperatively one chunk ahead of the rows the
/// product reads, so that the latency of the moves hides behind the
/// contraction; every thread of the block then takes part. A chunk moves
/// through the registers of the threads where stages_through_registers holds,
/// one vector each, loaded before the contraction of the chunk before and
/// stored after it, so that the load hides behind that contraction and the
/// contraction reads shared memory undisturbed by copies into it; any other
/// chunk is copied with copy_async16.
/// The chunks take the two buffers of the stage in turn from buffer ``First``
/// on. The first chunk is already on its way when ``filled``, and the stage is
/// otherwise free on entry; given ``next``, the weight of a streamed product of
/// the same columns and at least one chunk of depth that follows, the last
/// chunk of the product moves the first chunk of ``next`` into the buffer after
/// its own, so that the moves of consecutive products overlap their
/// contractions. A full chunk is contracted in a loop of its compile-time
/// length, whose loads the compiler issues ahead of their products. The
/// contraction runs in ascending k with one fused multiply-add per term.
template <int Depth,
          int Stride,
          int Columns,
          int TE,
          int TC,
          bool Resident,
          int First = 0>
__device__ __forceinline__ void panel_product(const float* operand,
                                              const float* weight,
                                              float* stage,
                                              int e0,
                                              int c0,
                                              float (&acc)[TE][TC],
                                              bool filled = false,
                                              const float* next = nullptr) {
  const auto step = [&](const float* row, int k) {
    float a[TE];
    float b[TC];
    load_floats<TE>(operand + k * Stride + e0, a);
    load_floats<TC>(row + c0, b);
#pragma unroll
    for (int i = 0; i < TE; ++i) {
#pragma unroll
      for (int j = 0; j < TC; ++j) {
        acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
      }
    }
  };
  const auto contract = [&](const float* rows, int first, int count) {
#pragma unroll 4
    for (int k = 0; k < count; ++k) {
      step(rows + k * Columns, first + k);
    }
  };
  if constexpr (Resident) {
    contract(weight, 0, Depth);
    return;
  }
  constexpr int kWeightChunk = weight_chunk_rows<Columns>();
  constexpr int Chunks = weight_chunks<Depth, Columns>();
  const auto buffer = [&](int chunk) {
    return stage + (First + chunk) % 2 * kWeightChunk * Columns;
  };
  const auto floats_of = [&](int chunk) {
    return min(kWeightChunk, Depth - chunk * kWeightChunk) * Columns;
  };
  const auto contract_chunk = [&](int chunk) {
    const float* rows = buffer(chunk);
    const int first = chunk * kWeightChunk;
    if (Depth - first >= kWeightChunk) {
#pragma unroll
      for (int k = 0; k < kWeightChunk; ++k) {
        step(rows + k * Columns, first + k);
      }
    } else {
      contract(rows, first, Depth - first);
    }
  };
  if constexpr (stages_through_registers<Columns>()) {
    static_assert(kWeightChunk * Columns == 4 * kBlockThreads,
                  "a chunk moves one vector per thread");
    const int index = threadIdx.x * 4;
    const auto load = [&](const float* source, int floats) {
      return index < floats
                 ? __ldg(reinterpret_cast<const float4*>(source + index))
                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    if (!filled) {
      *reinterpret_cast<float4*>(buffer(0) + index) =
          load(weight, floats_of(0));
    }
    for (int chunk = 0; chunk < Chunks; ++chunk) {
      // The chunk is in its buffer, and every thread has left the chunk
      // before, whose buffer the next chunk takes.
      __syncthreads();
      const bool ahead = chunk + 1 < Chunks || next != nullptr;
      const float4 moved =
          chunk + 1 < Chunks
              ? load(weight + (chunk + 1) * kWeightChunk * Columns,
                     floats_of(chunk + 1))
              : (next != nullptr ? load(next, kWeightChunk * Columns)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
      contract_chunk(chunk);
      if (ahead) {
        *reinterpret_cast<float4*>(buffer(chunk + 1) + index) = moved;
      }
    }
  } else {
    const auto copy = [&](float* target, const float* source, int floats) {
      for (int index = threadIdx.x * 4; index < floats;
           index += kBlockThreads * 4) {
        copy_async16(target + index, source + index);
      }
      copy_async_commit();
    };
    const auto fill = [&](int chunk) {
      copy(buffer(chunk), weight + chunk * kWeightChunk * Columns,
           floats_of(chunk));
    };
    if (!filled) {
      fill(0);
    }
    for (int chunk = 0; chunk < Chunks; ++chunk) {
      // The chunk has landed, and every thread has left the chunk before,
      // whose buffer the next copy reuses.
      copy_async_wait_all();
      __syncthreads();
      if (chunk + 1 < Chunks) {
        fill(chunk + 1);
      } else if (next != nullptr) {
        copy(buffer(Chunks), next, kWeightChunk * Columns);
      }
      contract_chunk(chunk);
    }
  }
}

}  // namespace deepmd_dpa4c
