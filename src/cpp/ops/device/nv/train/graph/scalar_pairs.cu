// SPDX-License-Identifier: LGPL-3.0-or-later
#include <limits>

#include "device/nv/dispatch/device_profile.h"
#include "device/nv/workspace/workspace.h"
#include "scalar_pairs.h"

namespace deepmd::training {
namespace {

// Reciprocal graph edges often share bit-identical scalar pair values. Assign
// each owner at most one partner so a populous shell never serializes a
// floating-point sum. Probe misses remain independent singletons.
__global__ void match_scalar_pairs(const float* first,
                                   const float* second,
                                   int n,
                                   int* table,
                                   int* partner,
                                   int* owners,
                                   int* count) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) {
    return;
  }
  const uint32_t ax = __float_as_uint(first[e]);
  const uint32_t bx = __float_as_uint(second[e]);
  uint32_t h = ax ^ (bx * 0x9e3779b9u);
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  uint32_t slot = __umulhi(h, 2u * n);
#pragma unroll
  for (int attempt = 0; attempt < 4; ++attempt) {
    const int prior = atomicCAS(table + slot, -1, e);
    if (prior < 0) {
      break;
    }
    if (__float_as_uint(first[prior]) == ax &&
        __float_as_uint(second[prior]) == bx &&
        atomicCAS(partner + prior, -1, e) < 0) {
      return;
    }
    slot = slot + 1 == 2u * n ? 0 : slot + 1;
  }
  owners[atomicAdd(count, 1)] = e;
}

__global__ void pack_scalar_pairs(const int* owners,
                                  const int* partner,
                                  const int* count,
                                  const float* first,
                                  const float* second,
                                  float* packed_first,
                                  float* packed_second,
                                  int2* pairs,
                                  int* sizes,
                                  int tiles,
                                  int tile) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = *count;
  if (i < tiles) {
    sizes[i] = min(tile, max(0, n - i * tile));
  }
  if (i >= n) {
    return;
  }
  const int a = owners[i];
  pairs[i] = make_int2(a, partner[a]);
  packed_first[i] = first[a];
  packed_second[i] = second[a];
}

}  // namespace

bool use_scalar_pairs(int64_t count) {
  return count >= current_device_caps().sm_count * 256 &&
         count <= std::numeric_limits<int>::max();
}

ScalarPairs group_scalar_pairs(const float* first,
                               const float* second,
                               int64_t count,
                               int64_t tile,
                               float* packed,
                               cudaStream_t stream) {
  constexpr int threads = 256;
  int* workspace = reinterpret_cast<int*>(packed + 2 * count);
  int* partner = workspace + 2 * count;
  int* owners = partner + count;
  // Packing only reads owners and partners. Its output reuses the hash
  // table, which has two words per input and is dead after matching.
  auto* pairs = reinterpret_cast<int2*>(workspace);
  int* pair_count = owners + count;
  int* sizes = pair_count + 1;
  workspace::check_cuda(
      cudaMemsetAsync(workspace, 0xff, 3 * count * sizeof(int), stream));
  workspace::check_cuda(cudaMemsetAsync(pair_count, 0, sizeof(int), stream));
  const int blocks = (count + threads - 1) / threads;
  match_scalar_pairs<<<blocks, threads, 0, stream>>>(
      first, second, count, workspace, partner, owners, pair_count);
  pack_scalar_pairs<<<blocks, threads, 0, stream>>>(
      owners, partner, pair_count, first, second, packed, packed + count, pairs,
      sizes, (count + tile - 1) / tile, tile);
  return {pairs, sizes};
}

}  // namespace deepmd::training
