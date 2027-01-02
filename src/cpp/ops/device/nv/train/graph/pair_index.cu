// SPDX-License-Identifier: LGPL-3.0-or-later
// GPU deduplication and inverse-index remapping for directed integer keys and
// composite (frame state, key) pairs. A single device-to-host header read
// returns the occupied extents before the host slices the compacted outputs.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/atomic>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "device/nv/dispatch/resident_grid.cuh"
#include "device/nv/registration/operators.h"
#include "device/nv/train/graph/tensors.cuh"

namespace deepmd::training {
namespace {

constexpr int64_t kChargeOffset = 100;
constexpr int kCsShift = 16;
constexpr int64_t kCsMask = (1LL << kCsShift) - 1;
constexpr int kPairShift = 32;
constexpr int64_t kPairMask = (1LL << kPairShift) - 1;

constexpr int kDenseBits = 16;
constexpr int64_t kMaxDenseTable = 1LL << kDenseBits;
constexpr uint32_t kEmptyKey32 = 0xFFFFFFFFu;
// Keep compact states nonnegative as signed 32-bit keys, leaving the
// all-one padding key strictly above every charge and multiplicity.
constexpr int64_t kMaxCompactCharge =
    ((kEmptyKey32 >> 1) >> kCsShift) - kChargeOffset;
constexpr int64_t kMaxWideCharge = (INT64_MAX >> kCsShift) - kChargeOffset;
// Atomic maxima preserve an invalid input even when the table overflows.
constexpr int32_t kFallback = 1;
constexpr int32_t kInvalidState = 2;
constexpr int32_t kInvalidPair = 3;
constexpr int32_t kInvalidDestination = 4;
constexpr int32_t kInvalidFrame = 5;
constexpr int kFrameHtCap = 2048;
constexpr int kFrameMaxUniq = 1024;
constexpr int kFrameMaxProbe = 512;
constexpr int kEdgeSortThreads = 512;
constexpr int kEdgeSortItems = 8;
constexpr int kEdgeMaxBlockUniq = kEdgeSortThreads * kEdgeSortItems;  // 4096
constexpr int kEdgeMaxProbe = 256;

inline int64_t align16_i64(int64_t x) { return (x + 15) & ~int64_t(15); }

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

// Each lookup follows a successful insertion with the same probe bound.
__device__ __forceinline__ uint32_t find_slot(const uint32_t* keys,
                                              uint32_t key,
                                              uint32_t mask,
                                              int probes) {
  uint32_t slot = hash_u32(key) & mask;
  for (int step = 0; step < probes; ++step) {
    if (keys[slot] == key) {
      return slot;
    }
    slot = (slot + 1u) & mask;
  }
  __trap();
  return 0;
}

struct EdgeKey {
  uint32_t state, pair;

  __device__ uint32_t pack() const { return (state << kDenseBits) | pair; }

  __device__ static EdgeKey unpack(uint32_t key) {
    return {key >> kDenseBits, key & uint32_t(kMaxDenseTable - 1)};
  }
};

template <int BLK>
__device__ __forceinline__ void smem_bitonic_sort_u32(uint32_t* keys,
                                                      int count) {
  if (count <= 1) {
    return;
  }
  const int tid = threadIdx.x;
  int p_len = 1;
  while (p_len < count) {
    p_len <<= 1;
  }
  for (int i = count + tid; i < p_len; i += BLK) {
    keys[i] = kEmptyKey32;
  }
  __syncthreads();

  const int half_p = p_len >> 1;
  for (int k = 2; k <= p_len; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int p = tid; p < half_p; p += BLK) {
        const int lo = p & (j - 1);
        const int i = ((p - lo) << 1) | lo;
        const int ixj = i | j;
        const uint32_t a = keys[i];
        const uint32_t b = keys[ixj];
        const bool asc = ((i & k) == 0);
        if ((a > b) == asc) {
          keys[i] = b;
          keys[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
}

// A bounded integer range admits a direct presence table. Its exclusive
// prefix sums give the sorted ranks without sorting the edge list.
template <typename IndexT>
__global__ void mark_pairs_kernel(const IndexT* __restrict__ pair_index,
                                  int32_t* __restrict__ present,
                                  int32_t* __restrict__ header,
                                  int64_t E,
                                  int64_t table_size) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       e < E; e += stride) {
    const int64_t k = static_cast<int64_t>(pair_index[e]);
    if (k < 0 || k >= table_size) {
      atomicExch(header, 1);
      continue;
    }
    // Repeated keys share a flag without issuing redundant atomic writes.
    cuda::atomic_ref<int32_t, cuda::thread_scope_device> flag(present[k]);
    if (!flag.load(cuda::memory_order_relaxed)) {
      flag.store(1, cuda::memory_order_relaxed);
    }
  }
}

__global__ void scan_compact_pairs_kernel(int32_t* __restrict__ present,
                                          int64_t* __restrict__ u_pair_buf,
                                          int32_t* __restrict__ header,
                                          int32_t table_size) {
  if (header[0] != 0) {
    return;
  }

  constexpr int BLK = 512;
  constexpr int NWARPS = BLK / 32;
  __shared__ int32_t smem_warp[NWARPS];
  __shared__ int32_t smem_tile_total;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  int32_t cta_total = 0;

  for (int32_t base = 0; base < table_size; base += BLK) {
    const int32_t k = base + tid;
    const bool p = (k < table_size) && (present[k] != 0);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, p);
    const int32_t warp_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) {
      smem_warp[wid] = __popc(mask);
    }
    __syncthreads();

    if (wid == 0) {
      const int32_t val = (lane < NWARPS) ? smem_warp[lane] : 0;
      int32_t incl = val;
#pragma unroll
      for (int d = 1; d < NWARPS; d <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) {
          incl += n;
        }
      }
      if (lane < NWARPS) {
        smem_warp[lane] = incl - val;
      }
      if (lane == NWARPS - 1) {
        smem_tile_total = incl;
      }
    }
    __syncthreads();

    if (p) {
      const int32_t slot = cta_total + smem_warp[wid] + warp_off;
      present[k] = slot;
      u_pair_buf[slot] = static_cast<int64_t>(k);
    }
    cta_total += smem_tile_total;
    __syncthreads();
  }

  if (tid == 0) {
    header[1] = cta_total;
  }
}

template <typename IndexT>
__global__ void remap_pairs_kernel(const IndexT* __restrict__ pair_index,
                                   const int32_t* __restrict__ slot_tbl,
                                   const int32_t* __restrict__ header,
                                   int64_t* __restrict__ edge_uid,
                                   int64_t E) {
  if (header[0] != 0) {
    return;
  }
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       e < E; e += stride) {
    edge_uid[e] =
        static_cast<int64_t>(slot_tbl[static_cast<int64_t>(pair_index[e])]);
  }
}

// Compact tables and any contiguous input copies expire before a wide
// sort allocates its per-edge keys and inverse indices. Only a capacity
// miss returns nullopt. Invalid input still raises at the point of detection.
using Pairs = std::tuple<at::Tensor, at::Tensor>;
using StatePairs =
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

Pairs dedup_pairs_fallback(const at::Tensor& pair_index) {
  at::Tensor pair_i64 = (pair_index.scalar_type() == at::kLong)
                            ? pair_index
                            : pair_index.to(at::kLong);
  auto res = at::_unique2(pair_i64, /*sorted=*/true, /*return_inverse=*/true,
                          /*return_counts=*/false);
  return std::make_tuple(std::get<0>(res), std::get<1>(res));
}

std::optional<Pairs> compact_pairs(const at::Tensor& pair_index,
                                   int64_t table_size) {
  TORCH_CHECK(pair_index.dim() == 1,
              "dedup_pairs expects 1D pair_index, got dim=", pair_index.dim());
  TORCH_CHECK(
      at::isIntegralType(pair_index.scalar_type(), /*includeBool=*/false),
      "dedup_pairs expects an integer tensor for pair_index");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto i64_opts = pair_index.options().dtype(at::kLong);
  const int64_t E = pair_index.size(0);

  if (E == 0) {
    return std::make_tuple(empty_cuda_t({0}, i64_opts),
                           empty_cuda_t({0}, i64_opts));
  }

  const int64_t eff_table = (table_size > 0) ? table_size : kMaxDenseTable;
  if (eff_table > kMaxDenseTable) {
    return std::nullopt;
  }

  auto i32_opts = pair_index.options().dtype(at::kInt);
  at::Tensor scratch = fast_zeros({eff_table + 2}, i32_opts, stream);
  int32_t* present = scratch.data_ptr<int32_t>();
  int32_t* header = present + eff_table;

  at::Tensor u_pair_buf = empty_cuda_t({eff_table}, i64_opts);
  at::Tensor edge_uid = empty_cuda_t({E}, i64_opts);

  std::vector<at::Tensor> holds;
  constexpr int BLK = 256;
  const int64_t e_tiles = (E + BLK - 1) / BLK;
  const auto launch = [&](const auto* indices) {
    using Index = std::decay_t<decltype(*indices)>;
    const int marks =
        adaptive_persistent_blocks(mark_pairs_kernel<Index>, BLK, 0, e_tiles);
    mark_pairs_kernel<Index>
        <<<marks, BLK, 0, stream>>>(indices, present, header, E, eff_table);
    scan_compact_pairs_kernel<<<1, 512, 0, stream>>>(
        present, u_pair_buf.data_ptr<int64_t>(), header,
        static_cast<int32_t>(eff_table));
    const int maps =
        adaptive_persistent_blocks(remap_pairs_kernel<Index>, BLK, 0, e_tiles);
    remap_pairs_kernel<Index><<<maps, BLK, 0, stream>>>(
        indices, present, header, edge_uid.data_ptr<int64_t>(), E);
  };
  if (pair_index.scalar_type() == at::kInt) {
    launch(contig_ptr<int32_t>(pair_index, holds));
  } else {
    launch(i64_contig_ptr(pair_index, holds));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int32_t host_header[2] = {0, 0};
  C10_CUDA_CHECK(cudaMemcpyAsync(host_header, header, sizeof(host_header),
                                 cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (host_header[0] != 0) {
    return std::nullopt;
  }
  return std::make_tuple(u_pair_buf.narrow(0, 0, host_header[1]), edge_uid);
}

Pairs dedup_pairs_cuda(const at::Tensor& pair_index, int64_t table_size) {
  TORCH_CHECK(pair_index.is_cuda(),
              "dedup_pairs expects a CUDA tensor for pair_index");
  c10::cuda::CUDAGuard device_guard(pair_index.device());
  if (auto result = compact_pairs(pair_index, table_size)) {
    return std::move(*result);
  }
  return dedup_pairs_fallback(pair_index);
}

// The Python model validates the narrower embedding ranges in
// dpmodel/charge_state.py. This operator checks integer representability
// before conversion. Table capacity is independent of the model limits.
__device__ __forceinline__ bool encode_frame_cs_key(float charge,
                                                    float multiplicity,
                                                    uint32_t& key) {
  if (!(charge >= -kChargeOffset && charge <= kMaxCompactCharge &&
        multiplicity >= 0 && multiplicity <= kCsMask &&
        charge == truncf(charge) && multiplicity == truncf(multiplicity))) {
    return false;
  }
  const auto row = static_cast<uint32_t>(charge + kChargeOffset);
  key = (row << kCsShift) | static_cast<uint32_t>(multiplicity);
  return true;
}

__device__ __forceinline__ bool wide_state(float charge, float multiplicity) {
  return charge > kMaxCompactCharge && double(charge) <= kMaxWideCharge &&
         multiplicity >= 0 && multiplicity <= kCsMask &&
         charge == truncf(charge) && multiplicity == truncf(multiplicity);
}

__global__ void dedup_frames_kernel(const float* __restrict__ charge_spin,
                                    int32_t* __restrict__ frame_cs_id,
                                    float* __restrict__ u_cs_vals_buf,
                                    int32_t* __restrict__ header,
                                    int64_t nf) {
  constexpr int BLK = 256;
  constexpr uint32_t MASK = kFrameHtCap - 1;
  __shared__ uint32_t smem_ht[kFrameHtCap];
  __shared__ uint32_t smem_rank[kFrameHtCap];
  __shared__ uint32_t smem_keys[kFrameMaxUniq];
  __shared__ int32_t smem_count;
  __shared__ int32_t smem_status;

  const int tid = threadIdx.x;
  const int lane = tid & 31;

  for (int i = tid; i < kFrameHtCap; i += BLK) {
    smem_ht[i] = kEmptyKey32;
  }
  if (tid == 0) {
    smem_count = 0;
    smem_status = 0;
  }
  __syncthreads();

  for (int64_t f = tid; f < nf; f += BLK) {
    uint32_t key = 0;
    const float charge = charge_spin[2 * f], spin = charge_spin[2 * f + 1];
    if (!encode_frame_cs_key(charge, spin, key)) {
      atomicMax(&smem_status,
                wide_state(charge, spin) ? kFallback : kInvalidState);
      continue;
    }
    uint32_t h = hash_u32(key) & MASK;
    bool ok = false;
    for (int step = 0; step < kFrameMaxProbe; ++step) {
      const uint32_t old = atomicCAS(&smem_ht[h], kEmptyKey32, key);
      if (old == kEmptyKey32 || old == key) {
        ok = true;
        break;
      }
      h = (h + 1u) & MASK;
    }
    if (!ok) {
      atomicMax(&smem_status, kFallback);
    }
  }
  __syncthreads();

  for (int i = tid; i < kFrameHtCap; i += BLK) {
    const uint32_t val = smem_ht[i];
    const bool valid = (val != kEmptyKey32);
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
    const int warp_cnt = __popc(active);
    int warp_base = 0;
    if (lane == 0 && warp_cnt > 0) {
      warp_base = atomicAdd(&smem_count, warp_cnt);
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
    if (valid) {
      const int pos = warp_base + __popc(active & ((1u << lane) - 1u));
      if (pos < kFrameMaxUniq) {
        smem_keys[pos] = val;
      } else {
        atomicMax(&smem_status, kFallback);
      }
    }
  }
  __syncthreads();

  const int k_cs = smem_count;
  if (tid == 0) {
    header[0] = smem_status;
    header[1] = k_cs;
    header[2] = 0;
  }
  if (smem_status) {
    return;
  }

  smem_bitonic_sort_u32<BLK>(smem_keys, k_cs);

  for (int r = tid; r < k_cs; r += BLK) {
    const uint32_t key = smem_keys[r];
    const int64_t u_q = static_cast<int64_t>(key >> kCsShift) - kChargeOffset;
    const int64_t u_m = static_cast<int64_t>(key & kCsMask);
    u_cs_vals_buf[2 * r + 0] = static_cast<float>(u_q);
    u_cs_vals_buf[2 * r + 1] = static_cast<float>(u_m);
    smem_rank[find_slot(smem_ht, key, MASK, kFrameMaxProbe)] = r;
  }
  __syncthreads();

  for (int64_t f = tid; f < nf; f += BLK) {
    uint32_t key = 0;
    encode_frame_cs_key(charge_spin[2 * f], charge_spin[2 * f + 1], key);
    frame_cs_id[f] = smem_rank[find_slot(smem_ht, key, MASK, kFrameMaxProbe)];
  }
}

__global__ void node_cs_and_insert_edges_kernel(
    const int64_t* __restrict__ node_frame,
    const int64_t* __restrict__ dst,
    const int64_t* __restrict__ pair_index,
    const int32_t* __restrict__ frame_cs_id,
    int64_t* __restrict__ node_cs_id,
    uint32_t* __restrict__ ht_keys,
    uint32_t* __restrict__ compact_keys,
    int32_t* __restrict__ header,
    int64_t N,
    int64_t E,
    int64_t nf,
    uint32_t ht_mask,
    int32_t compact_cap) {
  // Every pair must fit the wide key even when the frame table overflows
  // before insertion. In that case frame_cs_id has no initialized entries.
  const bool compact =
      cuda::atomic_ref<int32_t, cuda::thread_scope_device>(*header).load(
          cuda::memory_order_relaxed) == 0;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t i = idx; i < N; i += stride) {
    const int64_t f = node_frame[i];
    if (f < 0 || f >= nf) {
      atomicMax(header, kInvalidFrame);
    } else if (compact) {
      node_cs_id[i] = static_cast<int64_t>(frame_cs_id[f]);
    }
  }

  for (int64_t e = idx; e < E; e += stride) {
    const int64_t d = dst[e];
    const int64_t p = pair_index[e];
    if (p < 0 || p > kPairMask) {
      atomicMax(header, kInvalidPair);
      continue;
    }
    if (d < 0 || d >= N) {
      atomicMax(header, kInvalidDestination);
      continue;
    }
    if (!compact) {
      continue;
    }
    if (p >= kMaxDenseTable) {
      atomicMax(header, kFallback);
      continue;
    }
    const int64_t f = node_frame[d];
    if (f < 0 || f >= nf) {
      continue;  // The node pass reports the invalid frame.
    }
    const uint32_t cs = static_cast<uint32_t>(frame_cs_id[f]);
    const uint32_t key = EdgeKey{cs, static_cast<uint32_t>(p)}.pack();
    uint32_t h = hash_u32(key) & ht_mask;
    bool inserted = false;
    for (int step = 0; step < kEdgeMaxProbe; ++step) {
      const uint32_t cur =
          cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(ht_keys[h])
              .load(cuda::memory_order_relaxed);
      if (cur == key) {
        inserted = true;
        break;
      }
      if (cur == kEmptyKey32) {
        const uint32_t old = atomicCAS(&ht_keys[h], kEmptyKey32, key);
        if (old == kEmptyKey32) {
          // Only the first insertion emits a key for sorting.
          const int32_t pos = atomicAdd(&header[2], 1);
          if (pos < compact_cap) {
            compact_keys[pos] = key;
          } else {
            atomicMax(header, kFallback);
          }
          inserted = true;
          break;
        }
        if (old == key) {
          inserted = true;
          break;
        }
      }
      h = (h + 1u) & ht_mask;
    }
    if (!inserted) {
      atomicMax(header, kFallback);
    }
  }
}

// Both block and device sorts assign the same row to a composite key.
// The hash slot maps all repeated edges back to that row.
struct EdgeRanks {
  const uint32_t* keys;
  uint32_t* ranks;
  uint32_t mask;
  int64_t *pairs, *states;

  __device__ void assign(int row, uint32_t key) const {
    const auto split = EdgeKey::unpack(key);
    states[row] = split.state;
    pairs[row] = split.pair;
    ranks[find_slot(keys, key, mask, kEdgeMaxProbe)] = row;
  }
};

// A block pads its final radix tile with all-one keys. Reserving a state
// beyond the highest valid rank keeps those keys strictly last.
__host__ __device__ int edge_sort_bits(int states, bool padded) {
  int bits = 1;
  while ((1 << bits) < states + int(padded)) {
    ++bits;
  }
  return kDenseBits + bits;
}

__global__ void sort_and_rank_ht_kernel(
    const uint32_t* __restrict__ compact_keys,
    EdgeRanks ranks,
    const int32_t* __restrict__ header) {
  const int32_t u_cnt = header[2];
  if (header[0] != 0 || u_cnt > kEdgeMaxBlockUniq) {
    return;
  }
  const int tid = threadIdx.x;
  using BlockSortT =
      cub::BlockRadixSort<uint32_t, kEdgeSortThreads, kEdgeSortItems>;
  __shared__ union {
    typename BlockSortT::TempStorage radix;
    uint32_t small_keys[256];
  } smem;

  if (u_cnt <= 256) {
    if (tid < u_cnt) {
      smem.small_keys[tid] = compact_keys[tid];
    }
    __syncthreads();
    smem_bitonic_sort_u32<kEdgeSortThreads>(smem.small_keys, u_cnt);
    if (tid < u_cnt) {
      ranks.assign(tid, smem.small_keys[tid]);
    }
    return;
  }

  const int end_bit = edge_sort_bits(header[1], true);
  uint32_t thread_keys[kEdgeSortItems];
  const int base = tid * kEdgeSortItems;
#pragma unroll
  for (int i = 0; i < kEdgeSortItems; ++i) {
    const int idx = base + i;
    thread_keys[i] = (idx < u_cnt) ? compact_keys[idx] : kEmptyKey32;
  }

  BlockSortT(smem.radix).Sort(thread_keys, 0, end_bit);

#pragma unroll
  for (int i = 0; i < kEdgeSortItems; ++i) {
    const int r = base + i;
    if (r < u_cnt) {
      ranks.assign(r, thread_keys[i]);
    }
  }
}

__global__ void remap_edge_uid_kernel(const int64_t* __restrict__ dst,
                                      const int64_t* __restrict__ pair_index,
                                      const int64_t* __restrict__ node_cs_id,
                                      const uint32_t* __restrict__ ht_keys,
                                      const uint32_t* __restrict__ ht_rank,
                                      const int32_t* __restrict__ header,
                                      int64_t* __restrict__ edge_uid,
                                      int64_t E,
                                      uint32_t ht_mask) {
  if (header != nullptr && (header[0] != 0 || header[2] > kEdgeMaxBlockUniq)) {
    return;
  }
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       e < E; e += stride) {
    const uint32_t cs = static_cast<uint32_t>(node_cs_id[dst[e]]);
    const uint32_t p = static_cast<uint32_t>(pair_index[e]);
    const uint32_t key = EdgeKey{cs, p}.pack();
    edge_uid[e] = ht_rank[find_slot(ht_keys, key, ht_mask, kEdgeMaxProbe)];
  }
}

__global__ void scatter_sorted_keys_ht_kernel(
    const uint32_t* __restrict__ sorted_keys, EdgeRanks ranks, int32_t u_cnt) {
  const int stride = gridDim.x * blockDim.x;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < u_cnt; r += stride) {
    ranks.assign(r, sorted_keys[r]);
  }
}

StatePairs dedup_keys_fallback(const at::Tensor& node_frame,
                               const at::Tensor& dst,
                               const at::Tensor& pair_index,
                               const at::Tensor& charge_spin) {
  // The fallback uses a wider key for directed pairs and retains the
  // 16-bit multiplicity field in each frame state.
  at::Tensor q_int = charge_spin.select(1, 0).to(at::kLong);
  at::Tensor m_int = charge_spin.select(1, 1).to(at::kLong);
  at::Tensor frame_cs_key = at::bitwise_or(
      at::bitwise_left_shift(q_int + kChargeOffset, kCsShift), m_int);
  auto cs_uniq = at::_unique2(frame_cs_key, /*sorted=*/true,
                              /*return_inverse=*/true, /*return_counts=*/false);
  at::Tensor uniq_cs_keys = std::get<0>(cs_uniq);
  at::Tensor frame_cs_id = std::get<1>(cs_uniq);
  at::Tensor u_q =
      at::bitwise_right_shift(uniq_cs_keys, kCsShift) - kChargeOffset;
  at::Tensor u_m = at::bitwise_and(uniq_cs_keys, kCsMask);
  at::Tensor u_cs_vals =
      at::stack({u_q, u_m}, -1).to(charge_spin.scalar_type()).contiguous();

  at::Tensor nf_i64 = (node_frame.scalar_type() == at::kLong)
                          ? node_frame
                          : node_frame.to(at::kLong);
  at::Tensor dst_i64 =
      (dst.scalar_type() == at::kLong) ? dst : dst.to(at::kLong);
  at::Tensor pi_i64 = (pair_index.scalar_type() == at::kLong)
                          ? pair_index
                          : pair_index.to(at::kLong);

  at::Tensor node_cs_id = at::index_select(frame_cs_id, 0, nf_i64);
  at::Tensor edge_cs_id = at::index_select(node_cs_id, 0, dst_i64);
  at::Tensor comp_key =
      at::bitwise_or(at::bitwise_left_shift(edge_cs_id, kPairShift), pi_i64);
  auto edge_uniq =
      at::_unique2(comp_key, /*sorted=*/true,
                   /*return_inverse=*/true, /*return_counts=*/false);
  at::Tensor uniq_keys = std::get<0>(edge_uniq);
  at::Tensor edge_uid = std::get<1>(edge_uniq);
  at::Tensor u_cs_idx = at::bitwise_right_shift(uniq_keys, kPairShift);
  at::Tensor u_pair_idx = at::bitwise_and(uniq_keys, kPairMask);
  return std::make_tuple(u_pair_idx, u_cs_idx, edge_uid, u_cs_vals, node_cs_id);
}

std::optional<StatePairs> compact_state_pairs(const at::Tensor& node_frame,
                                              const at::Tensor& dst,
                                              const at::Tensor& pair_index,
                                              const at::Tensor& charge_spin) {
  const auto dev_obj = pair_index.device();
  check_same_cuda_device(node_frame, dev_obj, "node_frame");
  check_same_cuda_device(dst, dev_obj, "dst");
  check_same_cuda_device(charge_spin, dev_obj, "charge_spin");
  TORCH_CHECK(node_frame.dim() == 1 && dst.dim() == 1 && pair_index.dim() == 1,
              "dedup_keys expects 1D node_frame, dst, and pair_index");
  TORCH_CHECK(charge_spin.dim() == 2 && charge_spin.size(1) == 2,
              "dedup_keys expects charge_spin with shape (nf, 2)");
  TORCH_CHECK(dst.size(0) == pair_index.size(0),
              "dedup_keys expects dst and pair_index to have equal length");
  TORCH_CHECK(
      at::isIntegralType(node_frame.scalar_type(), false) &&
          at::isIntegralType(dst.scalar_type(), false) &&
          at::isIntegralType(pair_index.scalar_type(), false),
      "dedup_keys expects integer tensors for node_frame, dst, pair_index");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto i64_opts = pair_index.options().dtype(at::kLong);
  auto cs_opts = charge_spin.options();
  const int64_t N = node_frame.size(0);
  const int64_t E = pair_index.size(0);
  const int64_t nf = charge_spin.size(0);

  if (nf == 0) {
    TORCH_CHECK(N == 0 && E == 0,
                "dedup_keys received nf == 0 with non-empty nodes or edges");
    return std::make_tuple(
        empty_cuda_t({0}, i64_opts), empty_cuda_t({0}, i64_opts),
        empty_cuda_t({0}, i64_opts), empty_cuda_t({0, 2}, cs_opts),
        empty_cuda_t({0}, i64_opts));
  }

  TORCH_CHECK(charge_spin.scalar_type() == at::kFloat,
              "Expected FP32 electronic conditions");

  int32_t ht_cap = 16384;
  if (E > 262144) {
    ht_cap = 131072;
  } else if (E > 65536) {
    ht_cap = 65536;
  } else if (E > 8192) {
    ht_cap = 32768;
  }
  const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1);
  const int32_t compact_cap =
      static_cast<int32_t>(std::min<int64_t>(E, ht_cap));

  const int64_t max_kcs_fast = std::min<int64_t>(nf, kFrameMaxUniq);
  const int64_t max_u_fast = std::min<int64_t>(E, kEdgeMaxBlockUniq);

  // Single packed uint32 scratch buffer:
  //   [ht_keys (ht_cap)] [ht_rank (ht_cap)] [compact_keys (compact_cap)]
  //   [frame_cs_id (nf)] [header (3)]
  const int64_t off_ht_rank = (E > 0) ? ht_cap : 0;
  const int64_t off_compact = (E > 0) ? (2 * ht_cap) : 0;
  const int64_t off_frame_cs =
      (E > 0) ? align16_i64(off_compact + compact_cap) : 0;
  const int64_t off_header = align16_i64(off_frame_cs + nf);
  const int64_t total_u32 = off_header + 3;

  auto i32_opts = pair_index.options().dtype(at::kInt);
  at::Tensor scratch = empty_cuda_t({total_u32}, i32_opts);
  uint32_t* ht_keys = reinterpret_cast<uint32_t*>(scratch.data_ptr<int32_t>());
  uint32_t* ht_rank = ht_keys + off_ht_rank;
  uint32_t* compact_keys = ht_keys + off_compact;
  int32_t* frame_cs_id = scratch.data_ptr<int32_t>() + off_frame_cs;
  int32_t* header = scratch.data_ptr<int32_t>() + off_header;

  if (E > 0) {
    C10_CUDA_CHECK(cudaMemsetAsync(
        ht_keys, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t), stream));
  }

  at::Tensor u_cs_vals_buf = empty_cuda_t({max_kcs_fast, 2}, cs_opts);
  at::Tensor node_cs_id = empty_cuda_t({N}, i64_opts);
  at::Tensor u_pair_buf = empty_cuda_t({max_u_fast}, i64_opts);
  at::Tensor u_cs_buf = empty_cuda_t({max_u_fast}, i64_opts);
  at::Tensor edge_uid = empty_cuda_t({E}, i64_opts);

  std::vector<at::Tensor> holds;
  const int64_t* nf_ptr = i64_contig_ptr(node_frame, holds);
  const int64_t* dst_ptr = i64_contig_ptr(dst, holds);
  const int64_t* pi_ptr = i64_contig_ptr(pair_index, holds);

  const float* conditions = contig_ptr<float>(charge_spin, holds);
  dedup_frames_kernel<<<1, 256, 0, stream>>>(
      conditions, frame_cs_id, u_cs_vals_buf.data_ptr<float>(), header, nf);

  constexpr int BLK = 256;
  const int64_t work_ne = std::max(N, E);
  if (work_ne > 0) {
    const int g2 = adaptive_persistent_blocks(
        node_cs_and_insert_edges_kernel, BLK, 0, (work_ne + BLK - 1) / BLK, 2);
    node_cs_and_insert_edges_kernel<<<g2, BLK, 0, stream>>>(
        nf_ptr, dst_ptr, pi_ptr, frame_cs_id, node_cs_id.data_ptr<int64_t>(),
        ht_keys, compact_keys, header, N, E, nf, ht_mask, compact_cap);
  }

  const auto ranks = [&]() {
    return EdgeRanks{ht_keys, ht_rank, ht_mask, u_pair_buf.data_ptr<int64_t>(),
                     u_cs_buf.data_ptr<int64_t>()};
  };
  const auto remap = [&](const int32_t* counts) {
    const int blocks = adaptive_persistent_blocks(remap_edge_uid_kernel, BLK, 0,
                                                  (E + BLK - 1) / BLK);
    remap_edge_uid_kernel<<<blocks, BLK, 0, stream>>>(
        dst_ptr, pi_ptr, node_cs_id.data_ptr<int64_t>(), ht_keys, ht_rank,
        counts, edge_uid.data_ptr<int64_t>(), E, ht_mask);
  };
  if (E > 0) {
    sort_and_rank_ht_kernel<<<1, kEdgeSortThreads, 0, stream>>>(
        compact_keys, ranks(), header);
    remap(header);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // One synchronization returns the status and both table sizes.
  int32_t host_hdr[3];
  C10_CUDA_CHECK(cudaMemcpyAsync(host_hdr, header, sizeof(host_hdr),
                                 cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  TORCH_CHECK(host_hdr[0] != kInvalidFrame,
              "Expected node frame indices in [0, ", nf, ")");
  TORCH_CHECK(host_hdr[0] != kInvalidDestination,
              "Expected destination indices in [0, ", N, ")");
  TORCH_CHECK(host_hdr[0] != kInvalidPair,
              "Expected directed pair indices in [0, ", kPairMask, "]");
  TORCH_CHECK(host_hdr[0] != kInvalidState, "Expected integer charge in [",
              -kChargeOffset, ", ", kMaxWideCharge,
              "] and integer multiplicity in [0, ", kCsMask,
              "] for pair indexing");
  if (host_hdr[0] != 0) {
    return std::nullopt;
  }

  const int32_t k_cs = host_hdr[1];
  const int32_t u_cnt = host_hdr[2];
  at::Tensor u_cs_vals = u_cs_vals_buf.narrow(0, 0, k_cs);

  // The compacted keys already occupy a contiguous prefix for device sort.
  if (u_cnt > kEdgeMaxBlockUniq) {
    at::Tensor keys_out = empty_cuda_t({u_cnt}, i32_opts);
    const int end_bit = edge_sort_bits(k_cs, false);
    size_t temp_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        nullptr, temp_bytes, compact_keys,
        reinterpret_cast<uint32_t*>(keys_out.data_ptr<int32_t>()), u_cnt, 0,
        end_bit, stream));
    auto u8_opts = pair_index.options().dtype(at::kByte);
    at::Tensor temp = empty_cuda_t(
        {static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))}, u8_opts);
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        temp.data_ptr(), temp_bytes, compact_keys,
        reinterpret_cast<uint32_t*>(keys_out.data_ptr<int32_t>()), u_cnt, 0,
        end_bit, stream));

    u_pair_buf = empty_cuda_t({u_cnt}, i64_opts);
    u_cs_buf = empty_cuda_t({u_cnt}, i64_opts);
    const int gs = adaptive_persistent_blocks(scatter_sorted_keys_ht_kernel,
                                              BLK, 0, (u_cnt + BLK - 1) / BLK);
    scatter_sorted_keys_ht_kernel<<<gs, BLK, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(keys_out.data_ptr<int32_t>()),
        ranks(), u_cnt);
    remap(nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return std::make_tuple(u_pair_buf.narrow(0, 0, u_cnt),
                         u_cs_buf.narrow(0, 0, u_cnt), edge_uid, u_cs_vals,
                         node_cs_id);
}

StatePairs dedup_keys_cuda(const at::Tensor& node_frame,
                           const at::Tensor& dst,
                           const at::Tensor& pair_index,
                           const at::Tensor& charge_spin) {
  TORCH_CHECK(pair_index.is_cuda(), "pair_index must be a CUDA tensor");
  c10::cuda::CUDAGuard device_guard(pair_index.device());
  if (auto result =
          compact_state_pairs(node_frame, dst, pair_index, charge_spin)) {
    return std::move(*result);
  }
  return dedup_keys_fallback(node_frame, dst, pair_index, charge_spin);
}

}  // namespace

void register_cuda_pair_index(torch::Library& training) {
  training.def("dedup_pairs",
               torch::dispatch(c10::kCUDA, TORCH_FN(dedup_pairs_cuda)));
  training.def("dedup_keys",
               torch::dispatch(c10::kCUDA, TORCH_FN(dedup_keys_cuda)));
}

}  // namespace deepmd::training
