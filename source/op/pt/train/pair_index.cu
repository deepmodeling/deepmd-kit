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
#include <tuple>
#include <vector>

#include "../cuda_hw_dispatch.cuh"
#include "../cuda_tensor_utils.cuh"

namespace deepmd::training {
namespace {

constexpr int64_t kChargeOffset = 100;
constexpr int kCsShift = 16;
constexpr int64_t kCsMask = (1LL << kCsShift) - 1;
constexpr int kPairShift = 32;
constexpr int64_t kPairMask = (1LL << kPairShift) - 1;

constexpr int64_t kMaxDenseTable = 65536;
constexpr uint32_t kEmptyKey32 = 0xFFFFFFFFu;
constexpr int kFrameHtCap = 2048;
constexpr int kFrameMaxUniq = 1024;
constexpr int kFrameMaxProbe = 512;
constexpr int kEdgeSortThreads = 512;
constexpr int kEdgeSortItems = 8;
constexpr int kEdgeMaxBlockUniq = kEdgeSortThreads * kEdgeSortItems;  // 4096
constexpr int kEdgeMaxProbe = 256;

// === Host alignment helper ===

inline int64_t align16_i64(int64_t x) { return (x + 15) & ~int64_t(15); }

// === Device hashing & small in-SMEM bitonic sort ===

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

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

// ============================================================================
// === Part 1: Dense Zero-Sort dedup_pairs (mark -> ballot scan -> remap) ===
// ============================================================================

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

std::tuple<at::Tensor, at::Tensor> dedup_pairs_fallback(
    const at::Tensor& pair_index) {
  at::Tensor pair_i64 = (pair_index.scalar_type() == at::kLong)
                            ? pair_index
                            : pair_index.to(at::kLong);
  auto res = at::_unique2(pair_i64, /*sorted=*/true, /*return_inverse=*/true,
                          /*return_counts=*/false);
  return std::make_tuple(std::get<0>(res), std::get<1>(res));
}

std::tuple<at::Tensor, at::Tensor> dedup_pairs_cuda(
    const at::Tensor& pair_index, int64_t table_size) {
  TORCH_CHECK(pair_index.is_cuda(),
              "dedup_pairs expects a CUDA tensor for pair_index");
  TORCH_CHECK(pair_index.dim() == 1,
              "dedup_pairs expects 1D pair_index, got dim=", pair_index.dim());
  TORCH_CHECK(
      at::isIntegralType(pair_index.scalar_type(), /*includeBool=*/false),
      "dedup_pairs expects an integer tensor for pair_index");

  c10::cuda::CUDAGuard device_guard(pair_index.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto i64_opts = pair_index.options().dtype(at::kLong);
  const int64_t E = pair_index.size(0);

  if (E == 0) {
    return std::make_tuple(empty_cuda_t({0}, i64_opts),
                           empty_cuda_t({0}, i64_opts));
  }

  const int64_t eff_table = (table_size > 0) ? table_size : kMaxDenseTable;
  if (eff_table > kMaxDenseTable) {
    return dedup_pairs_fallback(pair_index);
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
  if (pair_index.scalar_type() == at::kInt) {
    const int32_t* p_ptr = contig_ptr<int32_t>(pair_index, holds);
    const int g1 = adaptive_persistent_blocks(mark_pairs_kernel<int32_t>, BLK,
                                              0, e_tiles, 2);
    mark_pairs_kernel<int32_t>
        <<<g1, BLK, 0, stream>>>(p_ptr, present, header, E, eff_table);
    scan_compact_pairs_kernel<<<1, 512, 0, stream>>>(
        present, u_pair_buf.data_ptr<int64_t>(), header,
        static_cast<int32_t>(eff_table));
    const int g3 = adaptive_persistent_blocks(remap_pairs_kernel<int32_t>, BLK,
                                              0, e_tiles, 2);
    remap_pairs_kernel<int32_t><<<g3, BLK, 0, stream>>>(
        p_ptr, present, header, edge_uid.data_ptr<int64_t>(), E);
  } else {
    const int64_t* p_ptr = i64_contig_ptr(pair_index, holds);
    const int g1 = adaptive_persistent_blocks(mark_pairs_kernel<int64_t>, BLK,
                                              0, e_tiles, 2);
    mark_pairs_kernel<int64_t>
        <<<g1, BLK, 0, stream>>>(p_ptr, present, header, E, eff_table);
    scan_compact_pairs_kernel<<<1, 512, 0, stream>>>(
        present, u_pair_buf.data_ptr<int64_t>(), header,
        static_cast<int32_t>(eff_table));
    const int g3 = adaptive_persistent_blocks(remap_pairs_kernel<int64_t>, BLK,
                                              0, e_tiles, 2);
    remap_pairs_kernel<int64_t><<<g3, BLK, 0, stream>>>(
        p_ptr, present, header, edge_uid.data_ptr<int64_t>(), E);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int32_t host_header[2] = {0, 0};
  C10_CUDA_CHECK(cudaMemcpyAsync(host_header, header, sizeof(host_header),
                                 cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (host_header[0] != 0) {
    return dedup_pairs_fallback(pair_index);
  }
  return std::make_tuple(u_pair_buf.narrow(0, 0, host_header[1]), edge_uid);
}

// ============================================================================
// === Part 2: Single-Sync Hash dedup_keys (frames + edges) ===
// ============================================================================

template <typename CsScalarT>
__device__ __forceinline__ bool encode_frame_cs_key(CsScalarT q_raw,
                                                    CsScalarT m_raw,
                                                    uint32_t& key_out) {
  const double q_d = static_cast<double>(q_raw);
  const double m_d = static_cast<double>(m_raw);
  // Reject NaN/Inf and out-of-range states so fallback handles arbitrary
  // inputs.
  if (!(q_d >= -100.0 && q_d <= 32667.0 && m_d >= 0.0 && m_d <= 65535.0)) {
    return false;
  }
  const int64_t q_i = static_cast<int64_t>(q_raw);
  const int64_t m_i = static_cast<int64_t>(m_raw);
  const int64_t q_off = q_i + kChargeOffset;
  if (q_off < 0 || q_off > 32767 || m_i < 0 || m_i > 65535) {
    return false;
  }
  key_out =
      (static_cast<uint32_t>(q_off) << kCsShift) | static_cast<uint32_t>(m_i);
  return true;
}

template <typename CsScalarT>
__global__ void dedup_frames_kernel(const CsScalarT* __restrict__ charge_spin,
                                    int32_t* __restrict__ frame_cs_id,
                                    CsScalarT* __restrict__ u_cs_vals_buf,
                                    int32_t* __restrict__ header,
                                    int64_t nf) {
  constexpr int BLK = 256;
  constexpr uint32_t MASK = kFrameHtCap - 1;
  __shared__ uint32_t smem_ht[kFrameHtCap];
  __shared__ uint32_t smem_rank[kFrameHtCap];
  __shared__ uint32_t smem_keys[kFrameMaxUniq];
  __shared__ int32_t smem_count;
  __shared__ int32_t smem_overflow;

  const int tid = threadIdx.x;
  const int lane = tid & 31;

  for (int i = tid; i < kFrameHtCap; i += BLK) {
    smem_ht[i] = kEmptyKey32;
  }
  if (tid == 0) {
    smem_count = 0;
    smem_overflow = 0;
  }
  __syncthreads();

  for (int64_t f = tid; f < nf; f += BLK) {
    uint32_t key = 0;
    if (!encode_frame_cs_key(charge_spin[2 * f], charge_spin[2 * f + 1], key)) {
      atomicExch(&smem_overflow, 1);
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
      atomicExch(&smem_overflow, 1);
    }
  }
  __syncthreads();

  if (smem_overflow != 0) {
    if (tid == 0) {
      atomicExch(header, 1);
      header[1] = 0;
      header[2] = 0;
      header[3] = 0;
    }
    return;
  }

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
        atomicExch(&smem_overflow, 1);
      }
    }
  }
  __syncthreads();

  const int k_cs = smem_count;
  if (smem_overflow != 0 || k_cs > kFrameMaxUniq) {
    if (tid == 0) {
      atomicExch(header, 1);
      header[1] = 0;
      header[2] = 0;
      header[3] = 0;
    }
    return;
  }

  smem_bitonic_sort_u32<BLK>(smem_keys, k_cs);

  for (int r = tid; r < k_cs; r += BLK) {
    const uint32_t key = smem_keys[r];
    const int64_t u_q = static_cast<int64_t>(key >> kCsShift) - kChargeOffset;
    const int64_t u_m = static_cast<int64_t>(key & 0xFFFFu);
    u_cs_vals_buf[2 * r + 0] = static_cast<CsScalarT>(u_q);
    u_cs_vals_buf[2 * r + 1] = static_cast<CsScalarT>(u_m);
    uint32_t h = hash_u32(key) & MASK;
    for (int step = 0; step < kFrameMaxProbe; ++step) {
      if (smem_ht[h] == key) {
        smem_rank[h] = static_cast<uint32_t>(r);
        break;
      }
      h = (h + 1u) & MASK;
    }
  }
  __syncthreads();

  for (int64_t f = tid; f < nf; f += BLK) {
    uint32_t key = 0;
    encode_frame_cs_key(charge_spin[2 * f], charge_spin[2 * f + 1], key);
    uint32_t h = hash_u32(key) & MASK;
    for (int step = 0; step < kFrameMaxProbe; ++step) {
      if (smem_ht[h] == key) {
        frame_cs_id[f] = static_cast<int32_t>(smem_rank[h]);
        break;
      }
      h = (h + 1u) & MASK;
    }
  }

  if (tid == 0) {
    header[0] = 0;
    header[1] = k_cs;
    header[2] = 0;
    header[3] = 0;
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
  if (cuda::atomic_ref<int32_t, cuda::thread_scope_device>(*header).load(
          cuda::memory_order_relaxed) != 0) {
    return;
  }

  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t i = idx; i < N; i += stride) {
    const int64_t f = node_frame[i];
    if (f < 0 || f >= nf) {
      atomicExch(header, 1);
      continue;
    }
    node_cs_id[i] = static_cast<int64_t>(frame_cs_id[f]);
  }

  for (int64_t e = idx; e < E; e += stride) {
    const int64_t d = dst[e];
    const int64_t p = pair_index[e];
    if (d < 0 || d >= N || p < 0 || p >= kMaxDenseTable) {
      atomicExch(header, 1);
      continue;
    }
    const int64_t f = node_frame[d];
    if (f < 0 || f >= nf) {
      atomicExch(header, 1);
      continue;
    }
    const uint32_t cs = static_cast<uint32_t>(frame_cs_id[f]);
    const uint32_t key = (cs << 16) | static_cast<uint32_t>(p);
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
          // Record each unique key once on first insertion (eliminates HT
          // scan).
          const int32_t pos = atomicAdd(&header[2], 1);
          if (pos < compact_cap) {
            compact_keys[pos] = key;
          } else {
            atomicExch(header, 1);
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
      atomicExch(header, 1);
    }
  }
}

__global__ void sort_and_rank_ht_kernel(
    const uint32_t* __restrict__ compact_keys,
    const uint32_t* __restrict__ ht_keys,
    uint32_t* __restrict__ ht_rank,
    int64_t* __restrict__ u_pair_buf,
    int64_t* __restrict__ u_cs_buf,
    int32_t* __restrict__ header,
    uint32_t ht_mask) {
  if (header[0] != 0) {
    return;
  }

  const int32_t u_cnt = header[2];
  const int tid = threadIdx.x;
  if (u_cnt > kEdgeMaxBlockUniq) {
    if (tid == 0) {
      header[3] = 1;
    }
    return;
  }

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
      const uint32_t key = smem.small_keys[tid];
      u_cs_buf[tid] = static_cast<int64_t>(key >> 16);
      u_pair_buf[tid] = static_cast<int64_t>(key & 0xFFFFu);
      uint32_t h = hash_u32(key) & ht_mask;
      for (int step = 0; step < kEdgeMaxProbe; ++step) {
        if (ht_keys[h] == key) {
          ht_rank[h] = static_cast<uint32_t>(tid);
          break;
        }
        h = (h + 1u) & ht_mask;
      }
    }
    if (tid == 0) {
      header[3] = 0;
    }
    return;
  }

  // Strictly bound key bit-width so padding kEmptyKey32 sorts strictly last.
  const int32_t k_cs = header[1];
  int cs_bits = 1;
  while ((1 << cs_bits) <= k_cs && cs_bits < 16) {
    ++cs_bits;
  }
  const int end_bit = 16 + cs_bits;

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
      const uint32_t key = thread_keys[i];
      u_cs_buf[r] = static_cast<int64_t>(key >> 16);
      u_pair_buf[r] = static_cast<int64_t>(key & 0xFFFFu);
      uint32_t h = hash_u32(key) & ht_mask;
      for (int step = 0; step < kEdgeMaxProbe; ++step) {
        if (ht_keys[h] == key) {
          ht_rank[h] = static_cast<uint32_t>(r);
          break;
        }
        h = (h + 1u) & ht_mask;
      }
    }
  }

  if (tid == 0) {
    header[3] = 0;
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
  if (header != nullptr && (header[0] != 0 || header[3] != 0)) {
    return;
  }
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       e < E; e += stride) {
    const uint32_t cs = static_cast<uint32_t>(node_cs_id[dst[e]]);
    const uint32_t p = static_cast<uint32_t>(pair_index[e]);
    const uint32_t key = (cs << 16) | p;
    uint32_t h = hash_u32(key) & ht_mask;
    for (int step = 0; step < kEdgeMaxProbe; ++step) {
      if (ht_keys[h] == key) {
        edge_uid[e] = static_cast<int64_t>(ht_rank[h]);
        break;
      }
      h = (h + 1u) & ht_mask;
    }
  }
}

__global__ void scatter_sorted_keys_ht_kernel(
    const uint32_t* __restrict__ sorted_keys,
    const uint32_t* __restrict__ ht_keys,
    uint32_t* __restrict__ ht_rank,
    int64_t* __restrict__ u_pair_idx,
    int64_t* __restrict__ u_cs_idx,
    int32_t u_cnt,
    uint32_t ht_mask) {
  const int stride = gridDim.x * blockDim.x;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < u_cnt; r += stride) {
    const uint32_t key = sorted_keys[r];
    u_cs_idx[r] = static_cast<int64_t>(key >> 16);
    u_pair_idx[r] = static_cast<int64_t>(key & 0xFFFFu);
    uint32_t h = hash_u32(key) & ht_mask;
    for (int step = 0; step < kEdgeMaxProbe; ++step) {
      if (ht_keys[h] == key) {
        ht_rank[h] = static_cast<uint32_t>(r);
        break;
      }
      h = (h + 1u) & ht_mask;
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dedup_keys_fallback(const at::Tensor& node_frame,
                    const at::Tensor& dst,
                    const at::Tensor& pair_index,
                    const at::Tensor& charge_spin) {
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

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dedup_keys_cuda(const at::Tensor& node_frame,
                const at::Tensor& dst,
                const at::Tensor& pair_index,
                const at::Tensor& charge_spin) {
  TORCH_CHECK(pair_index.is_cuda(), "pair_index must be a CUDA tensor");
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

  c10::cuda::CUDAGuard device_guard(pair_index.device());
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

  const auto cs_st = charge_spin.scalar_type();
  TORCH_CHECK(cs_st == at::kFloat, "Expected FP32 electronic conditions");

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
  //   [frame_cs_id (nf)] [header (4)]
  const int64_t off_ht_rank = (E > 0) ? ht_cap : 0;
  const int64_t off_compact = (E > 0) ? (2 * ht_cap) : 0;
  const int64_t off_frame_cs =
      (E > 0) ? align16_i64(off_compact + compact_cap) : 0;
  const int64_t off_header = align16_i64(off_frame_cs + nf);
  const int64_t total_u32 = off_header + 4;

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

  // Kernel 1: Frame (Q, M) dedup in 1 CTA.
  dedup_frames_kernel<float>
      <<<1, 256, 0, stream>>>(charge_spin.const_data_ptr<float>(), frame_cs_id,
                              u_cs_vals_buf.data_ptr<float>(), header, nf);

  // Kernel 2: Gather node_cs_id, insert edge keys into HT, and compact unique
  // keys.
  constexpr int BLK = 256;
  const int64_t work_ne = std::max(N, E);
  if (work_ne > 0) {
    const int g2 = adaptive_persistent_blocks(
        node_cs_and_insert_edges_kernel, BLK, 0, (work_ne + BLK - 1) / BLK, 2);
    node_cs_and_insert_edges_kernel<<<g2, BLK, 0, stream>>>(
        nf_ptr, dst_ptr, pi_ptr, frame_cs_id, node_cs_id.data_ptr<int64_t>(),
        ht_keys, compact_keys, header, N, E, nf, ht_mask, compact_cap);
  }

  // Kernels 3 & 4: BlockRadixSort (U <= 4096) + remap edge_uid.
  if (E > 0) {
    sort_and_rank_ht_kernel<<<1, kEdgeSortThreads, 0, stream>>>(
        compact_keys, ht_keys, ht_rank, u_pair_buf.data_ptr<int64_t>(),
        u_cs_buf.data_ptr<int64_t>(), header, ht_mask);
    const int g4 = adaptive_persistent_blocks(remap_edge_uid_kernel, BLK, 0,
                                              (E + BLK - 1) / BLK, 2);
    remap_edge_uid_kernel<<<g4, BLK, 0, stream>>>(
        dst_ptr, pi_ptr, node_cs_id.data_ptr<int64_t>(), ht_keys, ht_rank,
        header, edge_uid.data_ptr<int64_t>(), E, ht_mask);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Single 16-byte D2H sync for [overflow, K_cs, U, need_large_sort].
  int32_t host_hdr[4] = {0, 0, 0, 0};
  C10_CUDA_CHECK(cudaMemcpyAsync(host_hdr, header, sizeof(host_hdr),
                                 cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (host_hdr[0] != 0) {
    return dedup_keys_fallback(node_frame, dst, pair_index, charge_spin);
  }

  const int32_t k_cs = host_hdr[1];
  const int32_t u_cnt = host_hdr[2];
  at::Tensor u_cs_vals = u_cs_vals_buf.narrow(0, 0, k_cs);

  if (E == 0) {
    return std::make_tuple(u_pair_buf, u_cs_buf, edge_uid, u_cs_vals,
                           node_cs_id);
  }

  // Large-U path (U > 4096): compact_keys[0..U) is already collected -> CUB
  // sort.
  if (host_hdr[3] != 0) {
    at::Tensor keys_out = empty_cuda_t({u_cnt}, i32_opts);

    int cs_bits = 1;
    while ((1 << cs_bits) < k_cs && cs_bits < 16) {
      ++cs_bits;
    }
    const int end_bit = 16 + cs_bits;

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

    at::Tensor u_pair_large = empty_cuda_t({u_cnt}, i64_opts);
    at::Tensor u_cs_large = empty_cuda_t({u_cnt}, i64_opts);
    const int gs = adaptive_persistent_blocks(
        scatter_sorted_keys_ht_kernel, BLK, 0, (u_cnt + BLK - 1) / BLK, 2);
    scatter_sorted_keys_ht_kernel<<<gs, BLK, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(keys_out.data_ptr<int32_t>()),
        ht_keys, ht_rank, u_pair_large.data_ptr<int64_t>(),
        u_cs_large.data_ptr<int64_t>(), u_cnt, ht_mask);

    const int gr = adaptive_persistent_blocks(remap_edge_uid_kernel, BLK, 0,
                                              (E + BLK - 1) / BLK, 2);
    remap_edge_uid_kernel<<<gr, BLK, 0, stream>>>(
        dst_ptr, pi_ptr, node_cs_id.data_ptr<int64_t>(), ht_keys, ht_rank,
        /*header=*/nullptr, edge_uid.data_ptr<int64_t>(), E, ht_mask);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(u_pair_large, u_cs_large, edge_uid, u_cs_vals,
                           node_cs_id);
  }

  return std::make_tuple(u_pair_buf.narrow(0, 0, u_cnt),
                         u_cs_buf.narrow(0, 0, u_cnt), edge_uid, u_cs_vals,
                         node_cs_id);
}

TORCH_LIBRARY_FRAGMENT(deepmd_train, m) {
  m.def("dedup_pairs", torch::dispatch(c10::kCUDA, TORCH_FN(dedup_pairs_cuda)));
  m.def("dedup_keys", torch::dispatch(c10::kCUDA, TORCH_FN(dedup_keys_cuda)));
}

}  // namespace
}  // namespace deepmd::training
