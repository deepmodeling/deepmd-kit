// SPDX-License-Identifier: LGPL-3.0-or-later
#if DEEPMD_USE_CUDA
#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_store.cuh>
#elif DEEPMD_USE_ROCM
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#error "GPU neighbor formatting requires CUDA or HIP"
#endif

#include "device.h"
#include "environment/environment.h"
#include "errors.h"
#include "fmt_nlist.h"
#include "prod_env_mat.h"

namespace {

__device__ inline double _sqrt(double x) { return sqrt(x); }
__device__ inline float _sqrt(float x) { return sqrtf(x); }
__device__ inline double _rsqrt(double x) { return rsqrt(x); }
__device__ inline float _rsqrt(float x) { return rsqrtf(x); }

template <int Threads, int Items>
__launch_bounds__(Threads) __global__
    void sort_neighbor_keys(uint_64* keys, uint_64* sorted) {
  using Load =
      cub::BlockLoad<uint_64, Threads, Items, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using Sort = cub::BlockRadixSort<uint_64, Threads, Items>;
  __shared__ union TempStorage {
    typename Load::TempStorage load;
    typename Sort::TempStorage sort;
  } storage;

  // Warp-striped loads are transposed into thread-local blocks. All threads
  // finish loading before the radix sort reuses the same shared memory.
  const int_64 offset = int_64(blockIdx.x) * Threads * Items;
  uint_64 items[Items];
  Load(storage.load).Load(keys + offset, items);
  __syncthreads();
  Sort(storage.sort).SortBlockedToStriped(items);
  cub::StoreDirectStriped<Threads>(threadIdx.x, sorted + offset, items);
}

template <typename FPTYPE>
__device__ inline FPTYPE dev_dot(FPTYPE* arr1, FPTYPE* arr2) {
  return arr1[0] * arr2[0] + arr1[1] * arr2[1] + arr1[2] * arr2[2];
}

template <typename FPTYPE>
__device__ inline uint_64 encoding_nbor_info(const int type,
                                             const FPTYPE dist,
                                             const int index) {
  // The sortable key stores the type in 7 bits, distance in 33 bits
  // (7 integer and 26 fractional bits), and the neighbor index in 24 bits.
  if (type >= 128 || dist >= (FPTYPE)128.0 || index >= (1 << 24)) {
#if DEEPMD_USE_CUDA
    asm("trap;");
#elif DEEPMD_USE_ROCM
    __builtin_trap();
#else
#error "GPU neighbor formatting requires CUDA or HIP"
#endif
  }
  return ((uint_64)type << 57) +
         (uint_64)((double)dist * ((uint_64)1 << 50)) / (1 << 24) * (1 << 24) +
         index;
}

__device__ inline int neighbor_type(uint_64 key) { return key >> 57; }

__device__ inline void decoding_nbor_info(int& type,
                                          int& index,
                                          const uint_64 key) {
  type = neighbor_type(key);
  index = key & 0xFFFFFF;
}

__device__ inline bool is_padding_nbor_info(const uint_64 key) {
  // Empty sort slots are initialized bytewise to 0xff. Compare with that
  // sentinel directly because a full row has a valid key in its final slot.
  return key == static_cast<uint_64>(-1);
}

__global__ void get_i_idx(int* i_idx,
                          const int nloc,
                          const int nframes,
                          const int* ilist) {
  const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nframes * nloc) {
    return;
  }
  const int frame_idx = idx / nloc;
  i_idx[frame_idx * nloc + ilist[idx]] = idx;
}

template <typename FPTYPE>
__global__ void encode_neighbors(uint_64* key,
                                 const FPTYPE* coord,
                                 const int* type,
                                 const int* numneigh,
                                 int** firstneigh,
                                 const float rcut,
                                 const int* i_idx,
                                 const int capacity,
                                 const int nloc,
                                 const int nall) {
  const int_64 idx = blockIdx.x;
  const unsigned int idy = blockIdx.y * blockDim.y + threadIdx.y;
  const int frame_idx = idx / nloc;
  const int atom_idx = idx % nloc;
  const int nlist_row = i_idx[idx];

  const int nsize = numneigh[nlist_row];
  if (idy >= nsize) {
    return;
  }

  const int* nei_idx = firstneigh[nlist_row];
  uint_64* key_in = key + idx * capacity;
  FPTYPE diff[3];
  const int& j_idx = nei_idx[idy];
  const int_64 j_idx_nall = int_64(frame_idx) * nall + j_idx;
  if (type[j_idx_nall] < 0) {
    return;
  }
  const int_64 i_idx_nall = int_64(frame_idx) * nall + atom_idx;
  for (int dd = 0; dd < 3; dd++) {
    diff[dd] = coord[j_idx_nall * 3 + dd] - coord[i_idx_nall * 3 + dd];
  }
  FPTYPE rr = _sqrt(dev_dot(diff, diff));
  if (rr <= rcut) {
    key_in[idy] = encoding_nbor_info(type[j_idx_nall], rr, j_idx);
  }
}

// Each sorted row consists of contiguous type runs followed by padding.
// Only the first entry of a run writes its starting column.
__global__ void find_type_starts(int* starts,
                                 const uint_64* sorted,
                                 int capacity,
                                 int sec_size) {
  const int_64 row = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  const uint_64* keys = sorted + row * capacity;
  if (col >= capacity || is_padding_nbor_info(keys[col])) {
    return;
  }
  const int type = neighbor_type(keys[col]);
  if (col == 0 || type != neighbor_type(keys[col - 1])) {
    starts[row * sec_size + type] = col;
  }
}

__global__ void write_neighbors(int* nlist,
                                int nnei,
                                const uint_64* sorted,
                                int capacity,
                                const int* sec,
                                int sec_size,
                                const int* starts) {
  const int_64 row = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= capacity) {
    return;
  }
  const uint_64 key = sorted[row * capacity + col];
  if (is_padding_nbor_info(key)) {
    return;
  }
  int type, index;
  decoding_nbor_info(type, index, key);
  const int slot = col - starts[row * sec_size + type] + sec[type];
  if (slot < sec[type + 1]) {
    nlist[row * nnei + slot] = index;
  }
}

template <typename FPTYPE>
__global__ void encoding_decoding_nbor_info(uint_64* key,
                                            int* out_type,
                                            int* out_index,
                                            const int* in_type,
                                            const FPTYPE* in_dist,
                                            const int* in_index,
                                            const int size_of_array) {
  const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size_of_array) {
    return;
  }

  key[idx] = encoding_nbor_info(in_type[idx], in_dist[idx], in_index[idx]);
  decoding_nbor_info(out_type[idx], out_index[idx], key[idx]);
}

template <int Capacity, int ItemsPerThread>
void sort_rows(uint_64* keys, uint_64* sorted, int_64 nrows) {
  constexpr int threads = Capacity / ItemsPerThread;
  sort_neighbor_keys<threads, ItemsPerThread><<<nrows, threads>>>(keys, sorted);
}

using RowSort = void (*)(uint_64*, uint_64*, int_64);

// CUB sorts one complete row per block. Select the specialization before
// accessing the caller's scratch buffers, whose stride is the row capacity.
RowSort select_row_sort(int capacity) {
  switch (capacity) {
    case 256:
      return sort_rows<256, 4>;
    case 512:
      return sort_rows<512, 4>;
    case 1024:
      return sort_rows<1024, 8>;
    case 2048:
      return sort_rows<2048, 8>;
    case 4096:
      return sort_rows<4096, 16>;
    default:
      throw deepmd::deepmd_exception_nlist_capacity(
          "Expected a GPU neighbor row capacity of 256, 512, 1024, 2048 or "
          "4096, got " +
          std::to_string(capacity));
  }
}

template <int Components, typename T>
__global__ void compute_env_mat(T* em,
                                T* em_deriv,
                                T* rij,
                                const T* coord,
                                const T* avg,
                                const T* stddev,
                                const int* type,
                                const int* nlist,
                                int nnei,
                                float rmin,
                                float rmax,
                                int nloc,
                                int nall) {
  const int_64 row = blockIdx.x;
  const int_64 frame_start = row / nloc * nall;
  const int_64 center = frame_start + row % nloc;
  const int t = type[center];
  if (t < 0 || threadIdx.x >= nnei) {
    return;
  }
  for (int k = threadIdx.x; k < nnei; k += TPB) {
    const int_64 slot = row * nnei + k;
    const int_64 offset = slot * Components;
    const int_64 stat = (int_64(t) * nnei + k) * Components;
    const int j = nlist[slot];
    if (j < 0) {
      // Empty slots have a zero raw value and derivative.
      for (int c = 0; c < Components; ++c) {
        em[offset + c] = -avg[stat + c] / stddev[stat + c];
      }
      continue;
    }
    T diff[3];
    for (int d = 0; d < 3; ++d) {
      diff[d] = coord[(frame_start + j) * 3 + d] - coord[center * 3 + d];
      rij[slot * 3 + d] = diff[d];
    }
    T value[Components];
    T deriv[Components * 3];
    const T r2 = dev_dot(diff, diff);
    deepmd::environment::evaluate_neighbor<Components>(value, deriv, diff, r2,
                                                       _rsqrt(r2), rmin, rmax);
    for (int c = 0; c < Components; ++c) {
      em[offset + c] = (value[c] - avg[stat + c]) / stddev[stat + c];
      for (int d = 0; d < 3; ++d) {
        em_deriv[(offset + c) * 3 + d] = deriv[c * 3 + d] / stddev[stat + c];
      }
    }
  }
}

}  // namespace

namespace deepmd {

template <typename FPTYPE>
void format_nbor_list_gpu(int* nlist,
                          const FPTYPE* coord,
                          const int* type,
                          const deepmd::InputNlist& gpu_inlist,
                          int* array_int,
                          uint_64* array_longlong,
                          const int max_nbor_size,
                          const int nloc,
                          const int nall,
                          const int nframes,
                          const float rcut,
                          const std::vector<int> sec) {
  const RowSort sort = select_row_sort(max_nbor_size);
  const int_64 nrows = int_64(nframes) * nloc;
  const int nnei = sec.back();
  if (nrows == 0 || nnei == 0) {
    return;
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  int* sec_dev = array_int;
  int* starts = sec_dev + sec.size();
  int* i_idx = starts + nrows * sec.size();
  uint_64* keys = array_longlong;
  uint_64* sorted = keys + nrows * max_nbor_size;
  DPErrcheck(gpuMemset(nlist, -1, sizeof(int) * nrows * nnei));
  DPErrcheck(gpuMemset(keys, 0xff, sizeof(uint_64) * nrows * max_nbor_size));
  DPErrcheck(gpuMemcpy(sec_dev, sec.data(), sizeof(int) * sec.size(),
                       gpuMemcpyHostToDevice));

  constexpr int threads = 256;
  const dim3 grid(nrows, max_nbor_size / threads);
  get_i_idx<<<(nrows + threads - 1) / threads, threads>>>(i_idx, nloc, nframes,
                                                          gpu_inlist.ilist);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());

  encode_neighbors<<<grid, dim3(1, threads)>>>(
      keys, coord, type, gpu_inlist.numneigh, gpu_inlist.firstneigh, rcut,
      i_idx, max_nbor_size, nloc, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  sort(keys, sorted, nrows);
  nborErrcheck(gpuGetLastError());
  nborErrcheck(gpuDeviceSynchronize());

  find_type_starts<<<grid, threads>>>(starts, sorted, max_nbor_size,
                                      sec.size());
  write_neighbors<<<grid, threads>>>(nlist, nnei, sorted, max_nbor_size,
                                     sec_dev, sec.size(), starts);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

namespace {

template <int Components, typename T>
void produce_environment(T* em,
                         T* em_deriv,
                         T* rij,
                         int* nlist,
                         const T* coord,
                         const int* type,
                         const int* selection_type,
                         const InputNlist& inlist,
                         int* array_int,
                         uint_64* array_longlong,
                         int max_nbor_size,
                         const T* avg,
                         const T* stddev,
                         int nloc,
                         int nall,
                         int nframes,
                         float rcut,
                         float rcut_smth,
                         const std::vector<int>& sec) {
  format_nbor_list_gpu(nlist, coord, selection_type, inlist, array_int,
                       array_longlong, max_nbor_size, nloc, nall, nframes, rcut,
                       sec);
  const int nnei = sec.back();
  const int_64 nrows = int_64(nframes) * nloc;
  if (nrows == 0 || nnei == 0) {
    return;
  }
  const size_t bytes = sizeof(T) * nrows * nnei;
  DPErrcheck(gpuMemset(em, 0, bytes * Components));
  DPErrcheck(gpuMemset(em_deriv, 0, bytes * Components * 3));
  DPErrcheck(gpuMemset(rij, 0, bytes * 3));
  compute_env_mat<Components><<<nrows, TPB>>>(em, em_deriv, rij, coord, avg,
                                              stddev, type, nlist, nnei,
                                              rcut_smth, rcut, nloc, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace

template <typename FPTYPE>
void prod_env_mat_a_gpu(FPTYPE* em,
                        FPTYPE* em_deriv,
                        FPTYPE* rij,
                        int* nlist,
                        const FPTYPE* coord,
                        const int* type,
                        const InputNlist& gpu_inlist,
                        int* array_int,
                        uint_64* array_longlong,
                        const int max_nbor_size,
                        const FPTYPE* avg,
                        const FPTYPE* std,
                        const int nloc,
                        const int nall,
                        const int nframes,
                        const float rcut,
                        const float rcut_smth,
                        const std::vector<int> sec,
                        const int* f_type) {
  produce_environment<4>(em, em_deriv, rij, nlist, coord, type,
                         f_type ? f_type : type, gpu_inlist, array_int,
                         array_longlong, max_nbor_size, avg, std, nloc, nall,
                         nframes, rcut, rcut_smth, sec);
}

template <typename FPTYPE>
void prod_env_mat_r_gpu(FPTYPE* em,
                        FPTYPE* em_deriv,
                        FPTYPE* rij,
                        int* nlist,
                        const FPTYPE* coord,
                        const int* type,
                        const InputNlist& gpu_inlist,
                        int* array_int,
                        uint_64* array_longlong,
                        const int max_nbor_size,
                        const FPTYPE* avg,
                        const FPTYPE* std,
                        const int nloc,
                        const int nall,
                        const int nframes,
                        const float rcut,
                        const float rcut_smth,
                        const std::vector<int> sec) {
  produce_environment<1>(em, em_deriv, rij, nlist, coord, type, type,
                         gpu_inlist, array_int, array_longlong, max_nbor_size,
                         avg, std, nloc, nall, nframes, rcut, rcut_smth, sec);
}

template <typename FPTYPE>
void test_encoding_decoding_nbor_info_gpu(uint_64* key,
                                          int* out_type,
                                          int* out_index,
                                          const int* in_type,
                                          const FPTYPE* in_dist,
                                          const int* in_index,
                                          const int size_of_array) {
  const int nblock = (size_of_array + TPB - 1) / TPB;
  encoding_decoding_nbor_info<<<nblock, TPB>>>(
      key, out_type, out_index, in_type, in_dist, in_index, size_of_array);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template void prod_env_mat_a_gpu<float>(float* em,
                                        float* em_deriv,
                                        float* rij,
                                        int* nlist,
                                        const float* coord,
                                        const int* type,
                                        const InputNlist& gpu_inlist,
                                        int* array_int,
                                        unsigned long long* array_longlong,
                                        const int max_nbor_size,
                                        const float* avg,
                                        const float* std,
                                        const int nloc,
                                        const int nall,
                                        const int nframes,
                                        const float rcut,
                                        const float rcut_smth,
                                        const std::vector<int> sec,
                                        const int* f_type);
template void prod_env_mat_a_gpu<double>(double* em,
                                         double* em_deriv,
                                         double* rij,
                                         int* nlist,
                                         const double* coord,
                                         const int* type,
                                         const InputNlist& gpu_inlist,
                                         int* array_int,
                                         unsigned long long* array_longlong,
                                         const int max_nbor_size,
                                         const double* avg,
                                         const double* std,
                                         const int nloc,
                                         const int nall,
                                         const int nframes,
                                         const float rcut,
                                         const float rcut_smth,
                                         const std::vector<int> sec,
                                         const int* f_type);
template void prod_env_mat_r_gpu<float>(float* em,
                                        float* em_deriv,
                                        float* rij,
                                        int* nlist,
                                        const float* coord,
                                        const int* type,
                                        const InputNlist& gpu_inlist,
                                        int* array_int,
                                        unsigned long long* array_longlong,
                                        const int max_nbor_size,
                                        const float* avg,
                                        const float* std,
                                        const int nloc,
                                        const int nall,
                                        const int nframes,
                                        const float rcut,
                                        const float rcut_smth,
                                        const std::vector<int> sec);
template void prod_env_mat_r_gpu<double>(double* em,
                                         double* em_deriv,
                                         double* rij,
                                         int* nlist,
                                         const double* coord,
                                         const int* type,
                                         const InputNlist& gpu_inlist,
                                         int* array_int,
                                         unsigned long long* array_longlong,
                                         const int max_nbor_size,
                                         const double* avg,
                                         const double* std,
                                         const int nloc,
                                         const int nall,
                                         const int nframes,
                                         const float rcut,
                                         const float rcut_smth,
                                         const std::vector<int> sec);
template void format_nbor_list_gpu<float>(int* nlist,
                                          const float* coord,
                                          const int* type,
                                          const deepmd::InputNlist& gpu_inlist,
                                          int* array_int,
                                          uint_64* array_longlong,
                                          const int max_nbor_size,
                                          const int nloc,
                                          const int nall,
                                          const int nframes,
                                          const float rcut,
                                          const std::vector<int> sec);
template void format_nbor_list_gpu<double>(int* nlist,
                                           const double* coord,
                                           const int* type,
                                           const deepmd::InputNlist& gpu_inlist,
                                           int* array_int,
                                           uint_64* array_longlong,
                                           const int max_nbor_size,
                                           const int nloc,
                                           const int nall,
                                           const int nframes,
                                           const float rcut,
                                           const std::vector<int> sec);
template void test_encoding_decoding_nbor_info_gpu(uint_64* key,
                                                   int* out_type,
                                                   int* out_index,
                                                   const int* in_type,
                                                   const float* in_dist,
                                                   const int* in_index,
                                                   const int size_of_array);
template void test_encoding_decoding_nbor_info_gpu(uint_64* key,
                                                   int* out_type,
                                                   int* out_index,
                                                   const int* in_type,
                                                   const double* in_dist,
                                                   const int* in_index,
                                                   const int size_of_array);
}  // namespace deepmd
