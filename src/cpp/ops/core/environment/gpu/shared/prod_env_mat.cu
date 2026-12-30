// SPDX-License-Identifier: LGPL-3.0-or-later
#if DEEPMD_USE_CUDA
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_store.cuh>
#elif DEEPMD_USE_ROCM
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#error "GPU neighbor formatting requires CUDA or HIP"
#endif

#include <iterator>
#include <string>

#include "device.h"
#include "environment/environment.h"
#include "errors.h"
#include "fmt_nlist.h"
#include "prod_env_mat.h"
#include "utilities.h"

namespace {

__device__ inline double _sqrt(double x) { return sqrt(x); }
__device__ inline float _sqrt(float x) { return sqrtf(x); }
__device__ inline double _rsqrt(double x) { return rsqrt(x); }
__device__ inline float _rsqrt(float x) { return rsqrtf(x); }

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

template <typename T>
struct Candidates {
  const T* coord;
  const int* type;
  const int* ilist;
  const int* numneigh;
  int* const* firstneigh;
  int mask;
  float rcut;
  int nloc;
  int nall;
};

// Each block reads one input row. A valid type, distance and index can set
// every bit of the key, so the selected count defines the padding boundary.
template <int Threads, int Items, typename T>
__launch_bounds__(Threads) __global__
    void sort_neighbor_keys(Candidates<T> input, uint_64* sorted, int* counts) {
  using Reduce = cub::BlockReduce<int, Threads>;
  using Sort = cub::BlockRadixSort<uint_64, Threads, Items>;
  __shared__ union TempStorage {
    typename Reduce::TempStorage reduce;
    typename Sort::TempStorage sort;
  } storage;
  const int row = blockIdx.x;
  const int frame = row / input.nloc;
  const int center = input.ilist[row];
  const int_64 offset = int_64(frame) * input.nall;
  const int_64 output = int_64(frame) * input.nloc + center;
  const T* origin = input.coord + 3 * (offset + center);
  const int* neighbors = input.firstneigh[row];
  const int size = input.numneigh[row];
  uint_64 keys[Items];
  int valid = 0;
#pragma unroll
  for (int k = 0; k < Items; ++k) {
    keys[k] = static_cast<uint_64>(-1);
    const int column = k * Threads + threadIdx.x;
    if (column >= size) {
      continue;
    }
    const int j = neighbors[column] & input.mask;
    const int type = input.type[offset + j];
    if (type < 0) {
      continue;
    }
    const T* pos = input.coord + 3 * (offset + j);
    const T diff[] = {pos[0] - origin[0], pos[1] - origin[1],
                      pos[2] - origin[2]};
    const T distance = _sqrt(deepmd::dot3(diff, diff));
    if (distance <= input.rcut) {
      keys[k] = encoding_nbor_info(type, distance, j);
      ++valid;
    }
  }
  const int count = Reduce(storage.reduce).Sum(valid);
  if (threadIdx.x == 0) {
    counts[output] = count;
  }
  __syncthreads();
  Sort(storage.sort).SortBlockedToStriped(keys);
  cub::StoreDirectStriped<Threads>(threadIdx.x,
                                   sorted + output * Threads * Items, keys);
}

// Each sorted row consists of contiguous type runs followed by padding.
// Only the first entry of a run writes its starting column.
__global__ void find_type_starts(int* starts,
                                 const uint_64* sorted,
                                 const int* counts,
                                 int capacity,
                                 int sec_size) {
  const int_64 row = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  const uint_64* keys = sorted + row * capacity;
  if (col >= counts[row]) {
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
                                const int* counts,
                                int capacity,
                                const int* sec,
                                int sec_size,
                                const int* starts) {
  const int_64 row = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= counts[row]) {
    return;
  }
  const uint_64 key = sorted[row * capacity + col];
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

template <typename T, int Capacity, int ItemsPerThread>
void sort_rows(Candidates<T> input,
               uint_64* sorted,
               int* counts,
               int_64 nrows) {
  constexpr int threads = Capacity / ItemsPerThread;
  sort_neighbor_keys<threads, ItemsPerThread>
      <<<nrows, threads>>>(input, sorted, counts);
}

template <typename T>
using RowSort = void (*)(Candidates<T>, uint_64*, int*, int_64);

// CUB sorts one complete row per block. Select the specialization before
// accessing the caller's scratch buffers, whose stride is the row capacity.
template <typename T>
RowSort<T> select_row_sort(int capacity) {
  constexpr auto& sizes = deepmd::NeighborSortWorkspace::capacities;
  static constexpr RowSort<T> sorts[] = {
      sort_rows<T, sizes[0], 4>, sort_rows<T, sizes[1], 4>,
      sort_rows<T, sizes[2], 8>, sort_rows<T, sizes[3], 8>,
      sort_rows<T, sizes[4], 16>};
  static_assert(std::size(sorts) == std::size(sizes));
  for (std::size_t i = 0; i < std::size(sizes); ++i) {
    if (capacity == sizes[i]) {
      return sorts[i];
    }
  }
  std::string choices;
  for (int size : sizes) {
    choices += std::to_string(size) + ", ";
  }
  throw deepmd::deepmd_exception_nlist_capacity(
      "Expected a GPU neighbor row capacity of " + choices + "got " +
      std::to_string(capacity));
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
    const T r2 = deepmd::dot3(diff, diff);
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
  const auto sort = select_row_sort<FPTYPE>(max_nbor_size);
  const int_64 nrows = int_64(nframes) * nloc;
  const int nnei = sec.back();
  if (nrows == 0 || nnei == 0) {
    return;
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const NeighborSortWorkspace layout(nframes, nloc, sec.size(), max_nbor_size);
  int* sec_dev = array_int;
  int* starts = array_int + layout.starts;
  int* counts = array_int + layout.counts;
  uint_64* sorted = array_longlong;
  DPErrcheck(gpuMemset(nlist, -1, sizeof(int) * nrows * nnei));
  DPErrcheck(gpuMemcpy(sec_dev, sec.data(), sizeof(int) * sec.size(),
                       gpuMemcpyHostToDevice));

  const Candidates<FPTYPE> input{coord,
                                 type,
                                 gpu_inlist.ilist,
                                 gpu_inlist.numneigh,
                                 gpu_inlist.firstneigh,
                                 gpu_inlist.mask,
                                 rcut,
                                 nloc,
                                 nall};
  sort(input, sorted, counts, nrows);
  nborErrcheck(gpuGetLastError());

  constexpr int threads = 256;
  const dim3 grid(nrows, max_nbor_size / threads);
  find_type_starts<<<grid, threads>>>(starts, sorted, counts, max_nbor_size,
                                      sec.size());
  write_neighbors<<<grid, threads>>>(nlist, nnei, sorted, counts, max_nbor_size,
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
