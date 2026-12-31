// SPDX-License-Identifier: LGPL-3.0-or-later
#if DEEPMD_USE_CUDA
#include <cub/block/block_scan.cuh>
#elif DEEPMD_USE_ROCM
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#error "GPU neighbor list construction requires CUDA or HIP."
#endif

#include <algorithm>
#include <vector>

#include "device.h"
#include "geometry/neighbors.h"
#include "neighbor_list.h"
#include "utilities.h"

struct BlockPrefix {
  int running_total = 0;

  // The first warp maintains the prefix. Lane zero seeds the block scan.
  __device__ int operator()(int block_aggregate) {
    int old_prefix = running_total;
    running_total += block_aggregate;
    return old_prefix;
  }
};

template <int THREADS_PER_BLOCK>
__global__ void parallel_prefix_scan(int* numneigh,
                                     int* nei_order,
                                     const int* temp_nlist,
                                     const int mem_size,
                                     const int nall) {
  using BlockScan = cub::BlockScan<int, THREADS_PER_BLOCK>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  BlockPrefix prefix_op;

  // Each thread scans one candidate per iteration. The callback carries
  // the prefix across iterations. All threads must enter the collectives,
  // including those past the end of a partially filled tail segment.
  const int_64 block_offset = int_64(blockIdx.x) * mem_size;
  for (int_64 base = 0; base < nall; base += THREADS_PER_BLOCK) {
    const int_64 ii = base + threadIdx.x;
    int i_data = ii < nall ? temp_nlist[block_offset + ii] : -1;
    int o_data = i_data == -1 ? 0 : 1;

    BlockScan(temp_storage).ExclusiveSum(o_data, o_data, prefix_op);

    __syncthreads();
    if (ii < nall && i_data != -1) {
      nei_order[block_offset + ii] = o_data;
    }
    if (ii == nall - 1) {
      o_data += i_data == -1 ? 0 : 1;
      numneigh[blockIdx.x] = o_data;
    }
  }
}

template <typename FPTYPE>
__global__ void build_nlist(int* ilist,
                            int* temp_nlist,
                            const FPTYPE* c_cpy,
                            const int* type,
                            const FPTYPE rcut2,
                            const int nloc,
                            const int nall,
                            const int mem_size) {
  const unsigned int row_idx = blockIdx.x;
  const unsigned int atom_idx = row_idx % nloc;
  const unsigned int frame_idx = row_idx / nloc;
  const unsigned int neighbor_idx = blockIdx.y * blockDim.y + threadIdx.y;
  if (neighbor_idx < nall) {
    int* neighbor_row = temp_nlist + int_64(row_idx) * mem_size;
    if (neighbor_idx == atom_idx) {
      ilist[row_idx] = atom_idx;
    } else {
      const int_64 frame_offset = int_64(frame_idx) * nall;
      if (type != NULL && (type[frame_offset + atom_idx] < 0 ||
                           type[frame_offset + neighbor_idx] < 0)) {
        return;
      }
      const FPTYPE* frame_coord = c_cpy + int_64(frame_idx) * nall * 3;
      const FPTYPE* ccoord = frame_coord + int_64(atom_idx) * 3;
      const FPTYPE* ncoord = frame_coord + int_64(neighbor_idx) * 3;
      FPTYPE diff[3];
      for (int kk = 0; kk < 3; kk++) {
        diff[kk] = ccoord[kk] - ncoord[kk];
      }
      FPTYPE r2 = deepmd::dot3(diff, diff);
      if (r2 < rcut2) {
        neighbor_row[neighbor_idx] = neighbor_idx;
      }
    }
  }
}

__global__ void fill_nlist(int** firstneigh,
                           const int* temp_nlist,
                           const int* nei_order,
                           const int mem_size,
                           const int nall) {
  const unsigned int atom_idx = blockIdx.x;
  const unsigned int neighbor_idx = blockIdx.y * blockDim.y + threadIdx.y;
  if (neighbor_idx < nall) {
    const int_64 slot = int_64(atom_idx) * mem_size + neighbor_idx;
    const int nei = temp_nlist[slot];
    if (nei != -1) {
      firstneigh[atom_idx][nei_order[slot]] = nei;
    }
  }
}

__global__ void map_nlist(int* nlist,
                          const int* nlist_map,
                          const int nloc,
                          const int nnei) {
  int atom_idx = blockIdx.x;
  int nei_idx = blockIdx.y * blockDim.y + threadIdx.y;
  if (nei_idx >= nnei) {
    return;
  }
  const int_64 nlist_idx = int_64(atom_idx) * nnei + nei_idx;
  int nlist_item = nlist[nlist_idx];
  if (nlist_item != -1) {
    nlist[nlist_idx] = nlist_map[nlist_item];
  }
}

__global__ void map_nei_info(int* nlist,
                             int* ntype,
                             bool* nmask,
                             const int* type,
                             const int* nlist_map,
                             const int nnei,
                             const int ntypes) {
  const int column = blockIdx.y * blockDim.y + threadIdx.y;
  if (column >= nnei) {
    return;
  }
  const int_64 slot = int_64(blockIdx.x) * nnei + column;
  int neighbor = nlist[slot];
  if (neighbor == -1) {
    ntype[slot] = ntypes;
    return;
  }
  if (nlist_map) {
    neighbor = nlist_map[neighbor];
    nlist[slot] = neighbor;
  }
  ntype[slot] = type[neighbor];
  nmask[slot] = true;
}

namespace deepmd {
template <typename FPTYPE>
int build_nlist_gpu(InputNlist& nlist,
                    int* max_list_size,
                    int* nlist_data,
                    const FPTYPE* c_cpy,
                    const int& nloc,
                    const int& nall,
                    const int& mem_size,
                    const float& rcut,
                    const int& nframes,
                    const int* type) {
  if (mem_size < nall) {
    return 1;
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  nlist.inum = neighbor_row_count(nframes, nloc);
  const int_64 nrows = nlist.inum;
  if (nrows == 0) {
    *max_list_size = 0;
    return 0;
  }
  if (nall <= 0) {
    std::vector<int> centers(nrows);
    for (int_64 row = 0; row < nrows; ++row) {
      centers[row] = static_cast<int>(row % nloc);
    }
    memcpy_host_to_device(nlist.ilist, centers);
    DPErrcheck(gpuMemset(nlist.numneigh, 0, sizeof(int) * nrows));
    *max_list_size = 0;
    return 0;
  }
  const int nblock = (nall - 1) / TPB + 1;
  int* ilist = nlist.ilist;
  int* numneigh = nlist.numneigh;
  int** firstneigh = nlist.firstneigh;
  DPErrcheck(gpuMemset(nlist_data, -1, sizeof(int) * 2 * nrows * mem_size));
  int* temp_nlist = nlist_data;  // nrows*mem_size
  int* nei_order = temp_nlist + nrows * mem_size;
  const FPTYPE rcut2 = FPTYPE(rcut) * rcut;

  dim3 block_grid(nrows, nblock);
  dim3 thread_grid(1, TPB);
  build_nlist<<<block_grid, thread_grid>>>(ilist, temp_nlist, c_cpy, type,
                                           rcut2, nloc, nall, mem_size);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  parallel_prefix_scan<TPB>
      <<<nrows, TPB>>>(numneigh, nei_order, temp_nlist, mem_size, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  fill_nlist<<<block_grid, thread_grid>>>(firstneigh, temp_nlist, nei_order,
                                          mem_size, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  std::vector<int> counts(nrows);
  memcpy_device_to_host(numneigh, counts);
  *max_list_size = *std::max_element(counts.begin(), counts.end());
  return 0;
}

void use_nlist_map(int* nlist,
                   const int* nlist_map,
                   const int nloc,
                   const int nnei) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  int nblock = (nnei + TPB - 1) / TPB;
  dim3 block_grid(nloc, nblock);
  dim3 thread_grid(1, TPB);
  map_nlist<<<block_grid, thread_grid>>>(nlist, nlist_map, nloc, nnei);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

void use_nei_info_gpu(int* nlist,
                      int* ntype,
                      bool* nmask,
                      const int* type,
                      const int* nlist_map,
                      const int nloc,
                      const int nnei,
                      const int ntypes,
                      const bool b_nlist_map) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  int nblock = (nnei + TPB - 1) / TPB;
  dim3 block_grid(nloc, nblock);
  dim3 thread_grid(1, TPB);
  DPErrcheck(gpuMemset(ntype, 0, sizeof(int) * nloc * nnei));
  DPErrcheck(gpuMemset(nmask, 0, sizeof(bool) * nloc * nnei));
  map_nei_info<<<block_grid, thread_grid>>>(nlist, ntype, nmask, type,
                                            b_nlist_map ? nlist_map : nullptr,
                                            nnei, ntypes);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template int build_nlist_gpu<float>(InputNlist& nlist,
                                    int* max_list_size,
                                    int* nlist_data,
                                    const float* c_cpy,
                                    const int& nloc,
                                    const int& nall,
                                    const int& mem_size,
                                    const float& rcut,
                                    const int& nframes,
                                    const int* type);
template int build_nlist_gpu<double>(InputNlist& nlist,
                                     int* max_list_size,
                                     int* nlist_data,
                                     const double* c_cpy,
                                     const int& nloc,
                                     const int& nall,
                                     const int& mem_size,
                                     const float& rcut,
                                     const int& nframes,
                                     const int* type);

__global__ void map_filter_ftype(int* ftype_out,
                                 const int* ftype_in,
                                 const int nloc) {
  int ii = blockIdx.x * blockDim.x + threadIdx.x;
  if (ii < nloc) {
    ftype_out[ii] = ftype_in[ii] >= 0 ? 0 : -1;
  }
}

void filter_ftype_gpu(int* ftype_out, const int* ftype_in, const int nloc) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  if (nloc <= 0) {
    return;
  }
  int nblock = (nloc + TPB - 1) / TPB;
  map_filter_ftype<<<nblock, TPB>>>(ftype_out, ftype_in, nloc);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace deepmd
