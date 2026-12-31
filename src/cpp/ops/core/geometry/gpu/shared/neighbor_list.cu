// SPDX-License-Identifier: LGPL-3.0-or-later
#if DEEPMD_USE_CUDA
#include <cub/block/block_scan.cuh>
#elif DEEPMD_USE_ROCM
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#error "GPU neighbor list construction requires CUDA or HIP."
#endif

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

// Each block compacts one row in atom order. The running prefix carries
// across tiles so that no frame-sized matrix of candidates or ranks is needed.
template <typename T>
__global__ void build_nlist(int* ilist,
                            int* numneigh,
                            int** firstneigh,
                            int* maximum,
                            const T* coord,
                            const int* type,
                            T cutoff2,
                            int nloc,
                            int nall) {
  using Scan = cub::BlockScan<int, TPB>;
  __shared__ typename Scan::TempStorage storage;
  const int row = blockIdx.x;
  const int atom = row % nloc;
  const int_64 offset = int_64(row / nloc) * nall;
  if (threadIdx.x == 0) {
    ilist[row] = atom;
  }
  if (atom >= nall || (type && type[offset + atom] < 0)) {
    if (threadIdx.x == 0) {
      numneigh[row] = 0;
    }
    return;
  }
  const T* center = coord + 3 * (offset + atom);
  BlockPrefix prefix;
  for (int_64 base = 0; base < nall; base += TPB) {
    const int_64 j = base + threadIdx.x;
    bool keep = j < nall && j != atom && (!type || type[offset + j] >= 0);
    if (keep) {
      const T* neighbor = coord + 3 * (offset + j);
      T diff[3];
      for (int d = 0; d < 3; ++d) {
        diff[d] = center[d] - neighbor[d];
      }
      keep = deepmd::dot3(diff, diff) < cutoff2;
    }
    int rank;
    Scan(storage).ExclusiveSum(int(keep), rank, prefix);
    __syncthreads();
    if (keep) {
      firstneigh[row][rank] = static_cast<int>(j);
    }
  }
  if (threadIdx.x == 0) {
    numneigh[row] = prefix.running_total;
    atomicMax(maximum, prefix.running_total);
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
  if (nall > 0) {
    DPErrcheck(gpuMemset(nlist_data, 0, sizeof(int)));
  }
  build_nlist<<<nrows, TPB>>>(nlist.ilist, nlist.numneigh, nlist.firstneigh,
                              nlist_data, c_cpy, type, FPTYPE(rcut) * rcut,
                              nloc, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  if (nall > 0) {
    memcpy_device_to_host(nlist_data, max_list_size, 1);
  } else {
    *max_list_size = 0;
  }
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
