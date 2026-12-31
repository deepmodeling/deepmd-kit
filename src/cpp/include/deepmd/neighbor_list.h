// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cassert>
#include <iterator>
#include <vector>

#include "SimulationRegion.h"
#include "region.h"
#include "utilities.h"

namespace deepmd {

/**
 * @brief Neighbor rows and an optional halo exchange plan.
 *
 * For each row r, ilist[r] identifies the center and firstneigh[r] stores
 * numneigh[r] entries, including padding. Row numbers can differ from atom
 * indices. An entry of -1 denotes padding. Decode every other entry with
 * entry & mask, including negative entries with high flag bits set.
 * Host constructors borrow all arrays and the communicator.
 *
 * Distributed evaluations require finite coordinates for every retained
 * local and ghost site on every rank, including steps that reuse the list.
 * An individual rank cannot reject a frame while peers enter an exchange.
 */
struct InputNlist {
  int inum = 0;
  int* ilist = nullptr;
  int* numneigh = nullptr;
  int** firstneigh = nullptr;

  // Each swap sends sendlist entries and receives a contiguous range
  // beginning at firstrecv. The source and destination ranks can differ.
  int nswap = 0;
  int* sendnum = nullptr;
  int* recvnum = nullptr;
  int* firstrecv = nullptr;
  int** sendlist = nullptr;
  int* sendproc = nullptr;
  int* recvproc = nullptr;
  void* world = nullptr;
  int mask = 0xFFFFFFFF;
  /// Owner index for each of the nall sites, including ghosts.
  int* mapping = nullptr;
  /// Pass the communicator size as nprocs_ to the communication constructor.
  /// Use nprocs to identify distributed runs. Single-rank spin simulations
  /// can also have swaps.
  int nprocs = 1;

  InputNlist() = default;
  InputNlist(int inum_, int* ilist_, int* numneigh_, int** firstneigh_)
      : inum(inum_),
        ilist(ilist_),
        numneigh(numneigh_),
        firstneigh(firstneigh_) {}
  InputNlist(int inum_,
             int* ilist_,
             int* numneigh_,
             int** firstneigh_,
             int nswap,
             int* sendnum,
             int* recvnum,
             int* firstrecv,
             int** sendlist,
             int* sendproc,
             int* recvproc,
             void* world,
             int nprocs_ = 1)
      : inum(inum_),
        ilist(ilist_),
        numneigh(numneigh_),
        firstneigh(firstneigh_),
        nswap(nswap),
        sendnum(sendnum),
        recvnum(recvnum),
        firstrecv(firstrecv),
        sendlist(sendlist),
        sendproc(sendproc),
        recvproc(recvproc),
        world(world),
        nprocs(nprocs_) {}
  ~InputNlist() {}

#if defined(__CUDACC__) || defined(__HIPCC__)
  __host__ __device__
#endif
      static int decode(int entry, int mask) {
    return entry == -1 ? -1 : entry & mask;
  }

  void set_mask(int mask_) { mask = mask_; }
  void set_mapping(int* mapping_) { mapping = mapping_; }
};

/**
 * @brief Borrow neighbor rows and assign centers in input order.
 *
 * Allocate ilist, numneigh and firstneigh for from_nlist.size() rows.
 * Keep the rows alive at stable addresses while using the list. Empty
 * rows may have null pointers.
 */
void convert_nlist(InputNlist& to_nlist,
                   std::vector<std::vector<int>>& from_nlist);

/// Return the maximum number of neighbors in any row.
int max_numneigh(const InputNlist& to_nlist);

// Both builders write nframes * nloc rows. Row frame * nloc + i holds
// neighbors of local atom i in that frame, with capacity mem_size. Coordinates
// have shape (nframes, nall, 3), including ghosts. Optional types have shape
// (nframes, nall). A negative type on either atom excludes the pair.
// Success returns 0 and sets max_list_size to the largest row length.
//
// The CPU builder returns 1 on overflow and sets max_list_size to the
// neighbor count of the first row that exceeds mem_size.
template <typename FPTYPE>
int build_nlist_cpu(InputNlist& nlist,
                    int* max_list_size,
                    const FPTYPE* c_cpy,
                    const int& nloc,
                    const int& nall,
                    const int& mem_size,
                    const float& rcut,
                    const int& nframes = 1,
                    const int* type = nullptr);

// The CPU and GPU routines fill ntype and nmask for nlist. All three have
// shape (nloc, nnei). Padding uses index -1, type ntypes and a false mask.
// With b_nlist_map enabled, replace valid indices in place using nlist_map
// before looking up their types.
void use_nei_info_cpu(int* nlist,
                      int* ntype,
                      bool* nmask,
                      const int* type,
                      const int* nlist_map,
                      const int nloc,
                      const int nnei,
                      const int ntypes,
                      const bool b_nlist_map);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
/// Return the largest row length. Throw deepmd_exception_nlist_capacity
/// if any row exceeds row_capacity.
int validate_nlist_gpu_capacity(const InputNlist& nlist,
                                const int row_capacity);

/// Pass an empty output list and release its device arrays exactly once
/// with free_nlist_gpu_device before reuse. The caller owns gpu_memory. Keep
/// its cpu_nlist.inum * max_nbor_size device integers valid while using the
/// list. A row exceeding max_nbor_size raises deepmd_exception_nlist_capacity.
void convert_nlist_gpu_device(InputNlist& gpu_nlist,
                              InputNlist& cpu_nlist,
                              int*& gpu_memory,
                              const int& max_nbor_size);

/// Release only the device index, count and row-pointer arrays.
void free_nlist_gpu_device(InputNlist& gpu_nlist);

void use_nlist_map(int* nlist,
                   const int* nlist_map,
                   const int nloc,
                   const int nnei);

// Provide mem_size >= nall and one device integer in nlist_data when
// nall and the row count are nonzero. The function returns 1 if mem_size
// < nall. On success the device rows and host max_list_size are ready.
template <typename FPTYPE>
int build_nlist_gpu(InputNlist& nlist,
                    int* max_list_size,
                    int* nlist_data,
                    const FPTYPE* c_cpy,
                    const int& nloc,
                    const int& nall,
                    const int& mem_size,
                    const float& rcut,
                    const int& nframes = 1,
                    const int* type = nullptr);

/**
 * @brief Filter the fake atom type.
 * @details If >=0, set to 0; if <0, set to -1.
 * @param ftype_out The output filtered atom type.
 * @param ftype_in The input atom type.
 * @param nloc The number of atoms.
 */
void filter_ftype_gpu(int* ftype_out, const int* ftype_in, const int nloc);

/// Apply the use_nei_info_cpu layout and mapping rules to device arrays.
void use_nei_info_gpu(int* nlist,
                      int* ntype,
                      bool* nmask,
                      const int* type,
                      const int* nlist_map,
                      const int nloc,
                      const int nnei,
                      const int ntypes,
                      const bool b_nlist_map);

#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd

// Construct two neighbor lists on an extended grid.
void build_nlist(std::vector<std::vector<int>>& nlist0,
                 std::vector<std::vector<int>>& nlist1,
                 const std::vector<double>& coord,
                 const int& nloc,
                 const double& rc0,
                 const double& rc1,
                 const std::vector<int>& nat_stt_,
                 const std::vector<int>& nat_end_,
                 const std::vector<int>& ext_stt_,
                 const std::vector<int>& ext_end_,
                 const SimulationRegion<double>& region,
                 const std::vector<int>& global_grid);

// Build two strict-cutoff periodic neighbor lists (r^2 < rc0^2 in nlist0,
// rc0^2 <= r^2 < rc1^2 in nlist1; rc0 <= 0 disables nlist0) returning owner
// indices in [0, nloc). Throws deepmd::deepmd_exception if any center has a
// periodic self-image or multiple periodic images of the same owner within rc1
// across both lists; use copy_coord with the extended-grid build_nlist
// overload when explicit periodic images are required.
void build_nlist(std::vector<std::vector<int>>& nlist0,
                 std::vector<std::vector<int>>& nlist1,
                 const std::vector<double>& coord,
                 const double& rc0,
                 const double& rc1,
                 const std::vector<int>& grid,
                 const SimulationRegion<double>& region);

// Build two strict-cutoff periodic neighbor lists for centers in sel0 and
// targets in sel1 (deduplicated), returning owner indices in [0, nloc). Throws
// deepmd::deepmd_exception if any queried center has a periodic self-image or
// multiple periodic images of the same target owner within rc1 across both
// lists; use copy_coord with the extended-grid build_nlist overload when
// explicit periodic images are required.
void build_nlist(std::vector<std::vector<int>>& nlist0,
                 std::vector<std::vector<int>>& nlist1,
                 const std::vector<double>& coord,
                 const std::vector<int>& sel0,
                 const std::vector<int>& sel1,
                 const double& rc0,
                 const double& rc1,
                 const std::vector<int>& grid,
                 const SimulationRegion<double>& region);

// Check every pair. A null region specifies open boundaries. With a region,
// this overload checks one fractionally wrapped image per pair. Use explicit
// images for a general triclinic cutoff search.
void build_nlist(std::vector<std::vector<int>>& nlist0,
                 std::vector<std::vector<int>>& nlist1,
                 const std::vector<double>& coord,
                 const double& rc0_,
                 const double& rc1_,
                 const SimulationRegion<double>* region = nullptr);

// Append periodic images. For local force gradients, replace nonnegative
// image indices j with mapping[j] in a copy of the neighbor list. Retain
// the original image indices for the forward evaluation.
void copy_coord(std::vector<double>& out_c,
                std::vector<int>& out_t,
                std::vector<int>& mapping,
                std::vector<int>& ncell,
                std::vector<int>& ngcell,
                const std::vector<double>& in_c,
                const std::vector<int>& in_t,
                const double& rc,
                const SimulationRegion<double>& region);
