// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "AtomMap.h"
#include "errors.h"
#include "neighbor_list.h"

namespace deepmd {

typedef double ENERGYTYPE;

/// Owned neighbor rows. Center ilist[r] has decoded indices jlist[r].
/// Padding entries are -1 and require no additional index masking.
struct NeighborListData {
  std::vector<int> ilist;
  std::vector<std::vector<int>> jlist;
  std::vector<int> numneigh;
  std::vector<int*> firstneigh;

  /**
   * @brief Copy the neighbor list from an InputNlist.
   * @param[in] inlist The input neighbor list.
   * @param[in] natoms Number of rows to copy, or -1 for all rows.
   */
  void copy_from_nlist(const InputNlist& inlist, const int natoms = -1);
  void shuffle(const std::vector<int>& fwd_map);
  void shuffle(const deepmd::AtomMap& map);
  /// Drop excluded centers and neighbors, retaining valid empty rows.
  void shuffle_exclude_empty(const std::vector<int>& fwd_map);
  /// Rebuild this borrowed view and clear any prior communication plan or
  /// owner map.
  void make_inlist(InputNlist& inlist);
  void padding();
};

/**
 * @brief Select atoms by type in input order, including the trailing ghosts.
 *
 * fwd_map maps original indices to selected indices or -1 for an excluded
 * atom. bkw_map gives the original index of each selected atom. nghost_real
 * counts selected ghosts.
 */
void select_by_type(std::vector<int>& fwd_map,
                    std::vector<int>& bkw_map,
                    int& nghost_real,
                    const std::vector<int>& types,
                    int nghost,
                    const std::vector<int>& selected);

/// Select types in [0, ntypes) with the same maps as select_by_type.
void select_real_atoms(std::vector<int>& fwd_map,
                       std::vector<int>& bkw_map,
                       int& nghost_real,
                       const std::vector<int>& types,
                       int nghost,
                       int ntypes);

// The coordinate argument of these overloads does not affect selection.
template <typename VALUETYPE>
void select_by_type(std::vector<int>& fwd_map,
                    std::vector<int>& bkw_map,
                    int& nghost_real,
                    const std::vector<VALUETYPE>& dcoord_,
                    const std::vector<int>& datype_,
                    const int& nghost,
                    const std::vector<int>& sel_type_);

template <typename VALUETYPE>
void select_real_atoms(std::vector<int>& fwd_map,
                       std::vector<int>& bkw_map,
                       int& nghost_real,
                       const std::vector<VALUETYPE>& dcoord_,
                       const std::vector<int>& datype_,
                       const int& nghost,
                       const int& ntypes);

/**
 * @brief Gather frame-major coordinates and parameters for real atoms.
 *
 * Supply one coordinate triplet per type in each frame. Untyped trailing
 * triplets are excluded from selection. Atomic parameters have daparam
 * components per row and cover the first nall sites if aparam_nall is true,
 * or the first nall - nghost sites otherwise. Include each selected site
 * that requires parameters.
 * fwd_map contains -1 for excluded rows.
 */
template <typename VALUETYPE>
void select_real_atoms_coord(std::vector<VALUETYPE>& dcoord,
                             std::vector<int>& datype,
                             std::vector<VALUETYPE>& aparam,
                             int& nghost_real,
                             std::vector<int>& fwd_map,
                             std::vector<int>& bkw_map,
                             int& nall_real,
                             int& nloc_real,
                             const std::vector<VALUETYPE>& dcoord_,
                             const std::vector<int>& datype_,
                             const std::vector<VALUETYPE>& aparam_,
                             const int& nghost,
                             const int& ntypes,
                             const int& nframes,
                             const int& daparam,
                             const int& nall,
                             const bool aparam_nall = false);

/**
 * @brief Scatter each input row i to output row fwd_map[i].
 *
 * Each row contains stride components. Negative entries skip the row.
 * For multiple frames, pass both atom counts per frame, output first and
 * input second. The vector overload maps the rows present in the input.
 * Preallocate the output for every destination row. Skipped rows retain
 * their values. The vector overload supports in-place selection.
 * The iterator overload maps the entire index range in each frame.
 * Use non-overlapping input and output ranges and keep the map unchanged
 * throughout an iterator call.
 */
template <typename VT>
void select_map(std::vector<VT>& out,
                const std::vector<VT>& in,
                const std::vector<int>& fwd_map,
                const int& stride,
                const int& nframes = 1,
                const int& out_atoms = 0,
                const int& in_atoms = 0);

/// Scatter all rows in fwd_map with the same frame layout as above.
template <typename VT>
void select_map(typename std::vector<VT>::iterator out,
                const typename std::vector<VT>::const_iterator in,
                const std::vector<int>& fwd_map,
                const int& stride,
                const int& nframes = 1,
                const int& out_atoms = 0,
                const int& in_atoms = 0);

/**
 * @brief Gather input row map[i] into output row i, skipping negative entries.
 *
 * Copy stride components per row. The vector overload visits the rows in
 * the preallocated output and supports in-place selection. Skipped rows
 * retain their values. The iterator overload visits every entry. Use
 * non-overlapping input and output ranges and keep the map unchanged
 * throughout an iterator call.
 */
template <typename VT>
void select_map_inv(std::vector<VT>& out,
                    const std::vector<VT>& in,
                    const std::vector<int>& map,
                    const int& stride);

template <typename VT>
void select_map_inv(typename std::vector<VT>::iterator out,
                    const typename std::vector<VT>::const_iterator in,
                    const std::vector<int>& map,
                    const int& stride);

/**
 * @brief Remap communication sendlist for message passing with NULL-type atoms.
 *
 * When NULL-type (virtual) atoms are present, the original LAMMPS sendlist
 * contains indices referring to virtual atoms that have been filtered out by
 * select_real_atoms_coord. This function remaps those indices through fwd_map
 * and independently recomputes recvnum using firstrecv.
 *
 * @param[out] new_sendlist Remapped send lists per swap (vector of vectors).
 * @param[out] new_sendnum Number of atoms to send per swap after remapping.
 * @param[out] new_recvnum Number of atoms to receive per swap after remapping.
 * @param[in] lmp_list The LAMMPS neighbor list containing communication info.
 * @param[in] fwd_map Forward map from original atom index to real-atom index
 *            (-1 for virtual/NULL atoms).
 */
void remap_comm_sendlist(std::vector<std::vector<int>>& new_sendlist,
                         std::vector<int>& new_sendnum,
                         std::vector<int>& new_recvnum,
                         const InputNlist& lmp_list,
                         const std::vector<int>& fwd_map);

/**
 * @brief Read DP_INTRA_OP_PARALLELISM_THREADS and
 * DP_INTER_OP_PARALLELISM_THREADS.
 *
 * Unset variables default to zero, which keeps the current PyTorch setting.
 * Invalid or out-of-range values produce a warning on stderr and use zero.
 */
void get_env_nthreads(int& num_intra_nthreads, int& num_inter_nthreads);

/** Load the operators required by the exported model runtime. */
void load_op_library();

/**
 * @brief Read the file as bytes, including embedded nulls.
 * @param[in] model Path to the file.
 * @param[out] file_content Content of the file.
 **/
void read_file_to_string(std::string model, std::string& file_content);

/// Return SDK build and thread settings with the given prefix on each line.
std::string get_summary(const std::string& prefix);

/// Write get_summary(pre) to standard output.
void print_summary(const std::string& pre);

/**
 * @brief Fold back extended-region values to local atoms via scatter-sum.
 *
 * Copies local atom values directly, then accumulates ghost atom contributions
 * onto their mapped local atoms using the mapping array.
 *
 * @tparam VT The value type (double or float).
 * @param[out] out Output vector of size nframes * nloc * ndim.
 * @param[in] in Input vector of size nframes * nall * ndim (extended region).
 * @param[in] mapping Mapping of size nall. Only ghost indices are read.
 *            The mapping may be omitted when nloc equals nall.
 * @param[in] nloc Number of local atoms.
 * @param[in] nall Number of all atoms (local + ghost).
 * @param[in] ndim Number of dimensions per atom (e.g. 3 for force, 9 for
 * virial).
 * @param[in] nframes Number of frames.
 */
template <typename VT>
void fold_back(std::vector<VT>& out,
               const std::vector<VT>& in,
               const std::vector<int>& mapping,
               const int nloc,
               const int nall,
               const int ndim,
               const int nframes = 1) {
  if (nloc < 0 || nloc > nall || ndim <= 0 || nframes < 0) {
    throw deepmd_exception(
        "Expected 0 <= nloc <= nall, ndim > 0 and nframes >= 0.");
  }
  const auto frames = static_cast<std::size_t>(nframes);
  if ((nall && frames > in.max_size() / ndim / nall) ||
      in.size() != frames * nall * ndim) {
    throw deepmd_exception("Expected nframes * nall * ndim input values.");
  }
  if (nloc != nall && mapping.size() != static_cast<std::size_t>(nall)) {
    throw deepmd_exception("Expected a mapping for all extended atoms.");
  }
  for (int i = nloc; i < nall; ++i) {
    if (mapping[i] < 0 || mapping[i] >= nloc) {
      throw deepmd_exception("Each ghost must map to a local atom.");
    }
  }
  if (nall == nloc) {
    out = in;
    return;
  }
  std::vector<VT> buffer;
  auto& result =
      &out == &in || static_cast<const void*>(&out) == &mapping ? buffer : out;
  result.resize(frames * nloc * ndim);
  for (std::ptrdiff_t frame = 0; frame < nframes; ++frame) {
    auto src = in.begin() + frame * nall * ndim;
    auto dst = result.begin() + frame * nloc * ndim;
    std::copy_n(src, static_cast<std::ptrdiff_t>(nloc) * ndim, dst);
    for (std::ptrdiff_t i = nloc; i < nall; ++i) {
      const std::ptrdiff_t owner = mapping[i];
      for (int d = 0; d < ndim; ++d) {
        dst[owner * ndim + d] += src[i * ndim + d];
      }
    }
  }
  if (&result == &buffer) {
    out.swap(buffer);
  }
}

/**
 * @brief Build a symmetric, row-major pair mask with width ntypes + 1.
 *
 * A zero excludes both orders of a pair. Type ntypes is the virtual site
 * sentinel. Pairs outside [0, ntypes] are ignored. An empty exclusion list
 * yields an empty table.
 */
inline std::vector<int> buildPairExcludeTable(
    const int ntypes, const std::vector<std::pair<int, int>>& exclude_types) {
  if (exclude_types.empty()) {
    return {};
  }
  const std::size_t width = static_cast<std::size_t>(ntypes) + 1;
  std::vector<int> type_mask(width * width, 1);
  for (const auto& pair : exclude_types) {
    const int i = pair.first;
    const int j = pair.second;
    if (i >= 0 && i <= ntypes && j >= 0 && j <= ntypes) {
      type_mask[i * width + j] = 0;
      type_mask[j * width + i] = 0;
    }
  }
  return type_mask;
}

}  // namespace deepmd
