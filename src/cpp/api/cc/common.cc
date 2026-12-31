// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <string>

#include "select_map.h"

namespace {

template <class Select>
void select_atoms(std::vector<int>& fwd_map,
                  std::vector<int>& bkw_map,
                  int& nghost_real,
                  const std::vector<int>& types,
                  int nghost,
                  Select select) {
  if (types.size() > std::numeric_limits<int>::max() || nghost < 0 ||
      static_cast<std::size_t>(nghost) > types.size()) {
    throw deepmd::deepmd_exception(
        "Expected 0 <= nghost <= natoms <= INT_MAX.");
  }
  const int nall = static_cast<int>(types.size());
  const int nloc = nall - nghost;
  nghost_real = 0;
  fwd_map.resize(nall);
  bkw_map.clear();
  bkw_map.reserve(nall);
  for (int i = 0; i < nall; ++i) {
    if (select(types[i])) {
      fwd_map[i] = bkw_map.size();
      bkw_map.push_back(i);
      if (i >= nloc) {
        ++nghost_real;
      }
    } else {
      fwd_map[i] = -1;
    }
  }
}

void check_rows(const deepmd::NeighborListData& data) {
  if (data.ilist.size() != data.jlist.size() ||
      data.ilist.size() > std::numeric_limits<int>::max()) {
    throw deepmd::deepmd_exception("Expected one neighbor row per center.");
  }
}

}  // namespace

void deepmd::select_by_type(std::vector<int>& fwd_map,
                            std::vector<int>& bkw_map,
                            int& nghost_real,
                            const std::vector<int>& types,
                            int nghost,
                            const std::vector<int>& selected) {
  auto sorted = selected;
  std::sort(sorted.begin(), sorted.end());
  select_atoms(fwd_map, bkw_map, nghost_real, types, nghost, [&](int type) {
    return std::binary_search(sorted.begin(), sorted.end(), type);
  });
}

void deepmd::select_real_atoms(std::vector<int>& fwd_map,
                               std::vector<int>& bkw_map,
                               int& nghost_real,
                               const std::vector<int>& types,
                               int nghost,
                               int ntypes) {
  select_atoms(fwd_map, bkw_map, nghost_real, types, nghost,
               [ntypes](int type) { return type >= 0 && type < ntypes; });
}

template <typename VALUETYPE>
void deepmd::select_by_type(std::vector<int>& fwd_map,
                            std::vector<int>& bkw_map,
                            int& nghost_real,
                            const std::vector<VALUETYPE>&,
                            const std::vector<int>& datype_,
                            const int& nghost,
                            const std::vector<int>& sel_type_) {
  select_by_type(fwd_map, bkw_map, nghost_real, datype_, nghost, sel_type_);
}

template void deepmd::select_by_type<double>(std::vector<int>& fwd_map,
                                             std::vector<int>& bkw_map,
                                             int& nghost_real,
                                             const std::vector<double>& dcoord_,
                                             const std::vector<int>& datype_,
                                             const int& nghost,
                                             const std::vector<int>& sel_type_);

template void deepmd::select_by_type<float>(std::vector<int>& fwd_map,
                                            std::vector<int>& bkw_map,
                                            int& nghost_real,
                                            const std::vector<float>& dcoord_,
                                            const std::vector<int>& datype_,
                                            const int& nghost,
                                            const std::vector<int>& sel_type_);

template <typename VALUETYPE>
void deepmd::select_real_atoms(std::vector<int>& fwd_map,
                               std::vector<int>& bkw_map,
                               int& nghost_real,
                               const std::vector<VALUETYPE>&,
                               const std::vector<int>& datype_,
                               const int& nghost,
                               const int& ntypes) {
  select_real_atoms(fwd_map, bkw_map, nghost_real, datype_, nghost, ntypes);
}

template void deepmd::select_real_atoms<double>(
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nghost_real,
    const std::vector<double>& dcoord_,
    const std::vector<int>& datype_,
    const int& nghost,
    const int& ntypes);

template void deepmd::select_real_atoms<float>(
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nghost_real,
    const std::vector<float>& dcoord_,
    const std::vector<int>& datype_,
    const int& nghost,
    const int& ntypes);

template <typename VALUETYPE>
void deepmd::select_real_atoms_coord(std::vector<VALUETYPE>& dcoord,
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
                                     const bool aparam_nall) {
  if (nframes <= 0 || daparam < 0 || nghost < 0 ||
      static_cast<std::size_t>(nghost) > datype_.size()) {
    throw deepmd_exception(
        "Expected at least one frame, a nonnegative parameter width "
        "and no more ghost atoms than typed sites.");
  }
  const auto frames = static_cast<std::size_t>(nframes);
  const auto coord_nall = dcoord_.size() / frames / 3;
  if (coord_nall < datype_.size() ||
      coord_nall > std::numeric_limits<int>::max() ||
      frames * coord_nall * 3 != dcoord_.size()) {
    throw deepmd_exception(
        "Expected a complete coordinate triplet for every atom in each frame.");
  }
  std::vector<int> fwd, bkw;
  int ghosts = 0;
  select_real_atoms(fwd, bkw, ghosts, datype_, nghost, ntypes);
  const int real_all = static_cast<int>(bkw.size());
  const int real_loc = real_all - ghosts;
  int input_sites = 0;
  int selected_sites = 0;
  if (daparam > 0) {
    if (nall < nghost || static_cast<std::size_t>(nall) > datype_.size()) {
      throw deepmd_exception(
          "Expected an atom count between the ghost count "
          "and the number of typed sites.");
    }
    input_sites = aparam_nall ? nall : nall - nghost;
    selected_sites = aparam_nall ? real_all : real_loc;
    // Selection preserves input order. The last selected index therefore
    // determines whether the parameter rows cover the full selection.
    if (aparam_.size() % daparam ||
        aparam_.size() / daparam != frames * input_sites ||
        (selected_sites && bkw[selected_sites - 1] >= input_sites)) {
      throw deepmd_exception(
          "Atomic parameter rows must cover all selected sites in each frame.");
    }
  }

  // Write into fresh output buffers before swapping so in-place aliasing and
  // exception safety both hold when virtual atoms are filtered out.
  std::vector<VALUETYPE> coord_out(frames * real_all * 3);
  std::vector<int> type_out(real_all);
  // Untyped trailing sites contribute to the frame stride only.
  select_map<VALUETYPE>(coord_out.begin(), dcoord_.begin(), fwd, 3, nframes,
                        real_all, static_cast<int>(coord_nall));
  select_map<int>(type_out, datype_, fwd, 1);
  std::vector<VALUETYPE> aparam_out;
  if (daparam > 0) {
    aparam_out.resize(frames * selected_sites * daparam);
    select_map<VALUETYPE>(aparam_out, aparam_, fwd, daparam, nframes,
                          selected_sites, input_sites);
  }
  dcoord.swap(coord_out);
  datype.swap(type_out);
  aparam.swap(aparam_out);
  fwd_map.swap(fwd);
  bkw_map.swap(bkw);
  nghost_real = ghosts;
  nall_real = real_all;
  nloc_real = real_loc;
}

template void deepmd::select_real_atoms_coord<double>(
    std::vector<double>& dcoord,
    std::vector<int>& datype,
    std::vector<double>& aparam,
    int& nghost_real,
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nall_real,
    int& nloc_real,
    const std::vector<double>& dcoord_,
    const std::vector<int>& datype_,
    const std::vector<double>& aparam_,
    const int& nghost,
    const int& ntypes,
    const int& nframes,
    const int& daparam,
    const int& nall,
    const bool aparam_nall);

template void deepmd::select_real_atoms_coord<float>(
    std::vector<float>& dcoord,
    std::vector<int>& datype,
    std::vector<float>& aparam,
    int& nghost_real,
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nall_real,
    int& nloc_real,
    const std::vector<float>& dcoord_,
    const std::vector<int>& datype_,
    const std::vector<float>& aparam_,
    const int& nghost,
    const int& ntypes,
    const int& nframes,
    const int& daparam,
    const int& nall,
    const bool aparam_nall);

void deepmd::remap_comm_sendlist(std::vector<std::vector<int>>& new_sendlist,
                                 std::vector<int>& new_sendnum,
                                 std::vector<int>& new_recvnum,
                                 const InputNlist& lmp_list,
                                 const std::vector<int>& fwd_map) {
  const int nswap = lmp_list.nswap;
  if (nswap < 0 || (nswap && (!lmp_list.sendnum || !lmp_list.recvnum ||
                              !lmp_list.firstrecv || !lmp_list.sendlist))) {
    throw deepmd_exception(
        "Expected a nonnegative swap count and complete communication arrays.");
  }
  new_sendlist.resize(nswap);
  new_sendnum.resize(nswap);
  new_recvnum.resize(nswap);

  for (int s = 0; s < nswap; ++s) {
    const int orig_sendnum = lmp_list.sendnum[s];
    const int orig_recvnum = lmp_list.recvnum[s];
    const int firstrecv = lmp_list.firstrecv[s];
    if (orig_sendnum < 0 || orig_recvnum < 0 ||
        (orig_sendnum && !lmp_list.sendlist[s])) {
      throw deepmd_exception(
          "Expected nonnegative swap counts and a row for each nonempty send.");
    }
    if (orig_recvnum &&
        (firstrecv < 0 ||
         static_cast<std::size_t>(firstrecv) > fwd_map.size() ||
         static_cast<std::size_t>(orig_recvnum) > fwd_map.size() - firstrecv)) {
      throw deepmd_exception("Receive interval exceeds the atom map.");
    }
    new_sendlist[s].clear();
    new_sendlist[s].reserve(orig_sendnum);

    for (int k = 0; k < orig_sendnum; ++k) {
      const int orig_idx = lmp_list.sendlist[s][k];
      if (orig_idx < 0 ||
          static_cast<std::size_t>(orig_idx) >= fwd_map.size()) {
        throw deepmd_exception("Send index is outside the atom map.");
      }
      const int real_idx = fwd_map[orig_idx];
      if (real_idx >= 0) {
        new_sendlist[s].push_back(real_idx);
      }
    }
    new_sendnum[s] = static_cast<int>(new_sendlist[s].size());

    // Independently compute recvnum using firstrecv range.
    // In MPI, sendnum and recvnum are independent per process.
    int recv_count = 0;
    for (int k = 0; k < orig_recvnum; ++k) {
      if (fwd_map[static_cast<std::size_t>(firstrecv) + k] >= 0) {
        ++recv_count;
      }
    }
    new_recvnum[s] = recv_count;
  }
}

void deepmd::NeighborListData::copy_from_nlist(const InputNlist& inlist,
                                               const int natoms) {
  const int rows = natoms == -1 ? inlist.inum : natoms;
  if (rows < 0 || rows > inlist.inum) {
    throw deepmd_exception("Neighbor row count exceeds the input list.");
  }
  if (rows && (!inlist.ilist || !inlist.numneigh || !inlist.firstneigh)) {
    throw deepmd_exception("A nonempty neighbor list requires row arrays.");
  }
  for (int i = 0; i < rows; ++i) {
    const int count = inlist.numneigh[i];
    if (count < 0 || (count && !inlist.firstneigh[i])) {
      throw deepmd_exception("Invalid neighbor row " + std::to_string(i) + ".");
    }
  }
  ilist.resize(rows);
  jlist.resize(rows);
  for (int i = 0; i < rows; ++i) {
    ilist[i] = inlist.ilist[i];
    auto& row = jlist[i];
    row.resize(inlist.numneigh[i]);
    for (std::size_t k = 0; k < row.size(); ++k) {
      row[k] = InputNlist::decode(inlist.firstneigh[i][k], inlist.mask);
    }
  }
}

void deepmd::NeighborListData::shuffle(const AtomMap& map) {
  shuffle(map.get_fwd_map());
}

void deepmd::NeighborListData::shuffle(const std::vector<int>& fwd_map) {
  const auto remap = [&](int& index) {
    if (index >= 0 && static_cast<std::size_t>(index) < fwd_map.size()) {
      index = fwd_map[index];
    }
  };
  for (int& center : ilist) {
    remap(center);
  }
  for (auto& row : jlist) {
    for (int& neighbor : row) {
      remap(neighbor);
    }
  }
}

void deepmd::NeighborListData::shuffle_exclude_empty(
    const std::vector<int>& fwd_map) {
  check_rows(*this);
  shuffle(fwd_map);
  // Compact centers and rows together, even when a retained row becomes empty.
  std::size_t kept = 0;
  for (std::size_t i = 0; i < ilist.size(); ++i) {
    if (ilist[i] < 0) {
      continue;
    }
    auto& row = jlist[i];
    row.erase(std::remove_if(row.begin(), row.end(),
                             [](int neighbor) { return neighbor < 0; }),
              row.end());
    ilist[kept] = ilist[i];
    jlist[kept].swap(row);
    ++kept;
  }
  ilist.resize(kept);
  jlist.resize(kept);
}

void deepmd::NeighborListData::padding() {
  size_t max_length = 0;
  for (const auto& row : jlist) {
    max_length = std::max(max_length, row.size());
  }

  for (auto& row : jlist) {
    row.resize(max_length, -1);
  }
}

void deepmd::NeighborListData::make_inlist(InputNlist& inlist) {
  check_rows(*this);
  const int nloc = static_cast<int>(ilist.size());
  numneigh.resize(nloc);
  firstneigh.resize(nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    if (jlist[ii].size() > std::numeric_limits<int>::max()) {
      throw deepmd_exception("Neighbor count exceeds INT_MAX.");
    }
    numneigh[ii] = static_cast<int>(jlist[ii].size());
    firstneigh[ii] = jlist[ii].data();
  }
  inlist = InputNlist(nloc, ilist.data(), numneigh.data(), firstneigh.data());
  inlist.mask = ~0;
}

template void deepmd::select_map<int>(std::vector<int>& out,
                                      const std::vector<int>& in,
                                      const std::vector<int>& idx_map,
                                      const int& stride,
                                      const int& nframes,
                                      const int& out_atoms,
                                      const int& in_atoms);

template void deepmd::select_map<int>(
    typename std::vector<int>::iterator out,
    const typename std::vector<int>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& out_atoms,
    const int& in_atoms);

template void deepmd::select_map_inv<int>(std::vector<int>& out,
                                          const std::vector<int>& in,
                                          const std::vector<int>& idx_map,
                                          const int& stride);

template void deepmd::select_map_inv<int>(
    typename std::vector<int>::iterator out,
    const typename std::vector<int>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

template void deepmd::select_map<float>(std::vector<float>& out,
                                        const std::vector<float>& in,
                                        const std::vector<int>& idx_map,
                                        const int& stride,
                                        const int& nframes,
                                        const int& out_atoms,
                                        const int& in_atoms);

template void deepmd::select_map<float>(
    typename std::vector<float>::iterator out,
    const typename std::vector<float>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& out_atoms,
    const int& in_atoms);

template void deepmd::select_map_inv<float>(std::vector<float>& out,
                                            const std::vector<float>& in,
                                            const std::vector<int>& idx_map,
                                            const int& stride);

template void deepmd::select_map_inv<float>(
    typename std::vector<float>::iterator out,
    const typename std::vector<float>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

template void deepmd::select_map<double>(std::vector<double>& out,
                                         const std::vector<double>& in,
                                         const std::vector<int>& idx_map,
                                         const int& stride,
                                         const int& nframes,
                                         const int& out_atoms,
                                         const int& in_atoms);

template void deepmd::select_map<double>(
    typename std::vector<double>::iterator out,
    const typename std::vector<double>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& out_atoms,
    const int& in_atoms);

template void deepmd::select_map_inv<double>(std::vector<double>& out,
                                             const std::vector<double>& in,
                                             const std::vector<int>& idx_map,
                                             const int& stride);

template void deepmd::select_map_inv<double>(
    typename std::vector<double>::iterator out,
    const typename std::vector<double>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

void deepmd::read_file_to_string(std::string model, std::string& file_content) {
  std::ifstream file(model, std::ios::binary);
  if (!file) {
    throw deepmd_exception("Failed to open file: " + model);
  }
  std::string contents;
  char block[8192];
  while (file.read(block, sizeof(block))) {
    contents.append(block, sizeof(block));
  }
  if (file.bad() || !file.eof()) {
    throw deepmd_exception("Failed to read file: " + model);
  }
  contents.append(block, file.gcount());
  file_content.swap(contents);
}
