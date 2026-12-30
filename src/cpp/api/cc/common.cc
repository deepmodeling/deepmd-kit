// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common.h"

#include <algorithm>
#include <cstring>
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
  const int nall = types.size();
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
  select_real_atoms(fwd_map, bkw_map, nghost_real, datype_, nghost, ntypes);
  nall_real = bkw_map.size();
  nloc_real = nall_real - nghost_real;
  dcoord.resize(frames * nall_real * 3);
  datype.resize(nall_real);
  // Untyped trailing sites contribute to the frame stride only.
  select_map<VALUETYPE>(dcoord.begin(), dcoord_.begin(), fwd_map, 3, nframes,
                        nall_real, static_cast<int>(coord_nall));
  select_map<int>(datype, datype_, fwd_map, 1);
  if (daparam > 0) {
    if (nall < nghost || static_cast<std::size_t>(nall) > datype_.size()) {
      throw deepmd_exception(
          "Expected an atom count between the ghost count "
          "and the number of typed sites.");
    }
    const int input_sites = aparam_nall ? nall : nall - nghost;
    const int selected_sites = aparam_nall ? nall_real : nloc_real;
    // Selection preserves input order. The last selected index therefore
    // determines whether the parameter rows cover the full selection.
    if (aparam_.size() % daparam ||
        aparam_.size() / daparam != frames * input_sites ||
        (selected_sites && bkw_map[selected_sites - 1] >= input_sites)) {
      throw deepmd_exception(
          "Atomic parameter rows must cover all selected sites in each frame.");
    }
    aparam.resize(frames * selected_sites * daparam);
    select_map<VALUETYPE>(aparam, aparam_, fwd_map, daparam, nframes,
                          selected_sites, input_sites);
  }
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
  int nswap = lmp_list.nswap;
  new_sendlist.resize(nswap);
  new_sendnum.resize(nswap);
  new_recvnum.resize(nswap);

  for (int s = 0; s < nswap; ++s) {
    int orig_sendnum = lmp_list.sendnum[s];
    new_sendlist[s].clear();
    new_sendlist[s].reserve(orig_sendnum);

    for (int k = 0; k < orig_sendnum; ++k) {
      int orig_idx = lmp_list.sendlist[s][k];
      int real_idx = fwd_map[orig_idx];
      if (real_idx >= 0) {
        new_sendlist[s].push_back(real_idx);
      }
    }
    new_sendnum[s] = static_cast<int>(new_sendlist[s].size());

    // Independently compute recvnum using firstrecv range.
    // In MPI, sendnum and recvnum are independent per process.
    int firstrecv = lmp_list.firstrecv[s];
    int orig_recvnum = lmp_list.recvnum[s];
    int recv_count = 0;
    for (int k = 0; k < orig_recvnum; ++k) {
      int orig_idx = firstrecv + k;
      if (fwd_map[orig_idx] >= 0) {
        ++recv_count;
      }
    }
    new_recvnum[s] = recv_count;
  }
}

void deepmd::NeighborListData::copy_from_nlist(const InputNlist& inlist,
                                               const int natoms) {
  int inum = natoms >= 0 ? natoms : inlist.inum;
  ilist.resize(inum);
  jlist.resize(inum);
  // An empty domain or row may have a null source pointer.
  if (inum > 0) {
    memcpy(ilist.data(), inlist.ilist, inum * sizeof(int));
  }
  for (int ii = 0; ii < inum; ++ii) {
    int jnum = inlist.numneigh[ii];
    jlist[ii].resize(jnum);
    if (jnum > 0) {
      memcpy(jlist[ii].data(), inlist.firstneigh[ii], jnum * sizeof(int));
      for (int jj = 0; jj < jnum; ++jj) {
        jlist[ii][jj] &= inlist.mask;
      }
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
  int nloc = ilist.size();
  numneigh.resize(nloc);
  firstneigh.resize(nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    numneigh[ii] = jlist[ii].size();
    firstneigh[ii] = jlist[ii].data();
  }
  inlist.inum = nloc;
  inlist.ilist = ilist.data();
  inlist.numneigh = numneigh.data();
  inlist.firstneigh = firstneigh.data();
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
