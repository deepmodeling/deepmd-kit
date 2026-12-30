// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pairwise.h"

#include <algorithm>
#include <numeric>
#include <vector>

#include "errors.h"

template <typename T>
std::vector<size_t> sort_indexes(const std::vector<T>& v) {
  // https://stackoverflow.com/a/12399290/9567349
  // by Lukasz Wiklendt under CC BY-SA 4.0
  std::vector<size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(),
                   [&v](size_t i1, size_t i2) { return v[i1] < v[i2]; });
  return idx;
}

void deepmd::group_atoms_cpu(std::vector<std::vector<int>>& fragments,
                             const std::vector<int>& idxs) {
  // Preserve atom order within each fragment and ignore placeholder ID -1.
  int last_frag = -1;
  for (size_t atom : sort_indexes(idxs)) {
    const int fragment = idxs[atom];
    if (fragment == -1) {
      continue;
    }
    if (fragment != last_frag) {
      last_frag = fragment;
      fragments.emplace_back();
    }
    fragments.back().push_back(atom);
  }
}

void deepmd::dprc_pairwise_map_cpu(
    std::vector<int>& forward_qm_map,
    std::vector<int>& backward_qm_map,
    std::vector<int>& forward_qmmm_map,
    std::vector<int>& backward_qmmm_map,
    int& nloc_qm,
    int& nloc_qmmm,
    int& nall_qm,
    int& nall_qmmm,
    const std::vector<std::vector<int>>& fragments,
    const int nloc,
    const int nall) {
  if (fragments.empty()) {
    throw deepmd_exception(
        "DPRc requires a QM fragment as the first entry in fragments.");
  }
  const auto local_count = [nloc](const std::vector<int>& fragment) -> int {
    return std::count_if(fragment.begin(), fragment.end(),
                         [nloc](int i) { return i < nloc; });
  };
  forward_qm_map = fragments.front();
  backward_qm_map.assign(nall, -1);
  nall_qm = forward_qm_map.size();
  nloc_qm = local_count(forward_qm_map);
  for (int i = 0; i < nall_qm; ++i) {
    backward_qm_map[forward_qm_map[i]] = i;
  }

  const size_t rows = fragments.size() - 1;
  int local_mm = 0;
  int ghost_mm = 0;
  for (size_t row = 0; row < rows; ++row) {
    const auto& mm = fragments[row + 1];
    const int local = local_count(mm);
    local_mm = std::max(local_mm, local);
    ghost_mm = std::max(ghost_mm, static_cast<int>(mm.size()) - local);
  }
  nloc_qmmm = nloc_qm + local_mm;
  nall_qmmm = nall_qm + local_mm + ghost_mm;

  // Each row holds local QM, local MM, ghost QM and ghost MM indices.
  // Pad each MM block independently with -1.
  forward_qmmm_map.assign(rows * nall_qmmm, -1);
  backward_qmmm_map.assign(rows * nall, -1);
  for (size_t row = 0; row < rows; ++row) {
    const auto place = [&](const std::vector<int>& fragment, int local,
                           int ghost) {
      for (int atom : fragment) {
        const int column = atom < nloc ? local++ : ghost++;
        forward_qmmm_map[row * nall_qmmm + column] = atom;
        backward_qmmm_map[row * nall + atom] = column;
      }
    };
    place(forward_qm_map, 0, nloc_qmmm);
    place(fragments[row + 1], nloc_qm, nall_qm + local_mm);
  }
}
