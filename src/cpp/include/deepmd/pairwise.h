// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

namespace deepmd {

/**
 * @brief Append one group per fragment ID in ascending ID order.
 * @param[in,out] fragments Atom indices in input order within each group.
 * @param[in] idxs Fragment ID of each atom. ID -1 is ignored.
 */
void group_atoms_cpu(std::vector<std::vector<int>>& fragments,
                     const std::vector<int>& idxs);

/**
 * @brief Build one QM map and one QM/MM row for every MM fragment.
 *
 * Only the first fragment consists of QM atoms. Forward maps give original
 * atom indices and backward maps give positions in the selected row. Missing
 * entries are -1. The QM forward and backward widths are nall_qm and nall,
 * respectively, with nloc_qm local QM atoms.
 *
 * Each QM/MM forward row has width nall_qmmm. Local and ghost sections
 * are separately padded to widths nloc_qmmm and nall_qmmm - nloc_qmmm.
 * QM atoms precede MM atoms in each section. Each backward row has width nall.
 */
void dprc_pairwise_map_cpu(std::vector<int>& forward_qm_map,
                           std::vector<int>& backward_qm_map,
                           std::vector<int>& forward_qmmm_map,
                           std::vector<int>& backward_qmmm_map,
                           int& nloc_qm,
                           int& nloc_qmmm,
                           int& nall_qm,
                           int& nall_qmmm,
                           const std::vector<std::vector<int>>& fragments,
                           const int nloc,
                           const int nall);
}  // namespace deepmd
