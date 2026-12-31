// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

namespace deepmd {
/**
 * @brief Stable grouping of the supplied atom range by type.
 *
 * forward groups the atoms and backward restores their original order.
 * Both operations copy stride components per atom. For multiple frames,
 * pass the full frame width nall in atoms, including any unpermuted suffix.
 * Use non-overlapping input and output ranges.
 */
class AtomMap {
 public:
  AtomMap();
  AtomMap(const std::vector<int>::const_iterator in_begin,
          const std::vector<int>::const_iterator in_end);
  template <typename VALUETYPE>
  void forward(typename std::vector<VALUETYPE>::iterator out,
               const typename std::vector<VALUETYPE>::const_iterator in,
               const int stride = 1,
               const int nframes = 1,
               const int nall = 0) const;
  template <typename VALUETYPE>
  void backward(typename std::vector<VALUETYPE>::iterator out,
                const typename std::vector<VALUETYPE>::const_iterator in,
                const int stride = 1,
                const int nframes = 1,
                const int nall = 0) const;
  const std::vector<int>& get_type() const { return atype; }
  /// Map original indices to sorted indices.
  const std::vector<int>& get_fwd_map() const { return fwd_idx_map; }
  /// Map sorted indices to original indices.
  const std::vector<int>& get_bkw_map() const { return idx_map; }

 private:
  std::vector<int> idx_map;
  std::vector<int> fwd_idx_map;
  std::vector<int> atype;
};
}  // namespace deepmd
