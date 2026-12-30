// SPDX-License-Identifier: LGPL-3.0-or-later
#include "AtomMap.h"

#include <algorithm>
#include <utility>

#include "select_map.h"

using namespace deepmd;

AtomMap::AtomMap() {}

AtomMap::AtomMap(const std::vector<int>::const_iterator in_begin,
                 const std::vector<int>::const_iterator in_end) {
  const auto natoms = in_end - in_begin;
  atype.resize(natoms);
  std::vector<std::pair<int, int>> sorting(natoms);
  std::vector<int>::const_iterator iter = in_begin;
  for (unsigned ii = 0; ii < sorting.size(); ++ii) {
    sorting[ii] = std::pair<int, int>(*(iter++), ii);
  }
  std::sort(sorting.begin(), sorting.end());
  idx_map.resize(natoms);
  fwd_idx_map.resize(natoms);
  for (unsigned ii = 0; ii < idx_map.size(); ++ii) {
    idx_map[ii] = sorting[ii].second;
    fwd_idx_map[sorting[ii].second] = ii;
    atype[ii] = sorting[ii].first;
  }
}

template <typename VALUETYPE>
void AtomMap::forward(typename std::vector<VALUETYPE>::iterator out,
                      const typename std::vector<VALUETYPE>::const_iterator in,
                      const int stride,
                      const int nframes,
                      const int nall) const {
  select_map<VALUETYPE>(out, in, fwd_idx_map, stride, nframes, nall, nall);
}

template <typename VALUETYPE>
void AtomMap::backward(typename std::vector<VALUETYPE>::iterator out,
                       const typename std::vector<VALUETYPE>::const_iterator in,
                       const int stride,
                       const int nframes,
                       const int nall) const {
  select_map<VALUETYPE>(out, in, idx_map, stride, nframes, nall, nall);
}

template void AtomMap::forward<double>(
    typename std::vector<double>::iterator out,
    const typename std::vector<double>::const_iterator in,
    const int stride,
    const int nframes,
    const int nall) const;

template void AtomMap::forward<float>(
    typename std::vector<float>::iterator out,
    const typename std::vector<float>::const_iterator in,
    const int stride,
    const int nframes,
    const int nall) const;

template void AtomMap::forward<int>(
    typename std::vector<int>::iterator out,
    const typename std::vector<int>::const_iterator in,
    const int stride,
    const int nframes,
    const int nall) const;

template void AtomMap::backward<double>(
    typename std::vector<double>::iterator out,
    const typename std::vector<double>::const_iterator in,
    const int stride,
    const int nframes,
    const int nall) const;

template void AtomMap::backward<float>(
    typename std::vector<float>::iterator out,
    const typename std::vector<float>::const_iterator in,
    const int stride,
    const int nframes,
    const int nall) const;

template void AtomMap::backward<int>(
    typename std::vector<int>::iterator out,
    const typename std::vector<int>::const_iterator in,
    const int stride,
    const int nframes,
    const int nall) const;
