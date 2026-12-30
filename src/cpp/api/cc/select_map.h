// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cassert>
#include <cstddef>
#include <vector>

#include "common.h"

template <typename VT>
void deepmd::select_map(std::vector<VT>& out,
                        const std::vector<VT>& in,
                        const std::vector<int>& idx_map,
                        const int& stride,
                        const int& nframes,
                        const int& nall1,
                        const int& nall2) {
  for (std::ptrdiff_t kk = 0; kk < nframes; ++kk) {
#ifdef DEBUG
    assert(in.size() / stride * stride == in.size() &&
           "in size should be multiples of stride");
#endif
    for (std::size_t ii = 0; ii < in.size() / stride / nframes; ++ii) {
#ifdef DEBUG
      assert(ii < idx_map.size() && "idx goes over the idx map size");
      assert(idx_map[ii] < out.size() && "mapped idx goes over the out size");
#endif
      if (idx_map[ii] >= 0) {
        const std::size_t to_ii = idx_map[ii];
        for (int dd = 0; dd < stride; ++dd) {
          out[kk * nall1 * stride + to_ii * stride + dd] =
              in[kk * nall2 * stride + ii * stride + dd];
        }
      }
    }
  }
}

template <typename VT>
void deepmd::select_map(typename std::vector<VT>::iterator out,
                        const typename std::vector<VT>::const_iterator in,
                        const std::vector<int>& idx_map,
                        const int& stride,
                        const int& nframes,
                        const int& nall1,
                        const int& nall2) {
  for (std::ptrdiff_t kk = 0; kk < nframes; ++kk) {
    for (std::size_t ii = 0; ii < idx_map.size(); ++ii) {
      if (idx_map[ii] >= 0) {
        const std::size_t to_ii = idx_map[ii];
        for (int dd = 0; dd < stride; ++dd) {
          *(out + kk * nall1 * stride + to_ii * stride + dd) =
              *(in + kk * nall2 * stride + ii * stride + dd);
        }
      }
    }
  }
}

// sel_map(_,_,fwd_map,_) == sel_map_inv(_,_,bkw_map,_)
template <typename VT>
void deepmd::select_map_inv(std::vector<VT>& out,
                            const std::vector<VT>& in,
                            const std::vector<int>& idx_map,
                            const int& stride) {
#ifdef DEBUG
  assert(in.size() / stride * stride == in.size() &&
         "in size should be multiples of stride");
#endif
  for (std::size_t ii = 0; ii < out.size() / stride; ++ii) {
#ifdef DEBUG
    assert(ii < idx_map.size() && "idx goes over the idx map size");
    assert(idx_map[ii] < in.size() && "from idx goes over the in size");
#endif
    if (idx_map[ii] >= 0) {
      const std::size_t from_ii = idx_map[ii];
      for (int dd = 0; dd < stride; ++dd) {
        out[ii * stride + dd] = in[from_ii * stride + dd];
      }
    }
  }
}

template <typename VT>
void deepmd::select_map_inv(typename std::vector<VT>::iterator out,
                            const typename std::vector<VT>::const_iterator in,
                            const std::vector<int>& idx_map,
                            const int& stride) {
  for (std::size_t ii = 0; ii < idx_map.size(); ++ii) {
    if (idx_map[ii] >= 0) {
      const std::size_t from_ii = idx_map[ii];
      for (int dd = 0; dd < stride; ++dd) {
        *(out + ii * stride + dd) = *(in + from_ii * stride + dd);
      }
    }
  }
}
