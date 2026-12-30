// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

#include "common.h"

namespace deepmd {
namespace detail {

template <typename VT>
void scatter_rows(typename std::vector<VT>::iterator out,
                  typename std::vector<VT>::const_iterator in,
                  const std::vector<int>& map,
                  std::size_t rows,
                  int stride,
                  int nframes,
                  int out_atoms,
                  int in_atoms) {
  for (std::ptrdiff_t frame = 0; frame < nframes; ++frame) {
    for (std::size_t i = 0; i < rows; ++i) {
      if (map[i] >= 0) {
        std::copy_n(in + (frame * in_atoms + i) * stride, stride,
                    out + (frame * out_atoms + map[i]) * stride);
      }
    }
  }
}

template <typename VT>
void gather_rows(typename std::vector<VT>::iterator out,
                 typename std::vector<VT>::const_iterator in,
                 const std::vector<int>& map,
                 std::size_t rows,
                 int stride) {
  for (std::size_t i = 0; i < rows; ++i) {
    if (map[i] >= 0) {
      std::copy_n(in + static_cast<std::ptrdiff_t>(map[i]) * stride, stride,
                  out + i * stride);
    }
  }
}

}  // namespace detail

template <typename VT>
void select_map(std::vector<VT>& out,
                const std::vector<VT>& in,
                const std::vector<int>& fwd_map,
                const int& stride,
                const int& nframes,
                const int& out_atoms,
                const int& in_atoms) {
  if (nframes == 0) {
    return;
  }
  const std::size_t rows = in.size() / stride / nframes;
#ifdef DEBUG
  assert(rows * stride * nframes == in.size());
  assert(rows <= fwd_map.size());
  assert(nframes == 1 || rows == static_cast<std::size_t>(in_atoms));
  const std::size_t capacity = nframes == 1 ? out.size() / stride : out_atoms;
  assert(capacity * stride * nframes <= out.size());
  for (std::size_t i = 0; i < rows; ++i) {
    assert(fwd_map[i] < 0 || static_cast<std::size_t>(fwd_map[i]) < capacity);
  }
#endif
  detail::scatter_rows<VT>(out.begin(), in.begin(), fwd_map, rows, stride,
                           nframes, out_atoms, in_atoms);
}

template <typename VT>
void select_map(typename std::vector<VT>::iterator out,
                const typename std::vector<VT>::const_iterator in,
                const std::vector<int>& fwd_map,
                const int& stride,
                const int& nframes,
                const int& out_atoms,
                const int& in_atoms) {
  detail::scatter_rows<VT>(out, in, fwd_map, fwd_map.size(), stride, nframes,
                           out_atoms, in_atoms);
}

template <typename VT>
void select_map_inv(std::vector<VT>& out,
                    const std::vector<VT>& in,
                    const std::vector<int>& map,
                    const int& stride) {
  const std::size_t rows = out.size() / stride;
#ifdef DEBUG
  assert(in.size() % stride == 0 && rows * stride == out.size());
  assert(rows <= map.size());
  for (std::size_t i = 0; i < rows; ++i) {
    assert(map[i] < 0 || static_cast<std::size_t>(map[i]) < in.size() / stride);
  }
#endif
  detail::gather_rows<VT>(out.begin(), in.begin(), map, rows, stride);
}

template <typename VT>
void select_map_inv(typename std::vector<VT>::iterator out,
                    const typename std::vector<VT>::const_iterator in,
                    const std::vector<int>& map,
                    const int& stride) {
  detail::gather_rows<VT>(out, in, map, map.size(), stride);
}

}  // namespace deepmd
