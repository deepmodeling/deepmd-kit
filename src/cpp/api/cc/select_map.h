// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "common.h"

namespace deepmd {
namespace detail {

inline void check_selection(const std::vector<int>& indices,
                            std::size_t rows,
                            std::size_t capacity) {
  if (rows > indices.size()) {
    throw deepmd_exception("Selection map is shorter than the row count.");
  }
  for (std::size_t i = 0; i < rows; ++i) {
    if (indices[i] >= 0 && static_cast<std::size_t>(indices[i]) >= capacity) {
      throw deepmd_exception("Selection index exceeds the row capacity.");
    }
  }
}

// Copy the original output only for in-place calls. Skipped rows retain
// their values and the input and index map stay intact throughout the copy.
template <typename VT, class Copy>
void map_rows(std::vector<VT>& out,
              const std::vector<VT>& in,
              const std::vector<int>& map,
              Copy copy) {
  if (&out == &in || static_cast<const void*>(&out) == &map) {
    auto result = out;
    copy(result.begin());
    out.swap(result);
  } else {
    copy(out.begin());
  }
}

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
  if (stride <= 0 || nframes < 0 || in.size() % stride || out.size() % stride ||
      (nframes > 0 && in.size() / stride % nframes)) {
    throw deepmd_exception(
        "Expected complete rows, a positive stride and a nonnegative frame "
        "count.");
  }
  if (nframes == 0) {
    return;
  }
  const auto rows = in.size() / stride / nframes;
  auto capacity = out.size() / stride;
  if (nframes > 1) {
    if (in_atoms < 0 || static_cast<std::size_t>(in_atoms) != rows ||
        out_atoms < 0 ||
        static_cast<std::size_t>(out_atoms) > capacity / nframes) {
      throw deepmd_exception("Invalid input or output atom count per frame.");
    }
    capacity = out_atoms;
  }
  detail::check_selection(fwd_map, rows, capacity);
  detail::map_rows(
      out, in, fwd_map, [&](typename std::vector<VT>::iterator dst) {
        detail::scatter_rows<VT>(dst, in.begin(), fwd_map, rows, stride,
                                 nframes, out_atoms, in_atoms);
      });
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
  if (stride <= 0 || in.size() % stride || out.size() % stride) {
    throw deepmd_exception("Expected complete rows and a positive stride.");
  }
  const auto rows = out.size() / stride;
  detail::check_selection(map, rows, in.size() / stride);
  detail::map_rows(out, in, map, [&](typename std::vector<VT>::iterator dst) {
    detail::gather_rows<VT>(dst, in.begin(), map, rows, stride);
  });
}

template <typename VT>
void select_map_inv(typename std::vector<VT>::iterator out,
                    const typename std::vector<VT>::const_iterator in,
                    const std::vector<int>& map,
                    const int& stride) {
  detail::gather_rows<VT>(out, in, map, map.size(), stride);
}

}  // namespace deepmd
