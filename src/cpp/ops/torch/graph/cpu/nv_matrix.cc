// SPDX-License-Identifier: LGPL-3.0-or-later
#include "graph/nv_matrix.h"

#include <ATen/Parallel.h>
#include <torch/library.h>

namespace deepmd {
namespace nv_matrix {
namespace {
void convert_cpu(const Tensor& pos,
                 const Tensor& batch,
                 const Tensor& matrix,
                 const Tensor& counts,
                 const Optional& shifts,
                 const Optional& cell,
                 const Optional& pbc,
                 const Tensor& types,
                 const Optional& keep,
                 double cutoff,
                 const Tensor& row,
                 const Tensor& source,
                 const Tensor& vectors,
                 const Tensor& total,
                 const Optional& dst,
                 const Optional& mask,
                 const Optional& src_row,
                 const Optional& order) {
  TORCH_CHECK(pos.device().is_cpu(), "Expected CPU positions");
  const auto view = Conversion(pos, batch, matrix, counts, shifts, cell, pbc,
                               types, keep, cutoff, row, source, vectors, total,
                               dst, mask, src_row, order);
  const auto& in = view.input;
  const auto& out = view.output;
  out.row[0] = 0;
  at::parallel_for(0, in.nodes, 128, [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; ++i) {
      double dr[3];
      int64_t count = 0;
      for (int64_t k = 0; k < in.degree(i); ++k) {
        count += in.edge(i, k, dr) >= 0;
      }
      out.row[i + 1] = count;
    }
  });
  for (int64_t i = 0; i < in.nodes; ++i) {
    out.row[i + 1] += out.row[i];
  }
  *out.total = out.row[in.nodes];
  if (*out.total > out.slots) {
    std::fill_n(out.row, in.nodes + 1, 0);
  }
  const int64_t live = out.row[in.nodes];
  if (live) {
    at::parallel_for(0, in.nodes, 128, [&](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; ++i) {
        double dr[3];
        int64_t e = out.row[i];
        for (int64_t k = 0; k < in.degree(i); ++k) {
          const int32_t j = in.edge(i, k, dr);
          if (j >= 0) {
            out.write(e++, i, j, dr, true);
          }
        }
      }
    });
  }
  if (order) {
    const auto neighbor = [&](int64_t e) -> int64_t {
      return out.narrow ? out.narrow[e] : out.wide[e];
    };
    std::fill_n(out.src_row, in.nodes + 1, 0);
    for (int64_t e = 0; e < live; ++e) {
      ++out.src_row[neighbor(e) + 1];
    }
    for (int64_t i = 0; i < in.nodes; ++i) {
      out.src_row[i + 1] += out.src_row[i];
    }
    std::vector<int64_t> cursor(out.src_row, out.src_row + in.nodes);
    for (int64_t e = 0; e < live; ++e) {
      out.order[cursor[neighbor(e)]++] = e;
    }
  }
  const double zero[3] = {};
  for (int64_t e = live; e < out.slots; ++e) {
    const int64_t i = in.nodes ? e % in.nodes : 0;
    out.write(e, i, i, zero, false);
    if (order) {
      out.order[e] = e;
    }
  }
}
}  // namespace
}  // namespace nv_matrix
}  // namespace deepmd

TORCH_LIBRARY_IMPL(deepmd, CPU, m) {
  m.impl("nv_matrix_to_canonical_into", &deepmd::nv_matrix::convert_cpu);
}
