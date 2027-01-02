// SPDX-License-Identifier: LGPL-3.0-or-later
#include "tabulation/points.h"

namespace deepmd::spline {
namespace {

template <Pass pass, Grid grid, typename T>
void evaluate(const Lookup<grid, T>& lookup) {
  const auto& [layout, table, x, count, width, vectors, scalars] = lookup;
#pragma omp parallel for
  for (std::int64_t i = 0; i < count; ++i) {
    const auto point = layout.locate(x[i]);
    const T* coeff = table + 6 * point.index * width;
    if constexpr (pass == Pass::Pullback) {
      T sum = 0;
      for (int k = 0; k < width; ++k) {
        sum += vectors[i * width + k] * point.slope(coeff + 6 * k);
      }
      scalars[i] = sum;
    } else {
      for (int k = 0; k < width; ++k) {
        vectors[i * width + k] = pass == Pass::Value
                                     ? point.value(coeff + 6 * k)
                                     : scalars[i] * point.slope(coeff + 6 * k);
      }
    }
  }
}

}  // namespace

template <Grid grid, typename T>
void evaluate_cpu(Pass pass, const Lookup<grid, T>& lookup) {
  switch (pass) {
    case Pass::Value:
      return evaluate<Pass::Value>(lookup);
    case Pass::Pullback:
      return evaluate<Pass::Pullback>(lookup);
    case Pass::Directional:
      return evaluate<Pass::Directional>(lookup);
  }
}

template void evaluate_cpu(Pass, const Lookup<Grid::Radial, float>&);
template void evaluate_cpu(Pass, const Lookup<Grid::Radial, double>&);
template void evaluate_cpu(Pass, const Lookup<Grid::Angular, float>&);
template void evaluate_cpu(Pass, const Lookup<Grid::Angular, double>&);

}  // namespace deepmd::spline
