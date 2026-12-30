// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_tab.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <vector>

#include "errors.h"
#include "utilities.h"

namespace {

struct PairTable {
  double minimum;
  double inverse_step;
  int intervals;
  int types;

  explicit PairTable(const double* info)
      : minimum(info[0]),
        inverse_step(1. / info[1]),
        intervals(static_cast<int>(info[2] + 0.1)),
        types(static_cast<int>(info[3] + 0.1)) {}

  void evaluate(double& energy,
                double& force,
                const double* coefficients,
                double distance) const {
    const double position = (distance - minimum) * inverse_step;
    if (position < 0) {
      std::ostringstream message;
      message << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "Pair distance " << distance
              << " is below the minimum tabulated distance " << minimum << '.';
      throw deepmd::deepmd_exception(message.str());
    }
    if (position >= intervals) {
      energy = force = 0;
      return;
    }
    const int index = static_cast<int>(position);
    const double x = position - index;
    const double* c = coefficients + 4 * index;
    const double partial = (c[0] * x + c[1]) * x + c[2];
    energy = partial * x + c[3];
    force = ((2. * c[0] * x + c[1]) * x + partial) * -inverse_step;
  }
};

}  // namespace

template <typename FPTYPE>
void deepmd::pair_tab_cpu(FPTYPE* energy,
                          FPTYPE* force,
                          FPTYPE* virial,
                          const double* p_table_info,
                          const double* p_table_data,
                          const FPTYPE* rij,
                          const FPTYPE* scale,
                          const int* type,
                          const int* nlist,
                          const int* natoms,
                          const std::vector<int>& sel_a,
                          const std::vector<int>& sel_r) {
  const PairTable table(p_table_info);
  const int nloc = natoms[0];
  const int nall = natoms[1];
  const int nnei = std::accumulate(sel_a.begin(), sel_a.end(), 0) +
                   std::accumulate(sel_r.begin(), sel_r.end(), 0);
  std::fill_n(energy, nloc, FPTYPE(0));
  std::fill_n(force, 3 * nall, FPTYPE(0));
  std::fill_n(virial, 9 * nall, FPTYPE(0));

  const auto accumulate = [&](int i, int slot, int neighbor_type,
                              const double* coefficients) {
    const int j = nlist[slot];
    if (j < 0) {
      return;
    }
    assert(type[j] == neighbor_type);
    const double dr[3] = {rij[3 * slot], rij[3 * slot + 1], rij[3 * slot + 2]};
    const double distance = std::sqrt(dot3(dr, dr));
    double value, radial_force;
    table.evaluate(value, radial_force, coefficients, distance);
    const double inverse = 1. / distance;
    energy[i] += 0.5 * value;
    for (int d = 0; d < 3; ++d) {
      const double f = radial_force * dr[d] * inverse * 0.5 * scale[i];
      force[3 * i + d] -= f;
      force[3 * j + d] += f;
      for (int k = 0; k < 3; ++k) {
        const double v =
            0.5 * radial_force * dr[d] * dr[k] * inverse * 0.5 * scale[i];
        virial[9 * i + 3 * d + k] += v;
        virial[9 * j + 3 * d + k] += v;
      }
    }
  };

  // Slots are grouped by type within each angular or radial section.
  const auto accumulate_row = [&](int i, int center_type) {
    assert(type[i] == center_type);
    int slot = i * nnei;
    for (const auto* counts : {&sel_a, &sel_r}) {
      for (std::size_t u = 0; u < counts->size(); ++u) {
        const double* coefficients =
            p_table_data +
            (center_type * table.types + u) * 4 * table.intervals;
        for (int k = 0; k < (*counts)[u]; ++k, ++slot) {
          accumulate(i, slot, u, coefficients);
        }
      }
    }
  };

  int i = 0;
  for (int t = 0; t < table.types; ++t) {
    const int end = i + natoms[2 + t];
    for (; i < end; ++i) {
      accumulate_row(i, t);
    }
  }
}

template void deepmd::pair_tab_cpu<float>(float* energy,
                                          float* force,
                                          float* virial,
                                          const double* table_info,
                                          const double* table_data,
                                          const float* rij,
                                          const float* scale,
                                          const int* type,
                                          const int* nlist,
                                          const int* natoms,
                                          const std::vector<int>& sel_a,
                                          const std::vector<int>& sel_r);

template void deepmd::pair_tab_cpu<double>(double* energy,
                                           double* force,
                                           double* virial,
                                           const double* table_info,
                                           const double* table_data,
                                           const double* rij,
                                           const double* scale,
                                           const int* type,
                                           const int* nlist,
                                           const int* natoms,
                                           const std::vector<int>& sel_a,
                                           const std::vector<int>& sel_r);
