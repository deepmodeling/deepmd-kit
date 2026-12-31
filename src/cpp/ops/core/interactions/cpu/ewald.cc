// SPDX-License-Identifier: LGPL-3.0-or-later
#include "ewald.h"

#if defined(_OPENMP)
#include <omp.h>
#else
static int omp_get_max_threads() { return 1; }
static int omp_get_thread_num() { return 0; }
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "errors.h"

using namespace deepmd;

namespace {

// Each even grid dimension contributes frequencies from -half to +half,
// including both endpoints. The zero frequency occupies the middle slot.
struct ReciprocalGrid {
  std::array<int, 3> half;
  std::array<int, 3> size;
  int count = 1;

  template <typename T>
  ReciprocalGrid(const T* box, const EwaldParameters<T>& parameters) {
    const double spacing = static_cast<double>(parameters.spacing);
    constexpr int limit = std::numeric_limits<int>::max();
    // Bound each axis extent and the accumulated flat grid size before
    // converting to int or multiplying so reciprocal buffers remain indexable.
    for (int d = 0; d < 3; ++d) {
      const double length =
          std::hypot(std::hypot(static_cast<double>(box[3 * d]),
                                static_cast<double>(box[3 * d + 1])),
                     static_cast<double>(box[3 * d + 2]));
      if (!(std::isfinite(length) && length > 0.0)) {
        throw deepmd_exception(
            "Ewald simulation box vectors must be finite and have positive "
            "length.");
      }
      const int max_size = limit / count;
      const int max_dim = max_size - 1;
      const int max_even_dim = max_dim - (max_dim % 2);
      const double ratio = length / spacing;
      if (max_even_dim < 2 || !(std::isfinite(ratio) &&
                                ratio <= static_cast<double>(max_even_dim))) {
        throw deepmd_exception(
            "Ewald reciprocal grid size exceeds the integer index range.");
      }
      std::int64_t dim = std::max<std::int64_t>(
          2, static_cast<std::int64_t>(std::ceil(ratio)));
      if (static_cast<double>(dim) * spacing < length) {
        ++dim;
      }
      dim += dim & 1;
      if (dim > max_even_dim) {
        throw deepmd_exception(
            "Ewald reciprocal grid size exceeds the integer index range.");
      }
      half[d] = static_cast<int>(dim / 2);
      size[d] = static_cast<int>(dim + 1);
      count *= size[d];
    }
  }

  std::array<int, 3> frequency(int index) const {
    const int plane = index / size[2];
    return {plane / size[1] - half[0], plane % size[1] - half[1],
            index % size[2] - half[2]};
  }
};

}  // namespace

template <typename VALUETYPE>
void deepmd::ewald_recp(VALUETYPE& ener,
                        std::vector<VALUETYPE>& force,
                        std::vector<VALUETYPE>& virial,
                        const std::vector<VALUETYPE>& coord,
                        const std::vector<VALUETYPE>& charge,
                        const Region<VALUETYPE>& region,
                        const EwaldParameters<VALUETYPE>& param) {
  const size_t ncharge = charge.size();
  if (ncharge > static_cast<size_t>(std::numeric_limits<int>::max() / 3) ||
      coord.size() != ncharge * 3) {
    throw deepmd_exception(
        "Ewald coord size must equal 3 * charge.size() and fit within the "
        "integer index range.");
  }
  if (!(std::isfinite(param.spacing) && param.spacing > VALUETYPE(0))) {
    throw deepmd_exception(
        "Ewald spacing must be finite and strictly positive.");
  }
  if (!(std::isfinite(param.beta) && param.beta > VALUETYPE(0))) {
    throw deepmd_exception("Ewald beta must be finite and strictly positive.");
  }
  if (region.boxt == nullptr || region.rec_boxt == nullptr) {
    throw deepmd_exception("Ewald region box pointers must be non-null.");
  }
  // Invert the original lattice in double precision before removing periods.
  double box[9];
  std::copy_n(region.boxt, 9, box);
  const double determinant = detail::cell_determinant(box);
  const double vol_prefactor = M_PI * std::abs(determinant);
  if (!(std::isfinite(vol_prefactor) && vol_prefactor > 0.0)) {
    throw deepmd_exception(
        "Ewald simulation box volume must be finite and strictly positive.");
  }
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(region.rec_boxt[i])) {
      throw deepmd_exception(
          "Ewald region reciprocal box tensor must be finite.");
    }
  }

  const ReciprocalGrid grid(region.boxt, param);

  const int natoms = static_cast<int>(ncharge);
  if (natoms == 0) {
    force.clear();
    virial.assign(9, VALUETYPE(0));
    ener = 0;
    return;
  }

  double rec_box[9];
  detail::reciprocal_cell(rec_box, box, 1. / determinant);
  std::vector<std::array<double, 3>> positions(natoms);
  for (int i = 0; i < natoms; ++i) {
    const double coord_i[] = {coord[3 * i], coord[3 * i + 1], coord[3 * i + 2]};
    dotmv3(positions[i].data(), rec_box, coord_i);
    for (auto& u : positions[i]) {
      u -= std::nearbyint(u);
    }
  }

  // Real charges give conjugate structure factors at m and -m. The energy,
  // force and virial contributions coincide, so the prefactor includes both.
  const int frequencies = grid.count / 2;
  const int nthreads = std::min(frequencies, omp_get_max_threads());
  struct PartialSum {
    double energy = 0.;
    std::array<double, 9> virial{};
    std::vector<double> force;
    std::vector<std::array<double, 2>> phase;
  };
  std::vector<PartialSum> partials(nthreads);
  for (auto& sum : partials) {
    sum.force.resize(3 * ncharge);
    sum.phase.resize(ncharge);
  }
  const double beta = param.beta;
#pragma omp parallel for num_threads(nthreads)
  for (int mc = 0; mc < frequencies; ++mc) {
    auto& sum = partials[omp_get_thread_num()];
    const auto frequency = grid.frequency(mc);
    double rm[3] = {0, 0, 0};
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < 3; ++k) {
        rm[k] += frequency[d] * rec_box[3 * d + k];
      }
    }
    const double nmm2 = dot3(rm, rm);
    const double exponent = (M_PI * M_PI * nmm2) / beta / beta;
    const double weight = std::exp(-exponent) / nmm2;
    if (weight == 0.) {
      continue;
    }
    // Each charge's contribution to the structure factor also supplies
    // its phase derivative for the force at this frequency.
    double real = 0., imag = 0.;
    for (int i = 0; i < natoms; ++i) {
      const auto& s = positions[i];
      const double angle =
          2. * M_PI *
          (s[0] * frequency[0] + s[1] * frequency[1] + s[2] * frequency[2]);
      auto& z = sum.phase[i];
      z = {charge[i] * std::cos(angle), charge[i] * std::sin(angle)};
      real += z[0];
      imag += z[1];
    }
    const double energy = weight * (real * real + imag * imag);
    sum.energy += energy;
    const double vpref = -2. * (1. + exponent) / nmm2;
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < 3; ++k) {
        sum.virial[3 * d + k] += energy * ((d == k) + vpref * rm[d] * rm[k]);
      }
    }
    for (int i = 0; i < natoms; ++i) {
      const auto& z = sum.phase[i];
      const double factor = 4. * M_PI * weight * (z[1] * real - z[0] * imag);
      for (int d = 0; d < 3; ++d) {
        sum.force[i * 3 + d] += rm[d] * factor;
      }
    }
  }

  // The input coordinates and charges may also hold the results.
  force.resize(ncharge * 3);
  virial.resize(9);
  const double scale = ElectrostaticConvertion / vol_prefactor;
  double energy = 0.;
  for (const auto& sum : partials) {
    energy += sum.energy;
  }
  ener = energy * scale;
  for (int d = 0; d < 9; ++d) {
    double value = 0.;
    for (const auto& sum : partials) {
      value += sum.virial[d];
    }
    virial[d] = value * scale;
  }
  for (int k = 0; k < natoms * 3; ++k) {
    double value = 0.;
    for (const auto& sum : partials) {
      value += sum.force[k];
    }
    force[k] = value * scale;
  }
}

template void deepmd::ewald_recp<float>(float& ener,
                                        std::vector<float>& force,
                                        std::vector<float>& virial,
                                        const std::vector<float>& coord,
                                        const std::vector<float>& charge,
                                        const Region<float>& region,
                                        const EwaldParameters<float>& param);

template void deepmd::ewald_recp<double>(double& ener,
                                         std::vector<double>& force,
                                         std::vector<double>& virial,
                                         const std::vector<double>& coord,
                                         const std::vector<double>& charge,
                                         const Region<double>& region,
                                         const EwaldParameters<double>& param);
