// SPDX-License-Identifier: LGPL-3.0-or-later
#include "ewald.h"

#if defined(_OPENMP)
#include <omp.h>
#else
static int omp_get_num_threads() { return 1; }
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

  int index(int i, int j, int k) const {
    return ((i + half[0]) * size[1] + j + half[1]) * size[2] + k + half[2];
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
  const VALUETYPE vol = volume_cpu(region);
  const double vol_prefactor = 2.0 * M_PI * static_cast<double>(vol);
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
  force.assign(ncharge * 3, VALUETYPE(0));
  virial.assign(9, VALUETYPE(0));
  ener = 0;
  if (natoms == 0) {
    return;
  }

  int nthreads = 1;
#pragma omp parallel
  {
    if (0 == omp_get_thread_num()) {
      nthreads = omp_get_num_threads();
    }
  }

  const int zero = grid.count / 2;
  std::vector<std::vector<VALUETYPE> > thread_sqr(nthreads),
      thread_sqi(nthreads);
  for (int ii = 0; ii < nthreads; ++ii) {
    thread_sqr[ii].resize(grid.count, static_cast<VALUETYPE>(0));
    thread_sqi[ii].resize(grid.count, static_cast<VALUETYPE>(0));
  }
  // Accumulate charge structure factors over atoms.
#pragma omp parallel for num_threads(nthreads)
  for (int ii = 0; ii < natoms; ++ii) {
    int thread_id = omp_get_thread_num();
    VALUETYPE ir[3];
    convert_to_inter_cpu(ir, region, coord.data() + ii * 3);
    for (int mm0 = -grid.half[0]; mm0 <= grid.half[0]; ++mm0) {
      VALUETYPE mr[3];
      mr[0] = ir[0] * mm0;
      for (int mm1 = -grid.half[1]; mm1 <= grid.half[1]; ++mm1) {
        mr[1] = ir[1] * mm1;
        for (int mm2 = -grid.half[2]; mm2 <= grid.half[2]; ++mm2) {
          const int mc = grid.index(mm0, mm1, mm2);
          if (mc == zero) {
            continue;
          }
          mr[2] = ir[2] * mm2;
          VALUETYPE mdotr = 2. * M_PI * (mr[0] + mr[1] + mr[2]);
          thread_sqr[thread_id][mc] += charge[ii] * cos(mdotr);
          thread_sqi[thread_id][mc] += charge[ii] * sin(mdotr);
        }
      }
    }
  }
  std::vector<VALUETYPE> sqr(grid.count), sqi(grid.count);
  for (int ii = 0; ii < grid.count; ++ii) {
    for (int jj = 0; jj < nthreads; ++jj) {
      sqr[ii] += thread_sqr[jj][ii];
      sqi[ii] += thread_sqi[jj][ii];
    }
  }

  const VALUETYPE* rec_box = region.rec_boxt;
  const double beta = static_cast<double>(param.beta);

  std::vector<VALUETYPE> thread_ener(nthreads, 0.);
  std::vector<std::vector<VALUETYPE> > thread_force(nthreads);
  std::vector<std::vector<VALUETYPE> > thread_virial(nthreads);
  for (int ii = 0; ii < nthreads; ++ii) {
    thread_force[ii].resize(static_cast<size_t>(natoms) * 3, 0.);
    thread_virial[ii].resize(9, 0.);
  }
  // Sum energy and virial over nonzero reciprocal vectors and accumulate
  // the corresponding force on each atom.
#pragma omp parallel for num_threads(nthreads)
  for (int mc = 0; mc < grid.count; ++mc) {
    if (mc == zero) {
      continue;
    }
    const int thread_id = omp_get_thread_num();
    const auto frequency = grid.frequency(mc);
    VALUETYPE rm[3] = {0, 0, 0};
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < 3; ++k) {
        rm[k] += frequency[d] * rec_box[3 * d + k];
      }
    }
    const VALUETYPE nmm2 = dot3(rm, rm);
    // energy
    const double exponent =
        (M_PI * M_PI * static_cast<double>(nmm2)) / beta / beta;
    const VALUETYPE expnmm2 =
        static_cast<VALUETYPE>(std::exp(-exponent) / nmm2);
    if (expnmm2 == VALUETYPE(0)) {
      continue;
    }
    VALUETYPE eincr = expnmm2 * (sqr[mc] * sqr[mc] + sqi[mc] * sqi[mc]);
    thread_ener[thread_id] += eincr;
    // virial
    const VALUETYPE vpref =
        static_cast<VALUETYPE>(-2.0 * (1.0 + exponent) / nmm2);
    for (int dd0 = 0; dd0 < 3; ++dd0) {
      for (int dd1 = 0; dd1 < 3; ++dd1) {
        VALUETYPE tmp = vpref * rm[dd0] * rm[dd1];
        if (dd0 == dd1) {
          tmp += 1;
        }
        thread_virial[thread_id][dd0 * 3 + dd1] += eincr * tmp;
      }
    }
    // force
    for (int ii = 0; ii < natoms; ++ii) {
      VALUETYPE mdotr = (VALUETYPE)-2. * M_PI *
                        (coord[ii * 3 + 0] * rm[0] + coord[ii * 3 + 1] * rm[1] +
                         coord[ii * 3 + 2] * rm[2]);
      VALUETYPE tmpr = charge[ii] * cos(mdotr);
      VALUETYPE tmpi = charge[ii] * sin(mdotr);
      VALUETYPE cc =
          (VALUETYPE)4. * M_PI * (tmpr * sqi[mc] + tmpi * sqr[mc]) * expnmm2;
      thread_force[thread_id][ii * 3 + 0] -= rm[0] * cc;
      thread_force[thread_id][ii * 3 + 1] -= rm[1] * cc;
      thread_force[thread_id][ii * 3 + 2] -= rm[2] * cc;
    }
  }
  // reduce thread results
  for (int ii = 0; ii < nthreads; ++ii) {
    ener += thread_ener[ii];
  }
  for (int jj = 0; jj < 9; ++jj) {
    for (int ii = 0; ii < nthreads; ++ii) {
      virial[jj] += thread_virial[ii][jj];
    }
  }
  for (int jj = 0; jj < natoms * 3; ++jj) {
    for (int ii = 0; ii < nthreads; ++ii) {
      force[jj] += thread_force[ii][jj];
    }
  }

  ener /= (VALUETYPE)2. * M_PI * vol;
  ener *= ElectrostaticConvertion;
  for (int ii = 0; ii < 3 * natoms; ++ii) {
    force[ii] /= (VALUETYPE)2. * M_PI * vol;
    force[ii] *= ElectrostaticConvertion;
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    virial[ii] /= (VALUETYPE)2. * M_PI * vol;
    virial[ii] *= ElectrostaticConvertion;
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
