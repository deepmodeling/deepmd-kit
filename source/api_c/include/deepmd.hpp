// SPDX-License-Identifier: LGPL-3.0-or-later
/*
Header-only DeePMD-kit C++ 11 library

This header-only library provides a C++ 11 interface to the DeePMD-kit C API.
*/

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "c_api.h"

namespace deepmd {
namespace hpp {
/**
 * @brief General DeePMD-kit exception. Throw if anything doesn't work.
 **/
struct deepmd_exception : public std::runtime_error {
 public:
  deepmd_exception() : runtime_error("DeePMD-kit C API Error!") {};
  deepmd_exception(const std::string& msg)
      : runtime_error(std::string("DeePMD-kit C API Error: ") + msg) {};
};
}  // namespace hpp
}  // namespace deepmd

/**
 * @brief Check if any exceptions throw in the C++ API. Throw if possible.
 */
#define DP_CHECK_OK(check_func, dp)                   \
  const char* err_msg = check_func(dp);               \
  if (std::strlen(err_msg)) {                         \
    std::string err_msg_str = std::string(err_msg);   \
    DP_DeleteChar(err_msg);                           \
    throw deepmd::hpp::deepmd_exception(err_msg_str); \
  }                                                   \
  DP_DeleteChar(err_msg);

template <typename FPTYPE>
inline void _DP_DeepPotCompute(DP_DeepPot* dp,
                               const int nframes,
                               const int natom,
                               const FPTYPE* coord,
                               const int* atype,
                               const FPTYPE* cell,
                               const FPTYPE* fparam,
                               const FPTYPE* aparam,
                               const FPTYPE* charge_spin,
                               double* energy,
                               FPTYPE* force,
                               FPTYPE* virial,
                               FPTYPE* atomic_energy,
                               FPTYPE* atomic_virial);

template <>
inline void _DP_DeepPotCompute<double>(DP_DeepPot* dp,
                                       const int nframes,
                                       const int natom,
                                       const double* coord,
                                       const int* atype,
                                       const double* cell,
                                       const double* fparam,
                                       const double* aparam,
                                       const double* charge_spin,
                                       double* energy,
                                       double* force,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial) {
  // charge_spin == nullptr keeps the version-2 entry point so models without a
  // charge/spin embedding still work against an older libdeepmd_c.
  if (charge_spin) {
    DP_DeepPotCompute3(dp, nframes, natom, coord, atype, cell, fparam, aparam,
                       charge_spin, energy, force, virial, atomic_energy,
                       atomic_virial);
  } else {
    DP_DeepPotCompute2(dp, nframes, natom, coord, atype, cell, fparam, aparam,
                       energy, force, virial, atomic_energy, atomic_virial);
  }
}

template <>
inline void _DP_DeepPotCompute<float>(DP_DeepPot* dp,
                                      const int nframes,
                                      const int natom,
                                      const float* coord,
                                      const int* atype,
                                      const float* cell,
                                      const float* fparam,
                                      const float* aparam,
                                      const float* charge_spin,
                                      double* energy,
                                      float* force,
                                      float* virial,
                                      float* atomic_energy,
                                      float* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotComputef3(dp, nframes, natom, coord, atype, cell, fparam, aparam,
                        charge_spin, energy, force, virial, atomic_energy,
                        atomic_virial);
  } else {
    DP_DeepPotComputef2(dp, nframes, natom, coord, atype, cell, fparam, aparam,
                        energy, force, virial, atomic_energy, atomic_virial);
  }
}

// support spin
template <typename FPTYPE>
inline void _DP_DeepSpinCompute(DP_DeepSpin* dp,
                                const int nframes,
                                const int natom,
                                const FPTYPE* coord,
                                const FPTYPE* spin,
                                const int* atype,
                                const FPTYPE* cell,
                                const FPTYPE* fparam,
                                const FPTYPE* aparam,
                                const FPTYPE* charge_spin,
                                double* energy,
                                FPTYPE* force,
                                FPTYPE* force_mag,
                                FPTYPE* virial,
                                FPTYPE* atomic_energy,
                                FPTYPE* atomic_virial);

template <>
inline void _DP_DeepSpinCompute<double>(DP_DeepSpin* dp,
                                        const int nframes,
                                        const int natom,
                                        const double* coord,
                                        const double* spin,
                                        const int* atype,
                                        const double* cell,
                                        const double* fparam,
                                        const double* aparam,
                                        const double* charge_spin,
                                        double* energy,
                                        double* force,
                                        double* force_mag,
                                        double* virial,
                                        double* atomic_energy,
                                        double* atomic_virial) {
  // charge_spin == nullptr keeps the version-2 entry point so models without a
  // charge/spin embedding still work against an older libdeepmd_c.
  if (charge_spin) {
    DP_DeepSpinCompute3(dp, nframes, natom, coord, spin, atype, cell, fparam,
                        aparam, charge_spin, energy, force, force_mag, virial,
                        atomic_energy, atomic_virial);
  } else {
    DP_DeepSpinCompute2(dp, nframes, natom, coord, spin, atype, cell, fparam,
                        aparam, energy, force, force_mag, virial, atomic_energy,
                        atomic_virial);
  }
}

template <>
inline void _DP_DeepSpinCompute<float>(DP_DeepSpin* dp,
                                       const int nframes,
                                       const int natom,
                                       const float* coord,
                                       const float* spin,
                                       const int* atype,
                                       const float* cell,
                                       const float* fparam,
                                       const float* aparam,
                                       const float* charge_spin,
                                       double* energy,
                                       float* force,
                                       float* force_mag,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial) {
  if (charge_spin) {
    DP_DeepSpinComputef3(dp, nframes, natom, coord, spin, atype, cell, fparam,
                         aparam, charge_spin, energy, force, force_mag, virial,
                         atomic_energy, atomic_virial);
  } else {
    DP_DeepSpinComputef2(dp, nframes, natom, coord, spin, atype, cell, fparam,
                         aparam, energy, force, force_mag, virial,
                         atomic_energy, atomic_virial);
  }
}

template <typename FPTYPE>
inline void _DP_DeepPotComputeNList(DP_DeepPot* dp,
                                    const int nframes,
                                    const int natom,
                                    const FPTYPE* coord,
                                    const int* atype,
                                    const FPTYPE* cell,
                                    const int nghost,
                                    const DP_Nlist* nlist,
                                    const int ago,
                                    const FPTYPE* fparam,
                                    const FPTYPE* aparam,
                                    const FPTYPE* charge_spin,
                                    double* energy,
                                    FPTYPE* force,
                                    FPTYPE* virial,
                                    FPTYPE* atomic_energy,
                                    FPTYPE* atomic_virial);

template <>
inline void _DP_DeepPotComputeNList<double>(DP_DeepPot* dp,
                                            const int nframes,
                                            const int natom,
                                            const double* coord,
                                            const int* atype,
                                            const double* cell,
                                            const int nghost,
                                            const DP_Nlist* nlist,
                                            const int ago,
                                            const double* fparam,
                                            const double* aparam,
                                            const double* charge_spin,
                                            double* energy,
                                            double* force,
                                            double* virial,
                                            double* atomic_energy,
                                            double* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotComputeNList3(dp, nframes, natom, coord, atype, cell, nghost,
                            nlist, ago, fparam, aparam, charge_spin, energy,
                            force, virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepPotComputeNList2(dp, nframes, natom, coord, atype, cell, nghost,
                            nlist, ago, fparam, aparam, energy, force, virial,
                            atomic_energy, atomic_virial);
  }
}

template <>
inline void _DP_DeepPotComputeNList<float>(DP_DeepPot* dp,
                                           const int nframes,
                                           const int natom,
                                           const float* coord,
                                           const int* atype,
                                           const float* cell,
                                           const int nghost,
                                           const DP_Nlist* nlist,
                                           const int ago,
                                           const float* fparam,
                                           const float* aparam,
                                           const float* charge_spin,
                                           double* energy,
                                           float* force,
                                           float* virial,
                                           float* atomic_energy,
                                           float* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotComputeNListf3(dp, nframes, natom, coord, atype, cell, nghost,
                             nlist, ago, fparam, aparam, charge_spin, energy,
                             force, virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepPotComputeNListf2(dp, nframes, natom, coord, atype, cell, nghost,
                             nlist, ago, fparam, aparam, energy, force, virial,
                             atomic_energy, atomic_virial);
  }
}

// support spin
template <typename FPTYPE>
inline void _DP_DeepSpinComputeNList(DP_DeepSpin* dp,
                                     const int nframes,
                                     const int natom,
                                     const FPTYPE* coord,
                                     const FPTYPE* spin,
                                     const int* atype,
                                     const FPTYPE* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     const FPTYPE* fparam,
                                     const FPTYPE* aparam,
                                     const FPTYPE* charge_spin,
                                     double* energy,
                                     FPTYPE* force,
                                     FPTYPE* force_mag,
                                     FPTYPE* virial,
                                     FPTYPE* atomic_energy,
                                     FPTYPE* atomic_virial);

template <>
inline void _DP_DeepSpinComputeNList<double>(DP_DeepSpin* dp,
                                             const int nframes,
                                             const int natom,
                                             const double* coord,
                                             const double* spin,
                                             const int* atype,
                                             const double* cell,
                                             const int nghost,
                                             const DP_Nlist* nlist,
                                             const int ago,
                                             const double* fparam,
                                             const double* aparam,
                                             const double* charge_spin,
                                             double* energy,
                                             double* force,
                                             double* force_mag,
                                             double* virial,
                                             double* atomic_energy,
                                             double* atomic_virial) {
  if (charge_spin) {
    DP_DeepSpinComputeNList3(dp, nframes, natom, coord, spin, atype, cell,
                             nghost, nlist, ago, fparam, aparam, charge_spin,
                             energy, force, force_mag, virial, atomic_energy,
                             atomic_virial);
  } else {
    DP_DeepSpinComputeNList2(dp, nframes, natom, coord, spin, atype, cell,
                             nghost, nlist, ago, fparam, aparam, energy, force,
                             force_mag, virial, atomic_energy, atomic_virial);
  }
}

template <>
inline void _DP_DeepSpinComputeNList<float>(DP_DeepSpin* dp,
                                            const int nframes,
                                            const int natom,
                                            const float* coord,
                                            const float* spin,
                                            const int* atype,
                                            const float* cell,
                                            const int nghost,
                                            const DP_Nlist* nlist,
                                            const int ago,
                                            const float* fparam,
                                            const float* aparam,
                                            const float* charge_spin,
                                            double* energy,
                                            float* force,
                                            float* force_mag,
                                            float* virial,
                                            float* atomic_energy,
                                            float* atomic_virial) {
  if (charge_spin) {
    DP_DeepSpinComputeNListf3(dp, nframes, natom, coord, spin, atype, cell,
                              nghost, nlist, ago, fparam, aparam, charge_spin,
                              energy, force, force_mag, virial, atomic_energy,
                              atomic_virial);
  } else {
    DP_DeepSpinComputeNListf2(dp, nframes, natom, coord, spin, atype, cell,
                              nghost, nlist, ago, fparam, aparam, energy, force,
                              force_mag, virial, atomic_energy, atomic_virial);
  }
}

template <typename FPTYPE>
inline void _DP_DeepPotComputeMixedType(DP_DeepPot* dp,
                                        const int nframes,
                                        const int natom,
                                        const FPTYPE* coord,
                                        const int* atype,
                                        const FPTYPE* cell,
                                        const FPTYPE* fparam,
                                        const FPTYPE* aparam,
                                        double* energy,
                                        FPTYPE* force,
                                        FPTYPE* virial,
                                        FPTYPE* atomic_energy,
                                        FPTYPE* atomic_virial);

template <>
inline void _DP_DeepPotComputeMixedType<double>(DP_DeepPot* dp,
                                                const int nframes,
                                                const int natom,
                                                const double* coord,
                                                const int* atype,
                                                const double* cell,
                                                const double* fparam,
                                                const double* aparam,
                                                double* energy,
                                                double* force,
                                                double* virial,
                                                double* atomic_energy,
                                                double* atomic_virial) {
  DP_DeepPotComputeMixedType(dp, nframes, natom, coord, atype, cell, fparam,
                             aparam, energy, force, virial, atomic_energy,
                             atomic_virial);
}

template <>
inline void _DP_DeepPotComputeMixedType<float>(DP_DeepPot* dp,
                                               const int nframes,
                                               const int natom,
                                               const float* coord,
                                               const int* atype,
                                               const float* cell,
                                               const float* fparam,
                                               const float* aparam,
                                               double* energy,
                                               float* force,
                                               float* virial,
                                               float* atomic_energy,
                                               float* atomic_virial) {
  DP_DeepPotComputeMixedTypef(dp, nframes, natom, coord, atype, cell, fparam,
                              aparam, energy, force, virial, atomic_energy,
                              atomic_virial);
}

template <typename FPTYPE>
inline void _DP_DeepPotModelDeviCompute(DP_DeepPotModelDevi* dp,
                                        const int natom,
                                        const FPTYPE* coord,
                                        const int* atype,
                                        const FPTYPE* cell,
                                        const FPTYPE* fparam,
                                        const FPTYPE* aparam,
                                        const FPTYPE* charge_spin,
                                        double* energy,
                                        FPTYPE* force,
                                        FPTYPE* virial,
                                        FPTYPE* atomic_energy,
                                        FPTYPE* atomic_virial);

template <>
inline void _DP_DeepPotModelDeviCompute<double>(DP_DeepPotModelDevi* dp,
                                                const int natom,
                                                const double* coord,
                                                const int* atype,
                                                const double* cell,
                                                const double* fparam,
                                                const double* aparam,
                                                const double* charge_spin,
                                                double* energy,
                                                double* force,
                                                double* virial,
                                                double* atomic_energy,
                                                double* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotModelDeviCompute3(dp, 1, natom, coord, atype, cell, fparam,
                                aparam, charge_spin, energy, force, virial,
                                atomic_energy, atomic_virial);
  } else {
    DP_DeepPotModelDeviCompute2(dp, 1, natom, coord, atype, cell, fparam,
                                aparam, energy, force, virial, atomic_energy,
                                atomic_virial);
  }
}

template <>
inline void _DP_DeepPotModelDeviCompute<float>(DP_DeepPotModelDevi* dp,
                                               const int natom,
                                               const float* coord,
                                               const int* atype,
                                               const float* cell,
                                               const float* fparam,
                                               const float* aparam,
                                               const float* charge_spin,
                                               double* energy,
                                               float* force,
                                               float* virial,
                                               float* atomic_energy,
                                               float* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotModelDeviComputef3(dp, 1, natom, coord, atype, cell, fparam,
                                 aparam, charge_spin, energy, force, virial,
                                 atomic_energy, atomic_virial);
  } else {
    DP_DeepPotModelDeviComputef2(dp, 1, natom, coord, atype, cell, fparam,
                                 aparam, energy, force, virial, atomic_energy,
                                 atomic_virial);
  }
}

template <typename FPTYPE>
inline void _DP_DeepSpinModelDeviCompute(DP_DeepSpinModelDevi* dp,
                                         const int natom,
                                         const FPTYPE* coord,
                                         const FPTYPE* spin,
                                         const int* atype,
                                         const FPTYPE* cell,
                                         const FPTYPE* fparam,
                                         const FPTYPE* aparam,
                                         const FPTYPE* charge_spin,
                                         double* energy,
                                         FPTYPE* force,
                                         FPTYPE* force_mag,
                                         FPTYPE* virial,
                                         FPTYPE* atomic_energy,
                                         FPTYPE* atomic_virial);

template <>
inline void _DP_DeepSpinModelDeviCompute<double>(DP_DeepSpinModelDevi* dp,
                                                 const int natom,
                                                 const double* coord,
                                                 const double* spin,
                                                 const int* atype,
                                                 const double* cell,
                                                 const double* fparam,
                                                 const double* aparam,
                                                 const double* charge_spin,
                                                 double* energy,
                                                 double* force,
                                                 double* force_mag,
                                                 double* virial,
                                                 double* atomic_energy,
                                                 double* atomic_virial) {
  // charge_spin == nullptr keeps the version-2 entry point so models without a
  // charge/spin embedding still work against an older libdeepmd_c.
  if (charge_spin) {
    DP_DeepSpinModelDeviCompute3(dp, 1, natom, coord, spin, atype, cell, fparam,
                                 aparam, charge_spin, energy, force, force_mag,
                                 virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepSpinModelDeviCompute2(dp, 1, natom, coord, spin, atype, cell, fparam,
                                 aparam, energy, force, force_mag, virial,
                                 atomic_energy, atomic_virial);
  }
}

template <>
inline void _DP_DeepSpinModelDeviCompute<float>(DP_DeepSpinModelDevi* dp,
                                                const int natom,
                                                const float* coord,
                                                const float* spin,
                                                const int* atype,
                                                const float* cell,
                                                const float* fparam,
                                                const float* aparam,
                                                const float* charge_spin,
                                                double* energy,
                                                float* force,
                                                float* force_mag,
                                                float* virial,
                                                float* atomic_energy,
                                                float* atomic_virial) {
  if (charge_spin) {
    DP_DeepSpinModelDeviComputef3(
        dp, 1, natom, coord, spin, atype, cell, fparam, aparam, charge_spin,
        energy, force, force_mag, virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepSpinModelDeviComputef2(dp, 1, natom, coord, spin, atype, cell,
                                  fparam, aparam, energy, force, force_mag,
                                  virial, atomic_energy, atomic_virial);
  }
}

template <typename FPTYPE>
inline void _DP_DeepPotModelDeviComputeNList(DP_DeepPotModelDevi* dp,
                                             const int natom,
                                             const FPTYPE* coord,
                                             const int* atype,
                                             const FPTYPE* cell,
                                             const int nghost,
                                             const DP_Nlist* nlist,
                                             const int ago,
                                             const FPTYPE* fparam,
                                             const FPTYPE* aparam,
                                             const FPTYPE* charge_spin,
                                             double* energy,
                                             FPTYPE* force,
                                             FPTYPE* virial,
                                             FPTYPE* atomic_energy,
                                             FPTYPE* atomic_virial);

template <>
inline void _DP_DeepPotModelDeviComputeNList<double>(DP_DeepPotModelDevi* dp,
                                                     const int natom,
                                                     const double* coord,
                                                     const int* atype,
                                                     const double* cell,
                                                     const int nghost,
                                                     const DP_Nlist* nlist,
                                                     const int ago,
                                                     const double* fparam,
                                                     const double* aparam,
                                                     const double* charge_spin,
                                                     double* energy,
                                                     double* force,
                                                     double* virial,
                                                     double* atomic_energy,
                                                     double* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotModelDeviComputeNList3(
        dp, 1, natom, coord, atype, cell, nghost, nlist, ago, fparam, aparam,
        charge_spin, energy, force, virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepPotModelDeviComputeNList2(dp, 1, natom, coord, atype, cell, nghost,
                                     nlist, ago, fparam, aparam, energy, force,
                                     virial, atomic_energy, atomic_virial);
  }
}

template <>
inline void _DP_DeepPotModelDeviComputeNList<float>(DP_DeepPotModelDevi* dp,
                                                    const int natom,
                                                    const float* coord,
                                                    const int* atype,
                                                    const float* cell,
                                                    const int nghost,
                                                    const DP_Nlist* nlist,
                                                    const int ago,
                                                    const float* fparam,
                                                    const float* aparam,
                                                    const float* charge_spin,
                                                    double* energy,
                                                    float* force,
                                                    float* virial,
                                                    float* atomic_energy,
                                                    float* atomic_virial) {
  if (charge_spin) {
    DP_DeepPotModelDeviComputeNListf3(
        dp, 1, natom, coord, atype, cell, nghost, nlist, ago, fparam, aparam,
        charge_spin, energy, force, virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepPotModelDeviComputeNListf2(dp, 1, natom, coord, atype, cell, nghost,
                                      nlist, ago, fparam, aparam, energy, force,
                                      virial, atomic_energy, atomic_virial);
  }
}

template <typename FPTYPE>
inline void _DP_DeepSpinModelDeviComputeNList(DP_DeepSpinModelDevi* dp,
                                              const int natom,
                                              const FPTYPE* coord,
                                              const FPTYPE* spin,
                                              const int* atype,
                                              const FPTYPE* cell,
                                              const int nghost,
                                              const DP_Nlist* nlist,
                                              const int ago,
                                              const FPTYPE* fparam,
                                              const FPTYPE* aparam,
                                              const FPTYPE* charge_spin,
                                              double* energy,
                                              FPTYPE* force,
                                              FPTYPE* force_mag,
                                              FPTYPE* virial,
                                              FPTYPE* atomic_energy,
                                              FPTYPE* atomic_virial);
template <>
inline void _DP_DeepSpinModelDeviComputeNList<double>(DP_DeepSpinModelDevi* dp,
                                                      const int natom,
                                                      const double* coord,
                                                      const double* spin,
                                                      const int* atype,
                                                      const double* cell,
                                                      const int nghost,
                                                      const DP_Nlist* nlist,
                                                      const int ago,
                                                      const double* fparam,
                                                      const double* aparam,
                                                      const double* charge_spin,
                                                      double* energy,
                                                      double* force,
                                                      double* force_mag,
                                                      double* virial,
                                                      double* atomic_energy,
                                                      double* atomic_virial) {
  if (charge_spin) {
    DP_DeepSpinModelDeviComputeNList3(dp, 1, natom, coord, spin, atype, cell,
                                      nghost, nlist, ago, fparam, aparam,
                                      charge_spin, energy, force, force_mag,
                                      virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepSpinModelDeviComputeNList2(
        dp, 1, natom, coord, spin, atype, cell, nghost, nlist, ago, fparam,
        aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial);
  }
}
template <>
inline void _DP_DeepSpinModelDeviComputeNList<float>(DP_DeepSpinModelDevi* dp,
                                                     const int natom,
                                                     const float* coord,
                                                     const float* spin,
                                                     const int* atype,
                                                     const float* cell,
                                                     const int nghost,
                                                     const DP_Nlist* nlist,
                                                     const int ago,
                                                     const float* fparam,
                                                     const float* aparam,
                                                     const float* charge_spin,
                                                     double* energy,
                                                     float* force,
                                                     float* force_mag,
                                                     float* virial,
                                                     float* atomic_energy,
                                                     float* atomic_virial) {
  if (charge_spin) {
    DP_DeepSpinModelDeviComputeNListf3(dp, 1, natom, coord, spin, atype, cell,
                                       nghost, nlist, ago, fparam, aparam,
                                       charge_spin, energy, force, force_mag,
                                       virial, atomic_energy, atomic_virial);
  } else {
    DP_DeepSpinModelDeviComputeNListf2(
        dp, 1, natom, coord, spin, atype, cell, nghost, nlist, ago, fparam,
        aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial);
  }
}

template <typename FPTYPE>
inline void _DP_DeepTensorComputeTensor(DP_DeepTensor* dt,
                                        const int natom,
                                        const FPTYPE* coord,
                                        const int* atype,
                                        const FPTYPE* cell,
                                        FPTYPE** tensor,
                                        int* size);

template <>
inline void _DP_DeepTensorComputeTensor<double>(DP_DeepTensor* dt,
                                                const int natom,
                                                const double* coord,
                                                const int* atype,
                                                const double* cell,
                                                double** tensor,
                                                int* size) {
  DP_DeepTensorComputeTensor(dt, natom, coord, atype, cell, tensor, size);
}

template <>
inline void _DP_DeepTensorComputeTensor<float>(DP_DeepTensor* dt,
                                               const int natom,
                                               const float* coord,
                                               const int* atype,
                                               const float* cell,
                                               float** tensor,
                                               int* size) {
  DP_DeepTensorComputeTensorf(dt, natom, coord, atype, cell, tensor, size);
}

template <typename FPTYPE>
inline void _DP_DeepTensorComputeTensorNList(DP_DeepTensor* dt,
                                             const int natom,
                                             const FPTYPE* coord,
                                             const int* atype,
                                             const FPTYPE* cell,
                                             const int nghost,
                                             const DP_Nlist* nlist,
                                             FPTYPE** tensor,
                                             int* size);

template <>
inline void _DP_DeepTensorComputeTensorNList<double>(DP_DeepTensor* dt,
                                                     const int natom,
                                                     const double* coord,
                                                     const int* atype,
                                                     const double* cell,
                                                     const int nghost,
                                                     const DP_Nlist* nlist,
                                                     double** tensor,
                                                     int* size) {
  DP_DeepTensorComputeTensorNList(dt, natom, coord, atype, cell, nghost, nlist,
                                  tensor, size);
}

template <>
inline void _DP_DeepTensorComputeTensorNList<float>(DP_DeepTensor* dt,
                                                    const int natom,
                                                    const float* coord,
                                                    const int* atype,
                                                    const float* cell,
                                                    const int nghost,
                                                    const DP_Nlist* nlist,
                                                    float** tensor,
                                                    int* size) {
  DP_DeepTensorComputeTensorNListf(dt, natom, coord, atype, cell, nghost, nlist,
                                   tensor, size);
}

template <typename FPTYPE>
inline void _DP_DeepTensorCompute(DP_DeepTensor* dt,
                                  const int natom,
                                  const FPTYPE* coord,
                                  const int* atype,
                                  const FPTYPE* cell,
                                  FPTYPE* global_tensor,
                                  FPTYPE* force,
                                  FPTYPE* virial,
                                  FPTYPE** atomic_energy,
                                  FPTYPE* atomic_virial,
                                  int* size_at);

template <>
inline void _DP_DeepTensorCompute<double>(DP_DeepTensor* dt,
                                          const int natom,
                                          const double* coord,
                                          const int* atype,
                                          const double* cell,
                                          double* global_tensor,
                                          double* force,
                                          double* virial,
                                          double** atomic_tensor,
                                          double* atomic_virial,
                                          int* size_at) {
  DP_DeepTensorCompute(dt, natom, coord, atype, cell, global_tensor, force,
                       virial, atomic_tensor, atomic_virial, size_at);
}

template <>
inline void _DP_DeepTensorCompute<float>(DP_DeepTensor* dt,
                                         const int natom,
                                         const float* coord,
                                         const int* atype,
                                         const float* cell,
                                         float* global_tensor,
                                         float* force,
                                         float* virial,
                                         float** atomic_tensor,
                                         float* atomic_virial,
                                         int* size_at) {
  DP_DeepTensorComputef(dt, natom, coord, atype, cell, global_tensor, force,
                        virial, atomic_tensor, atomic_virial, size_at);
}

template <typename FPTYPE>
inline void _DP_DeepTensorComputeNList(DP_DeepTensor* dt,
                                       const int natom,
                                       const FPTYPE* coord,
                                       const int* atype,
                                       const FPTYPE* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       FPTYPE* global_tensor,
                                       FPTYPE* force,
                                       FPTYPE* virial,
                                       FPTYPE** atomic_energy,
                                       FPTYPE* atomic_virial,
                                       int* size_at);

template <>
inline void _DP_DeepTensorComputeNList<double>(DP_DeepTensor* dt,
                                               const int natom,
                                               const double* coord,
                                               const int* atype,
                                               const double* cell,
                                               const int nghost,
                                               const DP_Nlist* nlist,
                                               double* global_tensor,
                                               double* force,
                                               double* virial,
                                               double** atomic_tensor,
                                               double* atomic_virial,
                                               int* size_at) {
  DP_DeepTensorComputeNList(dt, natom, coord, atype, cell, nghost, nlist,
                            global_tensor, force, virial, atomic_tensor,
                            atomic_virial, size_at);
}

template <>
inline void _DP_DeepTensorComputeNList<float>(DP_DeepTensor* dt,
                                              const int natom,
                                              const float* coord,
                                              const int* atype,
                                              const float* cell,
                                              const int nghost,
                                              const DP_Nlist* nlist,
                                              float* global_tensor,
                                              float* force,
                                              float* virial,
                                              float** atomic_tensor,
                                              float* atomic_virial,
                                              int* size_at) {
  DP_DeepTensorComputeNListf(dt, natom, coord, atype, cell, nghost, nlist,
                             global_tensor, force, virial, atomic_tensor,
                             atomic_virial, size_at);
}

template <typename FPTYPE>
inline void _DP_DipoleChargeModifierComputeNList(DP_DipoleChargeModifier* dcm,
                                                 const int natom,
                                                 const FPTYPE* coord,
                                                 const int* atype,
                                                 const FPTYPE* cell,
                                                 const int* pairs,
                                                 const int npairs,
                                                 const FPTYPE* delef_,
                                                 const int nghost,
                                                 const DP_Nlist* nlist,
                                                 FPTYPE* dfcorr_,
                                                 FPTYPE* dvcorr_);

template <>
inline void _DP_DipoleChargeModifierComputeNList<double>(
    DP_DipoleChargeModifier* dcm,
    const int natom,
    const double* coord,
    const int* atype,
    const double* cell,
    const int* pairs,
    const int npairs,
    const double* delef_,
    const int nghost,
    const DP_Nlist* nlist,
    double* dfcorr_,
    double* dvcorr_) {
  DP_DipoleChargeModifierComputeNList(dcm, natom, coord, atype, cell, pairs,
                                      npairs, delef_, nghost, nlist, dfcorr_,
                                      dvcorr_);
}

template <>
inline void _DP_DipoleChargeModifierComputeNList<float>(
    DP_DipoleChargeModifier* dcm,
    const int natom,
    const float* coord,
    const int* atype,
    const float* cell,
    const int* pairs,
    const int npairs,
    const float* delef_,
    const int nghost,
    const DP_Nlist* nlist,
    float* dfcorr_,
    float* dvcorr_) {
  DP_DipoleChargeModifierComputeNListf(dcm, natom, coord, atype, cell, pairs,
                                       npairs, delef_, nghost, nlist, dfcorr_,
                                       dvcorr_);
}

inline double* _DP_Get_Energy_Pointer(std::vector<double>& vec,
                                      const int nframes) {
  vec.resize(nframes);
  return vec.data();
}

inline double* _DP_Get_Energy_Pointer(double& vec, const int nframes) {
  if (nframes != 1) {
    throw deepmd::hpp::deepmd_exception(
        "Scalar energy requires one frame. Use std::vector<double> for "
        "multiple frames.");
  }
  return &vec;
}

namespace deepmd {
namespace hpp {
namespace detail {

inline int checked_count(size_t count, const char* field) {
  if (count > std::numeric_limits<int>::max()) {
    throw deepmd_exception(std::string(field) + " exceeds the C API range.");
  }
  return static_cast<int>(count);
}

// An empty domain represents one frame even when a rank owns no atoms.
inline int frame_count(size_t coord_size,
                       size_t natoms,
                       size_t box_size,
                       int nghost = 0) {
  const size_t nframes = natoms == 0 ? 1 : coord_size / 3 / natoms;
  if (nframes == 0 || nframes * natoms * 3 != coord_size) {
    throw deepmd_exception(
        "coord must contain three components per atom in each complete frame.");
  }
  checked_count(natoms, "Atom count");
  if (box_size != 0 && (box_size % 9 != 0 || box_size / 9 != nframes)) {
    throw deepmd_exception(
        "box must be empty or contain nine values per frame.");
  }
  if (nghost < 0 || static_cast<size_t>(nghost) > natoms) {
    throw deepmd_exception("nghost must be between zero and natoms.");
  }
  return checked_count(nframes, "Frame count");
}

inline size_t single_frame_atoms(size_t coord_size,
                                 size_t natoms,
                                 size_t box_size,
                                 int nghost = 0) {
  if (frame_count(coord_size, natoms, box_size, nghost) != 1) {
    throw deepmd_exception("This operation requires exactly one frame.");
  }
  return natoms;
}

inline size_t mixed_type_atoms(int nframes,
                               size_t coord_size,
                               size_t type_size,
                               size_t box_size) {
  if (nframes <= 0 || type_size % nframes != 0) {
    throw deepmd_exception(
        "Mixed types require a positive frame count and an equal number of "
        "atom types per frame.");
  }
  const size_t natoms = type_size / nframes;
  if (frame_count(coord_size, natoms, box_size) != nframes) {
    throw deepmd_exception("coord and atype must describe the same frames.");
  }
  return natoms;
}

template <typename T>
inline const T* checked_spin(const std::vector<T>& spin, size_t coord_size) {
  if (spin.size() != coord_size) {
    throw deepmd_exception("spin must contain one vector per atom per frame.");
  }
  return spin.data();
}

}  // namespace detail

/**
 * @brief Validate a runtime charge_spin vector and return a raw pointer to it
 * (or nullptr when empty, which falls back to the model's default_chg_spin).
 * @param[in] charge_spin The per-frame charge/spin values.
 * @param[in] dchgspin The model's charge/spin dimension (0 if unsupported).
 * @param[in] nframes The number of frames.
 * @param[out] charge_spin_tiled Scratch storage used when one frame's
 * charge_spin should be broadcast to all frames.
 * @return charge_spin.data() or charge_spin_tiled.data() if non-empty and
 * valid, otherwise nullptr.
 */
template <typename FPTYPE>
inline const FPTYPE* validate_charge_spin(
    const std::vector<FPTYPE>& charge_spin,
    const int dchgspin,
    const unsigned int nframes,
    std::vector<FPTYPE>& charge_spin_tiled) {
  charge_spin_tiled.clear();
  if (charge_spin.empty()) {
    return nullptr;
  }
  if (dchgspin == 0) {
    std::cerr << "WARNING: charge_spin was provided, but this model does not "
                 "support charge/spin conditioning. The provided charge_spin "
                 "will be ignored."
              << std::endl;
    return nullptr;
  }
  const size_t dim = static_cast<size_t>(dchgspin);
  const size_t expected_size = static_cast<size_t>(nframes) * dim;
  if (charge_spin.size() == expected_size) {
    return charge_spin.data();
  }
  if (charge_spin.size() == dim) {
    charge_spin_tiled.resize(expected_size);
    for (unsigned int ff = 0; ff < nframes; ++ff) {
      std::copy(charge_spin.begin(), charge_spin.end(),
                charge_spin_tiled.begin() + ff * dim);
    }
    return charge_spin_tiled.data();
  }
  throw deepmd::hpp::deepmd_exception(
      "the dim of charge_spin provided is not consistent with what the "
      "model uses");
}

/**
 * @brief Neighbor list.
 **/
struct InputNlist {
  InputNlist()
      : inum(0),
        ilist(nullptr),
        numneigh(nullptr),
        firstneigh(nullptr),
        nl(DP_NewNlist(0, nullptr, nullptr, nullptr)) {
    DP_CHECK_OK(DP_NlistCheckOK, nl);
  };
  InputNlist(int inum_, int* ilist_, int* numneigh_, int** firstneigh_)
      : inum(inum_),
        ilist(ilist_),
        numneigh(numneigh_),
        firstneigh(firstneigh_),
        nl(DP_NewNlist(inum_, ilist_, numneigh_, firstneigh_)) {
    DP_CHECK_OK(DP_NlistCheckOK, nl);
  };
  InputNlist(int inum_,
             int* ilist_,
             int* numneigh_,
             int** firstneigh_,
             int nswap,
             int* sendnum,
             int* recvnum,
             int* firstrecv,
             int** sendlist,
             int* sendproc,
             int* recvproc,
             void* world,
             int nprocs = 1)
      : inum(inum_),
        ilist(ilist_),
        numneigh(numneigh_),
        firstneigh(firstneigh_),
        nl(DP_NewNlist_comm(inum_,
                            ilist_,
                            numneigh_,
                            firstneigh_,
                            nswap,
                            sendnum,
                            recvnum,
                            firstrecv,
                            sendlist,
                            sendproc,
                            recvproc,
                            world,
                            nprocs)) {};
  InputNlist(const InputNlist&) = delete;
  InputNlist& operator=(const InputNlist&) = delete;
  InputNlist(InputNlist&& other) noexcept
      : nl(other.nl),
        inum(other.inum),
        ilist(other.ilist),
        numneigh(other.numneigh),
        firstneigh(other.firstneigh) {
    other.nl = nullptr;
  }
  InputNlist& operator=(InputNlist&& other) noexcept {
    if (this != &other) {
      DP_DeleteNlist(nl);
      nl = other.nl;
      inum = other.inum;
      ilist = other.ilist;
      numneigh = other.numneigh;
      firstneigh = other.firstneigh;
      other.nl = nullptr;
    }
    return *this;
  }
  ~InputNlist() {
    if (nl != nullptr) {
      DP_DeleteNlist(nl);
    }
  };
  /// @brief C API neighbor list.
  DP_Nlist* nl;
  /// @brief Number of core region atoms
  int inum;
  /// @brief Array stores the core region atom's index
  int* ilist;
  /// @brief Array stores the core region atom's neighbor atom number
  int* numneigh;
  /// @brief Array stores the core region atom's neighbor index
  int** firstneigh;
  /**
   * @brief Set mask for this neighbor list.
   */
  void set_mask(int mask) { DP_NlistSetMask(nl, mask); };
  /**
   * @brief Set mapping for this neighbor list.
   * @param mapping mapping from all atoms to real atoms, in size nall.
   */
  void set_mapping(int* mapping) { DP_NlistSetMapping(nl, mapping); };
};

/**
 * @brief Convert pbtxt to pb.
 * @param[in] fn_pb_txt Filename of the pb txt file.
 * @param[in] fn_pb Filename of the pb file.
 **/
void inline convert_pbtxt_to_pb(std::string fn_pb_txt, std::string fn_pb) {
  DP_ConvertPbtxtToPb(fn_pb_txt.c_str(), fn_pb.c_str());
};
/**
 * @brief Convert int vector to InputNlist.
 * @param[out] to_nlist Neighbor list with storage for each central atom.
 * @param[in] from_nlist Neighbor indices grouped by central atom.
 */
void inline convert_nlist(InputNlist& to_nlist,
                          std::vector<std::vector<int>>& from_nlist) {
  to_nlist.inum =
      detail::checked_count(from_nlist.size(), "Central atom count");
  for (int ii = 0; ii < to_nlist.inum; ++ii) {
    to_nlist.ilist[ii] = ii;
    to_nlist.numneigh[ii] =
        detail::checked_count(from_nlist[ii].size(), "Neighbor count");
    to_nlist.firstneigh[ii] = from_nlist[ii].data();
  }
  // delete the original nl
  DP_DeleteNlist(to_nlist.nl);
  to_nlist.nl = DP_NewNlist(to_nlist.inum, to_nlist.ilist, to_nlist.numneigh,
                            to_nlist.firstneigh);
}
/**
 * @brief Deep Potential Base Model.
 **/
class DeepBaseModel {
 public:
  /**
   * @brief DP Base Model constructor without initialization.
   **/
  DeepBaseModel() : dpbase(nullptr) {};
  virtual ~DeepBaseModel() {};

  /**
   * @brief Get the cutoff radius.
   * @return The cutoff radius.
   **/
  double cutoff() const {
    assert(dpbase);
    return DP_DeepBaseModelGetCutoff(dpbase);
  };
  /**
   * @brief Get the number of types.
   * @return The number of types.
   **/
  int numb_types() const {
    assert(dpbase);
    return DP_DeepBaseModelGetNumbTypes(dpbase);
  };
  /**
   * @brief Get the number of types with spin.
   * @return The number of types with spin.
   **/
  int numb_types_spin() const {
    assert(dpbase);
    return DP_DeepBaseModelGetNumbTypesSpin(dpbase);
  };
  /**
   * @brief Get the type map (element name of the atom types) of this model.
   * @param[out] type_map The type map of this model.
   **/
  void get_type_map(std::string& type_map) {
    const char* type_map_c = DP_DeepBaseModelGetTypeMap(dpbase);
    type_map.assign(type_map_c);
    DP_DeleteChar(type_map_c);
  };

  /** Method citation keys in archive order, empty when unspecified. */
  std::vector<std::string> get_citation_keys() const {
    std::vector<std::string> keys;
    while (const char* key =
               DP_DeepBaseModelGetCitationKey(dpbase, keys.size())) {
      keys.emplace_back(key);
    }
    return keys;
  }

  /**
   * @brief Print the summary of DeePMD-kit, including the version and the build
   * information.
   * @param[in] pre The prefix to each line.
   */
  void print_summary(const std::string& pre) const {
    DP_PrintSummary(pre.c_str());
  }
  /**
   * @brief Get the dimension of the frame parameter.
   * @return The dimension of the frame parameter.
   **/
  int dim_fparam() const {
    assert(dpbase);
    return dfparam;
  }
  /**
   * @brief Get the dimension of the atomic parameter.
   * @return The dimension of the atomic parameter.
   **/
  int dim_aparam() const {
    assert(dpbase);
    return daparam;
  }
  /**
   * @brief Check if the model has default frame parameters.
   * @return true if the model has default frame parameters.
   **/
  bool has_default_fparam() const {
    assert(dpbase);
    return has_default_fparam_;
  }

  /** Whether the current condition requires global normalization. */
  bool requires_global_natoms() const {
    return DP_DeepBaseModelRequiresGlobalNatoms(dpbase);
  }

  /** Set the global count of model atoms, excluding virtual types and ghosts.
   */
  void set_global_natoms(int64_t count) {
    DP_DeepBaseModelSetGlobalNatoms(dpbase, count);
    DP_CHECK_OK(DP_DeepBaseModelCheckOK, dpbase);
  }

 protected:
  DP_DeepBaseModel* dpbase;
  int dfparam;
  int daparam;
  bool aparam_nall;
  bool has_default_fparam_;
  template <typename VALUETYPE>
  void validate_fparam_aparam(const int& nframes,
                              const int& nloc,
                              const std::vector<VALUETYPE>& fparam,
                              const std::vector<VALUETYPE>& aparam) const {
    if (fparam.size() != dfparam &&
        fparam.size() != static_cast<size_t>(nframes) * dfparam &&
        !(fparam.empty() && has_default_fparam_)) {
      throw deepmd::hpp::deepmd_exception(
          "the dim of frame parameter provided is not consistent with what the "
          "model uses");
    }

    if (aparam.size() != static_cast<size_t>(daparam) * nloc &&
        aparam.size() != static_cast<size_t>(nframes) * daparam * nloc) {
      throw deepmd::hpp::deepmd_exception(
          "the dim of atom parameter provided is not consistent with what the "
          "model uses");
    }
  }
  template <typename VALUETYPE>
  void tile_fparam_aparam(std::vector<VALUETYPE>& out_param,
                          const int& nframes,
                          const size_t dparam,
                          const std::vector<VALUETYPE>& param) const {
    if (param.size() == dparam) {
      out_param.resize(static_cast<size_t>(nframes) * dparam);
      for (int ii = 0; ii < nframes; ++ii) {
        std::copy(param.begin(), param.end(),
                  out_param.begin() + static_cast<std::ptrdiff_t>(ii) * dparam);
      }
    } else if (param.size() == static_cast<size_t>(nframes) * dparam) {
      out_param = param;
    }
  }
};

/**
 * @brief Deep Potential.
 *
 * Energy is a scalar for a single frame or a vector with one value per frame.
 **/
class DeepPot : public DeepBaseModel {
 public:
  /**
   * @brief DP constructor without initialization.
   **/
  DeepPot() : dp(nullptr), dchgspin(0) {};
  ~DeepPot() { DP_DeleteDeepPot(dp); };
  /**
   * @brief DP constructor with initialization.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content The content of the frozen model file.
   **/
  DeepPot(const std::string& model,
          const int& gpu_rank = 0,
          const std::string& file_content = "")
      : dp(nullptr), dchgspin(0) {
    try {
      init(model, gpu_rank, file_content);
    } catch (...) {
      // Clean up and rethrow, as the destructor will not be called
      if (dp) {
        DP_DeleteDeepPot(dp);
      }
      throw;
    }
  };
  /**
   * @brief Initialize the DP.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content The content of the frozen model file.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "") {
    if (dp) {
      std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                   "nothing at the second call of initializer"
                << std::endl;
      return;
    }
    dp = DP_NewDeepPotWithParam2(model.c_str(), gpu_rank, file_content.c_str(),
                                 file_content.size());
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    dfparam = DP_DeepPotGetDimFParam(dp);
    daparam = DP_DeepPotGetDimAParam(dp);
    dchgspin = DP_DeepPotGetDimChgSpin(dp);
    aparam_nall = DP_DeepPotIsAParamNAll(dp);
    has_default_fparam_ = DP_DeepPotHasDefaultFParam(dp);
    dpbase = (DP_DeepBaseModel*)dp;
  };

  /**
   * @brief Get the dimension of the charge/spin embedding input.
   * @return The dimension of the charge/spin input (0 if the model has no
   *charge/spin embedding).
   **/
  int dim_chg_spin() const {
    assert(dp);
    return dchgspin;
  }

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * It becomes the condition of every later evaluation that is not given one
   * explicitly. Intended to be called once, before the first evaluation.
   * @param[in] charge_spin The condition, of length dim_chg_spin().
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) {
    assert(dp);
    DP_DeepPotSetChargeSpin(dp, charge_spin.data(),
                            static_cast<int>(charge_spin.size()));
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  }

  /**
   * @brief Evaluate a device-resident edge graph with FP64 edge vectors.
   *
   * Edge, coordinate, type, and output pointers reside on the model device.
   * Frame and atomic parameters remain host-resident because LAMMPS assembles
   * them from computes, fixes, and pair-style settings.
   */
  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const double* d_edge_vec,
                         const int nloc,
                         const int nedge,
                         const std::vector<double>& fparam,
                         const std::vector<double>& aparam,
                         const int nall_nodes = 0,
                         const InputNlist* comm_nlist = nullptr) {
    DP_DeepPotComputeEdgesGPU(dp, d_atom_energy, d_force, d_atom_virial,
                              d_coord, d_atype, d_edge_index, d_edge_vec, nloc,
                              nedge, fparam.empty() ? nullptr : fparam.data(),
                              static_cast<int64_t>(fparam.size()),
                              aparam.empty() ? nullptr : aparam.data(),
                              static_cast<int64_t>(aparam.size()), nall_nodes,
                              comm_nlist != nullptr ? comm_nlist->nl : nullptr);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  }

  /**
   * @brief Evaluate a device-resident edge graph with FP32 edge vectors.
   */
  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const float* d_edge_vec,
                         const int nloc,
                         const int nedge,
                         const std::vector<double>& fparam,
                         const std::vector<double>& aparam,
                         const int nall_nodes = 0,
                         const InputNlist* comm_nlist = nullptr) {
    DP_DeepPotComputeEdgesGPUFloat32(
        dp, d_atom_energy, d_force, d_atom_virial, d_coord, d_atype,
        d_edge_index, d_edge_vec, nloc, nedge,
        fparam.empty() ? nullptr : fparam.data(),
        static_cast<int64_t>(fparam.size()),
        aparam.empty() ? nullptr : aparam.data(),
        static_cast<int64_t>(aparam.size()), nall_nodes,
        comm_nlist != nullptr ? comm_nlist->nl : nullptr);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  }

  /**
   * @brief Evaluate a compact canonical graph on the model device.
   *
   * ``d_virial`` may be null when the virial is not requested.
   * ``d_atom_virial`` may be null, and then so may the source CSR unless
   * canonical_graph_requires_source_csr() holds. ``d_coord`` holds the node
   * positions, ``world`` the MPI communicator of a system on several ranks
   * and ``box`` the cell of a periodic system, which a model with a
   * long-range module reads (has_long_range()). ``halo`` is the halo exchange
   * of a node set with halo nodes, which a model with further message-passing
   * blocks reads (canonical_graph_requires_halo()) with ``world``. A null
   * pointer omits any of them for a model that does not read it. A non-null
   * ``stream`` is the caller's accelerator stream on the model device. The
   * arguments have the semantics of DP_DPA4ComputeCanonicalGraphGPU2.
   */
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const int64_t* d_destination_row_ptr,
                                   const int64_t* d_source_row_ptr,
                                   const int64_t* d_source_order,
                                   const double* d_coord,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const double* box,
                                   const int64_t nloc,
                                   const int64_t nall_nodes,
                                   const int64_t edge_storage,
                                   void* stream = nullptr,
                                   const DP_CanonicalStep* step = nullptr) {
    DP_DPA4ComputeCanonicalGraphGPUStep(
        dp, d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
        index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
        d_source_order, d_coord, world, halo, box, nloc, nall_nodes,
        edge_storage, stream, step);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  }

  /**
   * @brief Query whether every compact canonical evaluation reads the source
   * CSR.
   */
  bool canonical_graph_requires_source_csr() const {
    const bool result = DP_DeepPotCanonicalGraphRequiresSourceCSR(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether a compact producer can bind a physical image list.
   * @since API version 34
   */
  bool supports_direct_graph() const {
    const bool result = DP_DeepPotSupportsDirectGraph(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether a compact canonical evaluation of a node set with
   * halo nodes requires its halo exchange; see
   * DP_DeepPotCanonicalGraphRequiresHalo.
   */
  bool canonical_graph_requires_halo() const {
    const bool result = DP_DeepPotCanonicalGraphRequiresHalo(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether the model carries a long-range module, which
   * evaluates complete systems; see DP_DeepPotHasLongRange.
   */
  bool has_long_range() const {
    const bool result = DP_DeepPotHasLongRange(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether the loaded artifact supports device-edge inference.
   */
  bool supports_device_edge_inference() const {
    const bool result = DP_DeepPotSupportsDeviceEdgeInference(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether the loaded artifact expects FP32 edge vectors.
   */
  bool uses_fp32_edge_vectors() const {
    const bool result = DP_DeepPotUsesFP32EdgeVectors(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether the compact canonical graph ABI is active.
   */
  bool uses_canonical_graph_inference() const {
    const bool result = DP_DeepPotUsesCanonicalGraphInference(dp);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
    return result;
  }

  /**
   * @brief Evaluate the energy, force and virial by using this DP.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size());
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotCompute<VALUETYPE>(dp, nframes, natoms, coord_, atype_, box_,
                                  fparam__, aparam__, charge_spin__, ener_,
                                  force_, virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  };
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size());
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    atom_energy.resize(static_cast<size_t>(nframes) * natoms);
    atom_virial.resize(static_cast<size_t>(nframes) * natoms * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_ener_ = atom_energy.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotCompute<VALUETYPE>(
        dp, nframes, natoms, coord_, atype_, box_, fparam__, aparam__,
        charge_spin__, ener_, force_, virial_, atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  };

  /**
   * @brief Evaluate the energy, force and virial by using this DP with the
   *neighbor list.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size(), nghost);
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotComputeNList<VALUETYPE>(dp, nframes, natoms, coord_, atype_,
                                       box_, nghost, lmp_list.nl, ago, fparam__,
                                       aparam__, charge_spin__, ener_, force_,
                                       virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  };
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP with the neighbor list.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size(), nghost);
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    atom_energy.resize(static_cast<size_t>(nframes) * natoms);
    atom_virial.resize(static_cast<size_t>(nframes) * natoms * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_ener_ = atom_energy.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotComputeNList<VALUETYPE>(dp, nframes, natoms, coord_, atype_,
                                       box_, nghost, lmp_list.nl, ago, fparam__,
                                       aparam__, charge_spin__, ener_, force_,
                                       virial_, atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  };
  /**
   * @brief Evaluate the energy, force and virial by using this DP with the
   *mixed type.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] nframes The number of frames.
   * @param[in] coord The coordinates of atoms, with size nframes x natoms x 3.
   * @param[in] atype The atom types, with size nframes x natoms.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_mixed_type(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      const int& nframes,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>()) {
    const size_t natoms = detail::mixed_type_atoms(nframes, coord.size(),
                                                   atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();

    _DP_DeepPotComputeMixedType<VALUETYPE>(dp, nframes, natoms, coord_, atype_,
                                           box_, fparam__, aparam__, ener_,
                                           force_, virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  };
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP with the mixed type.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] nframes The number of frames.
   * @param[in] coord The coordinates of atoms, with size nframes x natoms x 3.
   * @param[in] atype The atom types, with size nframes x natoms.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_mixed_type(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const int& nframes,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>()) {
    const size_t natoms = detail::mixed_type_atoms(nframes, coord.size(),
                                                   atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    atom_energy.resize(static_cast<size_t>(nframes) * natoms);
    atom_virial.resize(static_cast<size_t>(nframes) * natoms * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_ener_ = atom_energy.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();

    _DP_DeepPotComputeMixedType<VALUETYPE>(
        dp, nframes, natoms, coord_, atype_, box_, fparam__, aparam__, ener_,
        force_, virial_, atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepPotCheckOK, dp);
  };

 private:
  DP_DeepPot* dp;
  int dchgspin;
};

/**
 * @brief Deep Spin.
 *
 * Energy is a scalar for a single frame or a vector with one value per frame.
 **/
class DeepSpin : public DeepBaseModel {
 public:
  /**
   * @brief DP constructor without initialization.
   **/
  DeepSpin() : dp(nullptr), dchgspin(0) {};
  ~DeepSpin() { DP_DeleteDeepSpin(dp); };
  /**
   * @brief DP constructor with initialization.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content The content of the frozen model file.
   **/
  DeepSpin(const std::string& model,
           const int& gpu_rank = 0,
           const std::string& file_content = "")
      : dp(nullptr), dchgspin(0) {
    try {
      init(model, gpu_rank, file_content);
    } catch (...) {
      // Clean up and rethrow, as the destructor will not be called
      if (dp) {
        DP_DeleteDeepSpin(dp);
      }
      throw;
    }
  };
  /**
   * @brief Initialize the DP.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content The content of the frozen model file.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "") {
    if (dp) {
      std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                   "nothing at the second call of initializer"
                << std::endl;
      return;
    }
    dp = DP_NewDeepSpinWithParam2(model.c_str(), gpu_rank, file_content.c_str(),
                                  file_content.size());
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
    dfparam = DP_DeepSpinGetDimFParam(dp);
    daparam = DP_DeepSpinGetDimAParam(dp);
    dchgspin = DP_DeepSpinGetDimChgSpin(dp);
    aparam_nall = DP_DeepSpinIsAParamNAll(dp);
    has_default_fparam_ = DP_DeepSpinHasDefaultFParam(dp);
    dpbase = (DP_DeepBaseModel*)dp;
  };

  /** Return magnetic-type flags in model type order, or an empty vector
   * when the backend supplies no magnetic-type metadata. */
  std::vector<bool> get_use_spin() const {
    std::vector<int> flags(numb_types());
    const int n =
        DP_DeepSpinGetUseSpin(dp, flags.data(), static_cast<int>(flags.size()));
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
    return std::vector<bool>(flags.begin(), flags.begin() + n);
  }

  /**
   * @brief Get the dimension of the charge/spin embedding input.
   * @return The dimension of the charge/spin input (0 if the model has no
   *charge/spin embedding).
   **/
  int dim_chg_spin() const {
    assert(dp);
    return dchgspin;
  }

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * It becomes the condition of every later evaluation that is not given one
   * explicitly. Intended to be called once, before the first evaluation.
   * @param[in] charge_spin The condition, of length dim_chg_spin().
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) {
    assert(dp);
    DP_DeepSpinSetChargeSpin(dp, charge_spin.data(),
                             static_cast<int>(charge_spin.size()));
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
  }

  /**
   * @brief Evaluate a compact canonical graph on the model device.
   *
   * Graph, moment, and output pointers reside on the model device; the halo
   * rows of the moment carry their owner's value. ``d_virial`` may be null
   * when the virial is not requested. ``d_atom_virial`` may be null, and then
   * so may the source CSR unless canonical_graph_requires_source_csr()
   * holds. ``world`` and ``halo`` are the MPI communicator
   * of a system on several ranks and the halo exchange of a node set with
   * halo nodes, which a model with further message-passing blocks reads
   * (canonical_graph_requires_halo()); a null pointer omits either for a
   * model that does not read it. A non-null ``stream`` is the caller's
   * accelerator stream on the model device, with the semantics of
   * DP_DPA4ComputeCanonicalGraphGPU2.
   */
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_force_mag,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const int64_t* d_destination_row_ptr,
                                   const int64_t* d_source_row_ptr,
                                   const int64_t* d_source_order,
                                   const float* d_spin,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const int64_t nloc,
                                   const int64_t nall_nodes,
                                   const int64_t edge_storage,
                                   void* stream = nullptr,
                                   const DP_CanonicalStep* step = nullptr) {
    DP_DPA4SpinComputeCanonicalGraphGPUStep(
        dp, d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial,
        d_atype, d_source, index_width, d_edge_vec, d_destination_row_ptr,
        d_source_row_ptr, d_source_order, d_spin, world, halo, nloc, nall_nodes,
        edge_storage, stream, step);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
  }

  /**
   * @brief Query whether the compact canonical graph ABI is active.
   */
  bool uses_canonical_graph_inference() const {
    const bool result = DP_DeepSpinUsesCanonicalGraphInference(dp);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether every compact canonical evaluation reads the source
   * CSR; see DP_DeepSpinCanonicalGraphRequiresSourceCSR.
   */
  bool canonical_graph_requires_source_csr() const {
    const bool result = DP_DeepSpinCanonicalGraphRequiresSourceCSR(dp);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether a compact canonical evaluation of a node set with
   * halo nodes requires its halo exchange; see
   * DP_DeepSpinCanonicalGraphRequiresHalo.
   */
  bool canonical_graph_requires_halo() const {
    const bool result = DP_DeepSpinCanonicalGraphRequiresHalo(dp);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
    return result;
  }

  /**
   * @brief Query whether the native spin scheme is active.
   */
  bool uses_native_spin_scheme() const {
    const bool result = DP_DeepSpinUsesNativeSpinScheme(dp);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
    return result;
  }

  /**
   * @brief Evaluate the energy, force, magnetic force and virial by using this
   *DP spin model.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& force_mag,
      std::vector<VALUETYPE>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size());
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    force_mag.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* force_mag_ = force_mag.data();
    VALUETYPE* virial_ = virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepSpinCompute<VALUETYPE>(
        dp, nframes, natoms, coord_, spin_, atype_, box_, fparam__, aparam__,
        charge_spin__, ener_, force_, force_mag_, virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
  };

  /**
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   *and atomic virial by using this DP spin model.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& force_mag,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size());
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    force_mag.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    atom_energy.resize(static_cast<size_t>(nframes) * natoms);
    atom_virial.resize(static_cast<size_t>(nframes) * natoms * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* force_mag_ = force_mag.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_ener_ = atom_energy.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepSpinCompute<VALUETYPE>(dp, nframes, natoms, coord_, spin_, atype_,
                                   box_, fparam__, aparam__, charge_spin__,
                                   ener_, force_, force_mag_, virial_,
                                   atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
  };

  /**
   * @brief Evaluate the energy, force, magnetic force and virial by using this
   * DP spin model with the neighbor list.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& force_mag,
      std::vector<VALUETYPE>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size(), nghost);
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    force_mag.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* force_mag_ = force_mag.data();
    VALUETYPE* virial_ = virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);
    _DP_DeepSpinComputeNList<VALUETYPE>(
        dp, nframes, natoms, coord_, spin_, atype_, box_, nghost, lmp_list.nl,
        ago, fparam__, aparam__, charge_spin__, ener_, force_, force_mag_,
        virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
  };

  /**
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   * and atomic virial by using this DP spin model with the neighbor list.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @warning Natoms should not be zero when computing multiple frames.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(
      ENERGYVTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& force_mag,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    const int nframes =
        detail::frame_count(coord.size(), atype.size(), box.size(), nghost);
    const size_t natoms = atype.size();
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    double* ener_ = _DP_Get_Energy_Pointer(ener, nframes);
    force.resize(coord.size());
    force_mag.resize(coord.size());
    virial.resize(static_cast<size_t>(nframes) * 9);
    atom_energy.resize(static_cast<size_t>(nframes) * natoms);
    atom_virial.resize(static_cast<size_t>(nframes) * natoms * 9);
    VALUETYPE* force_ = force.data();
    VALUETYPE* force_mag_ = force_mag.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_ener_ = atom_energy.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);
    _DP_DeepSpinComputeNList<VALUETYPE>(
        dp, nframes, natoms, coord_, spin_, atype_, box_, nghost, lmp_list.nl,
        ago, fparam__, aparam__, charge_spin__, ener_, force_, force_mag_,
        virial_, atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepSpinCheckOK, dp);
  };

 private:
  DP_DeepSpin* dp;
  int dchgspin;
};

/**
 * @brief Deep Potential base model deviation.
 **/
class DeepBaseModelDevi {
 public:
  /**
   * @brief DP model deviation constructor without initialization.
   **/
  DeepBaseModelDevi() : dpbase(nullptr) {};
  virtual ~DeepBaseModelDevi() {};

  /**
   * @brief Get the cutoff radius.
   * @return The cutoff radius.
   **/
  double cutoff() const {
    assert(dpbase);
    return DP_DeepBaseModelDeviGetCutoff(dpbase);
  };
  /**
   * @brief Get the number of types.
   * @return The number of types.
   **/
  int numb_types() const {
    assert(dpbase);
    return DP_DeepBaseModelDeviGetNumbTypes(dpbase);
  };
  /**
   * @brief Get the number of types with spin.
   * @return The number of types with spin.
   **/
  int numb_types_spin() const {
    assert(dpbase);
    return DP_DeepBaseModelDeviGetNumbTypesSpin(dpbase);
  };
  /**
   * @brief Get the dimension of the frame parameter.
   * @return The dimension of the frame parameter.
   **/
  int dim_fparam() const {
    assert(dpbase);
    return dfparam;
  }
  /**
   * @brief Get the dimension of the atomic parameter.
   * @return The dimension of the atomic parameter.
   **/
  int dim_aparam() const {
    assert(dpbase);
    return daparam;
  }
  /**
   * @brief Check if the model has default frame parameters.
   * @return true if the model has default frame parameters.
   **/
  bool has_default_fparam() const {
    assert(dpbase);
    return has_default_fparam_;
  }
  /**
   * @brief Get the dimension of the charge/spin input.
   * @return Always 0; charge_spin is not supported via the C-API path.
   **/
  int dim_chg_spin() const { return 0; }
  /**
   * @param[out] avg The average of vectors.
   * @param[in] xx The vectors of all models.
   **/
  template <typename VALUETYPE>
  void compute_avg(std::vector<VALUETYPE>& avg,
                   const std::vector<std::vector<VALUETYPE>>& xx) {
    assert(xx.size() == numb_models);
    if (numb_models == 0) {
      return;
    }

    avg.resize(xx[0].size());
    fill(avg.begin(), avg.end(), VALUETYPE(0.));

    for (unsigned ii = 0; ii < numb_models; ++ii) {
      for (unsigned jj = 0; jj < avg.size(); ++jj) {
        avg[jj] += xx[ii][jj];
      }
    }

    for (unsigned jj = 0; jj < avg.size(); ++jj) {
      avg[jj] /= VALUETYPE(numb_models);
    }
  };
  /**
   * @brief Compute the standard deviation of vectors.
   * @param[out] std The standard deviation of vectors.
   * @param[in] avg The average of vectors.
   * @param[in] xx The vectors of all models.
   * @param[in] stride The stride to compute the deviation.
   **/
  template <typename VALUETYPE>
  void compute_std(std::vector<VALUETYPE>& std,
                   const std::vector<VALUETYPE>& avg,
                   const std::vector<std::vector<VALUETYPE>>& xx,
                   const int& stride) {
    assert(xx.size() == numb_models);
    if (numb_models == 0) {
      return;
    }

    unsigned ndof = avg.size();
    unsigned nloc = ndof / stride;
    assert(nloc * stride == ndof);

    std.resize(nloc);
    fill(std.begin(), std.end(), VALUETYPE(0.));

    for (unsigned ii = 0; ii < numb_models; ++ii) {
      for (unsigned jj = 0; jj < nloc; ++jj) {
        const VALUETYPE* tmp_f = &(xx[ii][static_cast<size_t>(jj) * stride]);
        const VALUETYPE* tmp_avg = &(avg[static_cast<size_t>(jj) * stride]);
        for (unsigned dd = 0; dd < stride; ++dd) {
          VALUETYPE vdiff = tmp_f[dd] - tmp_avg[dd];
          std[jj] += vdiff * vdiff;
        }
      }
    }

    for (unsigned jj = 0; jj < nloc; ++jj) {
      std[jj] = sqrt(std[jj] / VALUETYPE(numb_models));
    }
  };
  /**
   * @brief Compute the relative standard deviation of vectors.
   * @param[out] std The standard deviation of vectors.
   * @param[in] avg The average of vectors.
   * @param[in] eps The level parameter for computing the deviation.
   * @param[in] stride The stride to compute the deviation.
   **/
  template <typename VALUETYPE>
  void compute_relative_std(std::vector<VALUETYPE>& std,
                            const std::vector<VALUETYPE>& avg,
                            const VALUETYPE eps,
                            const int& stride) {
    unsigned ndof = avg.size();
    unsigned nloc = std.size();
    assert(nloc * stride == ndof);

    for (unsigned ii = 0; ii < nloc; ++ii) {
      const VALUETYPE* tmp_avg = &(avg[static_cast<size_t>(ii) * stride]);
      VALUETYPE f_norm = 0.0;
      for (unsigned dd = 0; dd < stride; ++dd) {
        f_norm += tmp_avg[dd] * tmp_avg[dd];
      }
      f_norm = sqrt(f_norm);
      std[ii] /= f_norm + eps;
    }
  };
  /**
   * @brief Compute the standard deviation of forces.
   * @param[out] std The standard deviation of forces.
   * @param[in] avg The average of forces.
   * @param[in] xx The vectors of all forces.
   **/
  template <typename VALUETYPE>
  void compute_std_f(std::vector<VALUETYPE>& std,
                     const std::vector<VALUETYPE>& avg,
                     const std::vector<std::vector<VALUETYPE>>& xx) {
    compute_std(std, avg, xx, 3);
  };
  /**
   * @brief Compute the relative standard deviation of forces.
   * @param[out] std The relative standard deviation of forces.
   * @param[in] avg The relative average of forces.
   * @param[in] eps The level parameter for computing the deviation.
   **/
  template <typename VALUETYPE>
  void compute_relative_std_f(std::vector<VALUETYPE>& std,
                              const std::vector<VALUETYPE>& avg,
                              const VALUETYPE eps) {
    compute_relative_std(std, avg, eps, 3);
  };

 protected:
  DP_DeepBaseModelDevi* dpbase;
  int numb_models;
  int dfparam;
  int daparam;
  bool aparam_nall;
  bool has_default_fparam_;
  template <typename VALUETYPE>
  void validate_fparam_aparam(const int& nframes,
                              const int& nloc,
                              const std::vector<VALUETYPE>& fparam,
                              const std::vector<VALUETYPE>& aparam) const {
    if (fparam.size() != dfparam &&
        fparam.size() != static_cast<size_t>(nframes) * dfparam &&
        !(fparam.empty() && has_default_fparam_)) {
      throw deepmd::hpp::deepmd_exception(
          "the dim of frame parameter provided is not consistent with what the "
          "model uses");
    }

    if (aparam.size() != static_cast<size_t>(daparam) * nloc &&
        aparam.size() != static_cast<size_t>(nframes) * daparam * nloc) {
      throw deepmd::hpp::deepmd_exception(
          "the dim of atom parameter provided is not consistent with what the "
          "model uses");
    }
  }
  template <typename VALUETYPE>
  void tile_fparam_aparam(std::vector<VALUETYPE>& out_param,
                          const int& nframes,
                          const size_t dparam,
                          const std::vector<VALUETYPE>& param) const {
    if (param.size() == dparam) {
      out_param.resize(static_cast<size_t>(nframes) * dparam);
      for (int ii = 0; ii < nframes; ++ii) {
        std::copy(param.begin(), param.end(),
                  out_param.begin() + static_cast<std::ptrdiff_t>(ii) * dparam);
      }
    } else if (param.size() == static_cast<size_t>(nframes) * dparam) {
      out_param = param;
    }
  }
};

/**
 * @brief Deep Potential model deviation for a single frame.
 **/
class DeepPotModelDevi : public DeepBaseModelDevi {
 public:
  /**
   * @brief DP model deviation constructor without initialization.
   **/
  DeepPotModelDevi() : dp(nullptr), dchgspin(0) {};
  ~DeepPotModelDevi() { DP_DeleteDeepPotModelDevi(dp); };
  /**
   * @brief DP model deviation constructor with initialization.
   * @param[in] models The names of the frozen model file.
   **/
  DeepPotModelDevi(const std::vector<std::string>& models)
      : dp(nullptr), dchgspin(0) {
    try {
      init(models);
    } catch (...) {
      // Clean up and rethrow, as the destructor will not be called
      if (dp) {
        DP_DeleteDeepPotModelDevi(dp);
      }
      throw;
    }
  };
  /**
   * @brief Initialize the DP model deviation.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content The content of the frozen model file.
   **/
  void init(const std::vector<std::string>& models,
            const int& gpu_rank = 0,
            const std::vector<std::string>& file_content =
                std::vector<std::string>()) {
    if (dp) {
      std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                   "nothing at the second call of initializer"
                << std::endl;
      return;
    }
    std::vector<const char*> cstrings;
    cstrings.reserve(models.size());
    for (std::string const& str : models) {
      cstrings.push_back(str.data());
    }

    std::vector<const char*> c_file_contents;
    std::vector<int> size_file_contents;
    c_file_contents.reserve(file_content.size());
    size_file_contents.reserve(file_content.size());
    for (std::string const& str : file_content) {
      c_file_contents.push_back(str.data());
      size_file_contents.push_back(str.size());
    }

    dp = DP_NewDeepPotModelDeviWithParam(
        cstrings.data(), cstrings.size(), gpu_rank, c_file_contents.data(),
        c_file_contents.size(), size_file_contents.data());
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);
    numb_models = models.size();
    dfparam = DP_DeepPotModelDeviGetDimFParam(dp);
    daparam = DP_DeepPotModelDeviGetDimAParam(dp);
    dchgspin = DP_DeepPotModelDeviGetDimChgSpin(dp);
    aparam_nall = DP_DeepPotModelDeviIsAParamNAll(dp);
    has_default_fparam_ = DP_DeepPotModelDeviHasDefaultFParam(dp);
    dpbase = (DP_DeepBaseModelDevi*)dp;
  };

  /**
   * @brief Get the dimension of the charge/spin input.
   * @return The dimension of the charge/spin input (0 if the models have no
   *charge/spin embedding).
   **/
  int dim_chg_spin() const {
    assert(dp);
    return dchgspin;
  }

  /**
   * @brief Query whether any of the models carries a long-range module; see
   * DP_DeepPotModelDeviHasLongRange.
   **/
  bool has_long_range() const {
    assert(dp);
    const bool result = DP_DeepPotModelDeviHasLongRange(dp);
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);
    return result;
  }

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * Applied to every model, so that the deviation is taken between models
   * under the same condition.
   * @param[in] charge_spin The condition, of length dim_chg_spin().
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) {
    assert(dp);
    DP_DeepPotModelDeviSetChargeSpin(dp, charge_spin.data(),
                                     static_cast<int>(charge_spin.size()));
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);
  }

  /**
   * @brief Evaluate the energy, force and virial by using this DP model
   *deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    // memory will be continuous for std::vector but not
    // std::vector<std::vector>
    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotModelDeviCompute<VALUETYPE>(
        dp, natoms, coord_, atype_, box_, fparam__, aparam__, charge_spin__,
        ener_, force_, virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);

    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      virial[i].resize(9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
    }
  };
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP model deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& virial,
      std::vector<std::vector<VALUETYPE>>& atom_energy,
      std::vector<std::vector<VALUETYPE>>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    std::vector<VALUETYPE> atom_energy_flat(static_cast<size_t>(numb_models) *
                                            natoms);
    std::vector<VALUETYPE> atom_virial_flat(static_cast<size_t>(numb_models) *
                                            natoms * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    VALUETYPE* atomic_ener_ = atom_energy_flat.data();
    VALUETYPE* atomic_virial_ = atom_virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotModelDeviCompute<VALUETYPE>(
        dp, natoms, coord_, atype_, box_, fparam__, aparam__, charge_spin__,
        ener_, force_, virial_, atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);

    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    virial.resize(numb_models);
    atom_energy.resize(numb_models);
    atom_virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      virial[i].resize(9);
      atom_energy[i].resize(natoms);
      atom_virial[i].resize(natoms * 9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
      for (size_t j = 0; j < natoms; j++) {
        atom_energy[i][j] = atom_energy_flat[i * natoms + j];
      }
      for (size_t j = 0; j < natoms * 9; j++) {
        atom_virial[i][j] = atom_virial_flat[i * natoms * 9 + j];
      }
    }
  };

  /**
   * @brief Evaluate the energy, force and virial by using this DP model
   *deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    // memory will be continuous for std::vector but not
    // std::vector<std::vector>
    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotModelDeviComputeNList<VALUETYPE>(
        dp, natoms, coord_, atype_, box_, nghost, lmp_list.nl, ago, fparam__,
        aparam__, charge_spin__, ener_, force_, virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);

    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      virial[i].resize(9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
    }
  };
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP model deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& virial,
      std::vector<std::vector<VALUETYPE>>& atom_energy,
      std::vector<std::vector<VALUETYPE>>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    std::vector<VALUETYPE> atom_energy_flat(static_cast<size_t>(numb_models) *
                                            natoms);
    std::vector<VALUETYPE> atom_virial_flat(static_cast<size_t>(numb_models) *
                                            natoms * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    VALUETYPE* atomic_ener_ = atom_energy_flat.data();
    VALUETYPE* atomic_virial_ = atom_virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);

    _DP_DeepPotModelDeviComputeNList<VALUETYPE>(
        dp, natoms, coord_, atype_, box_, nghost, lmp_list.nl, ago, fparam__,
        aparam__, charge_spin__, ener_, force_, virial_, atomic_ener_,
        atomic_virial_);
    DP_CHECK_OK(DP_DeepPotModelDeviCheckOK, dp);

    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    virial.resize(numb_models);
    atom_energy.resize(numb_models);
    atom_virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      virial[i].resize(9);
      atom_energy[i].resize(natoms);
      atom_virial[i].resize(natoms * 9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
      for (size_t j = 0; j < natoms; j++) {
        atom_energy[i][j] = atom_energy_flat[i * natoms + j];
      }
      for (size_t j = 0; j < natoms * 9; j++) {
        atom_virial[i][j] = atom_virial_flat[i * natoms * 9 + j];
      }
    }
  };

 private:
  DP_DeepPotModelDevi* dp;
  int dchgspin;
};

/**
 * @brief Deep Spin model deviation for a single frame.
 **/
class DeepSpinModelDevi : public DeepBaseModelDevi {
 public:
  /**
   * @brief DP model deviation constructor without initialization.
   **/
  DeepSpinModelDevi() : dp(nullptr), dchgspin(0) {};
  ~DeepSpinModelDevi() { DP_DeleteDeepSpinModelDevi(dp); };
  /**
   * @brief DP model deviation constructor with initialization.
   * @param[in] models The names of the frozen model file.
   **/
  DeepSpinModelDevi(const std::vector<std::string>& models)
      : dp(nullptr), dchgspin(0) {
    try {
      init(models);
    } catch (...) {
      // Clean up and rethrow, as the destructor will not be called
      if (dp) {
        DP_DeleteDeepSpinModelDevi(dp);
      }
      throw;
    }
  };
  /**
   * @brief Initialize the DP model deviation.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content The content of the frozen model file.
   **/
  void init(const std::vector<std::string>& models,
            const int& gpu_rank = 0,
            const std::vector<std::string>& file_content =
                std::vector<std::string>()) {
    if (dp) {
      std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                   "nothing at the second call of initializer"
                << std::endl;
      return;
    }
    std::vector<const char*> cstrings;
    cstrings.reserve(models.size());
    for (std::string const& str : models) {
      cstrings.push_back(str.data());
    }

    std::vector<const char*> c_file_contents;
    std::vector<int> size_file_contents;
    c_file_contents.reserve(file_content.size());
    size_file_contents.reserve(file_content.size());
    for (std::string const& str : file_content) {
      c_file_contents.push_back(str.data());
      size_file_contents.push_back(str.size());
    }

    dp = DP_NewDeepSpinModelDeviWithParam(
        cstrings.data(), cstrings.size(), gpu_rank, c_file_contents.data(),
        c_file_contents.size(), size_file_contents.data());
    DP_CHECK_OK(DP_DeepSpinModelDeviCheckOK, dp);
    numb_models = models.size();
    dfparam = DP_DeepSpinModelDeviGetDimFParam(dp);
    daparam = DP_DeepSpinModelDeviGetDimAParam(dp);
    dchgspin = DP_DeepSpinModelDeviGetDimChgSpin(dp);
    aparam_nall = DP_DeepSpinModelDeviIsAParamNAll(dp);
    has_default_fparam_ = DP_DeepSpinModelDeviHasDefaultFParam(dp);
    dpbase = (DP_DeepBaseModelDevi*)dp;
  };

  /**
   * @brief Get the dimension of the charge/spin input.
   * @return The dimension of the charge/spin input (0 if the models have no
   *charge/spin embedding).
   **/
  int dim_chg_spin() const {
    assert(dp);
    return dchgspin;
  }

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * Applied to every model, so that the deviation is taken between models
   * under the same condition.
   * @param[in] charge_spin The condition, of length dim_chg_spin().
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) {
    assert(dp);
    DP_DeepSpinModelDeviSetChargeSpin(dp, charge_spin.data(),
                                      static_cast<int>(charge_spin.size()));
    DP_CHECK_OK(DP_DeepSpinModelDeviCheckOK, dp);
  }

  /**
   * @brief Evaluate the energy, force, magnetic force and virial by using this
   *DP spin model deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& force_mag,
      std::vector<std::vector<VALUETYPE>>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    // memory will be continuous for std::vector but not
    // std::vector<std::vector>
    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> force_mag_flat(static_cast<size_t>(numb_models) *
                                          natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* force_mag_ = force_mag_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();

    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);
    _DP_DeepSpinModelDeviCompute<VALUETYPE>(
        dp, natoms, coord_, spin_, atype_, box_, fparam__, aparam__,
        charge_spin__, ener_, force_, force_mag_, virial_, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepSpinModelDeviCheckOK, dp);

    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    force_mag.resize(numb_models);
    virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      force_mag[i].resize(natoms * 3);
      virial[i].resize(9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (size_t j = 0; j < natoms * 3; j++) {
        force_mag[i][j] = force_mag_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
    }
  };
  /**
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   * and atomic virial by using this DP spin model deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& force_mag,
      std::vector<std::vector<VALUETYPE>>& virial,
      std::vector<std::vector<VALUETYPE>>& atom_energy,
      std::vector<std::vector<VALUETYPE>>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> force_mag_flat(static_cast<size_t>(numb_models) *
                                          natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    std::vector<VALUETYPE> atom_energy_flat(static_cast<size_t>(numb_models) *
                                            natoms);
    std::vector<VALUETYPE> atom_virial_flat(static_cast<size_t>(numb_models) *
                                            natoms * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* force_mag_ = force_mag_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    VALUETYPE* atomic_ener_ = atom_energy_flat.data();
    VALUETYPE* atomic_virial_ = atom_virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, natoms, fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes, natoms * daparam, aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();

    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);
    _DP_DeepSpinModelDeviCompute<VALUETYPE>(
        dp, natoms, coord_, spin_, atype_, box_, fparam__, aparam__,
        charge_spin__, ener_, force_, force_mag_, virial_, atomic_ener_,
        atomic_virial_);
    DP_CHECK_OK(DP_DeepSpinModelDeviCheckOK, dp);

    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    force_mag.resize(numb_models);
    virial.resize(numb_models);
    atom_energy.resize(numb_models);
    atom_virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      force_mag[i].resize(natoms * 3);
      virial[i].resize(9);
      atom_energy[i].resize(natoms);
      atom_virial[i].resize(natoms * 9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (size_t j = 0; j < natoms * 3; j++) {
        force_mag[i][j] = force_mag_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
      for (size_t j = 0; j < natoms; j++) {
        atom_energy[i][j] = atom_energy_flat[i * natoms + j];
      }
      for (size_t j = 0; j < natoms * 9; j++) {
        atom_virial[i][j] = atom_virial_flat[i * natoms * 9 + j];
      }
    }
  };

  /**
   * @brief Evaluate the energy, force, magnetic force and virial by using this
   * DP spin model deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& force_mag,
      std::vector<std::vector<VALUETYPE>>& virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    // memory will be continous for std::vector but not std::vector<std::vector>
    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> force_mag_flat(static_cast<size_t>(numb_models) *
                                          natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* force_mag_ = force_mag_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);
    _DP_DeepSpinModelDeviComputeNList<VALUETYPE>(
        dp, natoms, coord_, spin_, atype_, box_, nghost, lmp_list.nl, ago,
        fparam__, aparam__, charge_spin__, ener_, force_, force_mag_, virial_,
        nullptr, nullptr);
    DP_CHECK_OK(DP_DeepSpinModelDeviCheckOK, dp);
    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    force_mag.resize(numb_models);
    virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      force_mag[i].resize(natoms * 3);
      virial[i].resize(9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (size_t j = 0; j < natoms * 3; j++) {
        force_mag[i][j] = force_mag_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
    }
  };

  /**
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   * and atomic virial by using this DP spin model deviation.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin input. The array can be of size:
   * nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored
   *default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(
      std::vector<double>& ener,
      std::vector<std::vector<VALUETYPE>>& force,
      std::vector<std::vector<VALUETYPE>>& force_mag,
      std::vector<std::vector<VALUETYPE>>& virial,
      std::vector<std::vector<VALUETYPE>>& atom_energy,
      std::vector<std::vector<VALUETYPE>>& atom_virial,
      const std::vector<VALUETYPE>& coord,
      const std::vector<VALUETYPE>& spin,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const int nghost,
      const InputNlist& lmp_list,
      const int& ago,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& charge_spin = std::vector<VALUETYPE>()) {
    constexpr int nframes = 1;
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* spin_ = detail::checked_spin(spin, coord.size());
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    std::vector<double> energy_flat(numb_models);
    std::vector<VALUETYPE> force_flat(static_cast<size_t>(numb_models) *
                                      natoms * 3);
    std::vector<VALUETYPE> force_mag_flat(static_cast<size_t>(numb_models) *
                                          natoms * 3);
    std::vector<VALUETYPE> virial_flat(static_cast<size_t>(numb_models) * 9);
    std::vector<VALUETYPE> atom_energy_flat(static_cast<size_t>(numb_models) *
                                            natoms);
    std::vector<VALUETYPE> atom_virial_flat(static_cast<size_t>(numb_models) *
                                            natoms * 9);
    double* ener_ = energy_flat.data();
    VALUETYPE* force_ = force_flat.data();
    VALUETYPE* force_mag_ = force_mag_flat.data();
    VALUETYPE* virial_ = virial_flat.data();
    VALUETYPE* atomic_ener_ = atom_energy_flat.data();
    VALUETYPE* atomic_virial_ = atom_virial_flat.data();
    std::vector<VALUETYPE> fparam_, aparam_;
    validate_fparam_aparam(nframes, (aparam_nall ? natoms : (natoms - nghost)),
                           fparam, aparam);
    tile_fparam_aparam(fparam_, nframes, dfparam, fparam);
    tile_fparam_aparam(aparam_, nframes,
                       (aparam_nall ? natoms : (natoms - nghost)) * daparam,
                       aparam);
    const VALUETYPE* fparam__ = fparam_.empty() ? nullptr : fparam_.data();
    const VALUETYPE* aparam__ = aparam_.empty() ? nullptr : aparam_.data();
    // charge_spin routes to the version-3 C API; nullptr keeps version-2 so
    // non-charge_spin models still work against an older libdeepmd_c.
    std::vector<VALUETYPE> charge_spin_tiled_;
    const VALUETYPE* charge_spin__ = validate_charge_spin(
        charge_spin, dchgspin, nframes, charge_spin_tiled_);
    _DP_DeepSpinModelDeviComputeNList<VALUETYPE>(
        dp, natoms, coord_, spin_, atype_, box_, nghost, lmp_list.nl, ago,
        fparam__, aparam__, charge_spin__, ener_, force_, force_mag_, virial_,
        atomic_ener_, atomic_virial_);
    DP_CHECK_OK(DP_DeepSpinModelDeviCheckOK, dp);
    // reshape
    ener.resize(numb_models);
    force.resize(numb_models);
    force_mag.resize(numb_models);
    virial.resize(numb_models);
    atom_energy.resize(numb_models);
    atom_virial.resize(numb_models);
    for (int i = 0; i < numb_models; i++) {
      ener[i] = energy_flat[i];
      force[i].resize(natoms * 3);
      force_mag[i].resize(natoms * 3);
      virial[i].resize(9);
      atom_energy[i].resize(natoms);
      atom_virial[i].resize(natoms * 9);
      for (size_t j = 0; j < natoms * 3; j++) {
        force[i][j] = force_flat[i * natoms * 3 + j];
      }
      for (size_t j = 0; j < natoms * 3; j++) {
        force_mag[i][j] = force_mag_flat[i * natoms * 3 + j];
      }
      for (int j = 0; j < 9; j++) {
        virial[i][j] = virial_flat[static_cast<size_t>(i) * 9 + j];
      }
      for (size_t j = 0; j < natoms; j++) {
        atom_energy[i][j] = atom_energy_flat[i * natoms + j];
      }
      for (size_t j = 0; j < natoms * 9; j++) {
        atom_virial[i][j] = atom_virial_flat[i * natoms * 9 + j];
      }
    }
  };

 private:
  DP_DeepSpinModelDevi* dp;
  int dchgspin;
};

/**
 * @brief Deep Tensor for a single frame.
 **/
class DeepTensor {
 public:
  /**
   * @brief Deep Tensor constructor without initialization.
   **/
  DeepTensor() : dt(nullptr) {};
  ~DeepTensor() { DP_DeleteDeepTensor(dt); };
  /**
   * @brief DeepTensor constructor with initialization.
   * @param[in] model The name of the frozen model file.
   **/
  DeepTensor(const std::string& model,
             const int& gpu_rank = 0,
             const std::string& name_scope = "")
      : dt(nullptr) {
    try {
      init(model, gpu_rank, name_scope);
    } catch (...) {
      // Clean up and rethrow, as the destructor will not be called
      if (dt) {
        DP_DeleteDeepTensor(dt);
      }
      throw;
    }
  };
  /**
   * @brief Initialize the DeepTensor.
   * @param[in] model The name of the frozen model file.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& name_scope = "") {
    if (dt) {
      std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                   "nothing at the second call of initializer"
                << std::endl;
      return;
    }
    dt = DP_NewDeepTensorWithParam(model.c_str(), gpu_rank, name_scope.c_str());
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);
    odim = output_dim();
    nsel_types = DP_DeepTensorGetNumbSelTypes(dt);
  };

  /**
   * @brief Evaluate the tensor, force and virial by using this Deep Tensor.
   * @param[out] tensor The atomic tensor.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& tensor,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box) {
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    VALUETYPE* tensor_;
    VALUETYPE** p_tensor = &tensor_;
    int size;
    int* p_size = &size;

    _DP_DeepTensorComputeTensor<VALUETYPE>(dt, natoms, coord_, atype_, box_,
                                           p_tensor, p_size);
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);

    tensor.resize(size);
    std::copy(tensor_, tensor_ + size, tensor.begin());
    delete[] tensor_;
  };

  /**
   * @brief Evaluate the tensor, force and virial by using this Deep Tensor with
   *the neighbor list.
   * @param[out] tensor The tensor.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& tensor,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list) {
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    VALUETYPE* tensor_;
    VALUETYPE** p_tensor = &tensor_;
    int size;
    int* p_size = &size;

    _DP_DeepTensorComputeTensorNList<VALUETYPE>(dt, natoms, coord_, atype_,
                                                box_, nghost, lmp_list.nl,
                                                p_tensor, p_size);
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);

    tensor.resize(size);
    std::copy(tensor_, tensor_ + size, tensor.begin());
    delete[] tensor_;
  };

  /**
   * @brief Evaluate the global tensor, force and virial by using this Deep
   *Tensor.
   * @param[out] global_tensor The global tensor.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& global_tensor,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box) {
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    global_tensor.resize(odim);
    force.resize(static_cast<size_t>(odim) * natoms * 3);
    virial.resize(static_cast<size_t>(odim) * 9);
    VALUETYPE* global_tensor_ = global_tensor.data();
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();

    _DP_DeepTensorCompute<VALUETYPE>(dt, natoms, coord_, atype_, box_,
                                     global_tensor_, force_, virial_, nullptr,
                                     nullptr, nullptr);
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);
  };
  /**
   * @brief Evaluate the global tensor, force, virial, atomic tensor, and atomic
   *virial by using this Deep Tensor.
   * @param[out] global_tensor The global tensor.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_tensor The atomic tensor.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& global_tensor,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_tensor,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box) {
    const size_t natoms =
        detail::single_frame_atoms(coord.size(), atype.size(), box.size());
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    global_tensor.resize(odim);
    force.resize(static_cast<size_t>(odim) * natoms * 3);
    virial.resize(static_cast<size_t>(odim) * 9);
    atom_virial.resize(static_cast<size_t>(odim) * natoms * 9);
    VALUETYPE* global_tensor_ = global_tensor.data();
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();

    VALUETYPE* atomic_tensor_;
    VALUETYPE** p_atomic_tensor = &atomic_tensor_;
    int size_at;
    int* p_size_at = &size_at;

    _DP_DeepTensorCompute<VALUETYPE>(
        dt, natoms, coord_, atype_, box_, global_tensor_, force_, virial_,
        p_atomic_tensor, atomic_virial_, p_size_at);
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);

    atom_tensor.resize(size_at);
    std::copy(atomic_tensor_, atomic_tensor_ + size_at, atom_tensor.begin());
    delete[] atomic_tensor_;
  };

  /**
   * @brief Evaluate the global tensor, force and virial by using this Deep
   *Tensor with the neighbor list.
   * @param[out] global_tensor The global tensor.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& global_tensor,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list) {
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();
    global_tensor.resize(odim);
    force.resize(static_cast<size_t>(odim) * natoms * 3);
    virial.resize(static_cast<size_t>(odim) * 9);
    VALUETYPE* global_tensor_ = global_tensor.data();
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();

    _DP_DeepTensorComputeNList<VALUETYPE>(
        dt, natoms, coord_, atype_, box_, nghost, lmp_list.nl, global_tensor_,
        force_, virial_, nullptr, nullptr, nullptr);
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);
  };
  /**
   * @brief Evaluate the global tensor, force, virial, atomic tensor, and atomic
   *virial by using this Deep Tensor with the neighbor list.
   * @param[out] global_tensor The global tensor.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_tensor The atomic tensor.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9 (PBC) or empty (no PBC).
   * @param[in] nghost The number of ghost atoms.
   * @param[in] nlist The neighbor list.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& global_tensor,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_tensor,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list) {
    const size_t natoms = detail::single_frame_atoms(coord.size(), atype.size(),
                                                     box.size(), nghost);
    const VALUETYPE* coord_ = coord.data();
    const VALUETYPE* box_ = box.empty() ? nullptr : box.data();
    const int* atype_ = atype.data();

    global_tensor.resize(odim);
    force.resize(static_cast<size_t>(odim) * natoms * 3);
    virial.resize(static_cast<size_t>(odim) * 9);
    atom_virial.resize(static_cast<size_t>(odim) * natoms * 9);
    VALUETYPE* global_tensor_ = global_tensor.data();
    VALUETYPE* force_ = force.data();
    VALUETYPE* virial_ = virial.data();
    VALUETYPE* atomic_virial_ = atom_virial.data();

    VALUETYPE* atomic_tensor_;
    VALUETYPE** p_atomic_tensor = &atomic_tensor_;
    int size_at;
    int* p_size_at = &size_at;

    _DP_DeepTensorComputeNList<VALUETYPE>(
        dt, natoms, coord_, atype_, box_, nghost, lmp_list.nl, global_tensor_,
        force_, virial_, p_atomic_tensor, atomic_virial_, p_size_at);
    DP_CHECK_OK(DP_DeepTensorCheckOK, dt);

    atom_tensor.resize(size_at);
    std::copy(atomic_tensor_, atomic_tensor_ + size_at, atom_tensor.begin());
    delete[] atomic_tensor_;
  };
  /**
   * @brief Get the cutoff radius.
   * @return The cutoff radius.
   **/
  double cutoff() const {
    assert(dt);
    return DP_DeepTensorGetCutoff(dt);
  };
  /**
   * @brief Get the number of types.
   * @return The number of types.
   **/
  int numb_types() const {
    assert(dt);
    return DP_DeepTensorGetNumbTypes(dt);
  };
  /**
   * @brief Get the output dimension.
   * @return The output dimension.
   **/
  int output_dim() const {
    assert(dt);
    return DP_DeepTensorGetOutputDim(dt);
  }

  std::vector<int> sel_types() const {
    int* sel_types_arr = DP_DeepTensorGetSelTypes(dt);
    std::vector<int> sel_types_vec =
        std::vector<int>(sel_types_arr, sel_types_arr + nsel_types);
    return sel_types_vec;
  }
  /**
   * @brief Print the summary of DeePMD-kit, including the version and the build
   * information.
   * @param[in] pre The prefix to each line.
   */
  void print_summary(const std::string& pre) const {
    DP_PrintSummary(pre.c_str());
  }
  /**
   * @brief Get the type map (element name of the atom types) of this model.
   * @param[out] type_map The type map of this model.
   **/
  void get_type_map(std::string& type_map) {
    const char* type_map_c = DP_DeepTensorGetTypeMap(dt);
    type_map.assign(type_map_c);
    DP_DeleteChar(type_map_c);
  };

 private:
  DP_DeepTensor* dt;
  int odim;
  int nsel_types;
};

class DipoleChargeModifier {
 public:
  /**
   * @brief DipoleChargeModifier constructor without initialization.
   **/
  DipoleChargeModifier() : dcm(nullptr) {};
  ~DipoleChargeModifier() { DP_DeleteDipoleChargeModifier(dcm); };
  /**
   * @brief DipoleChargeModifier constructor with initialization.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The rank of the GPU to be used.
   * @param[in] name_scope The name scope of the model.
   **/
  DipoleChargeModifier(const std::string& model,
                       const int& gpu_rank = 0,
                       const std::string& name_scope = "")
      : dcm(nullptr) {
    try {
      init(model, gpu_rank, name_scope);
    } catch (...) {
      // Clean up and rethrow, as the destructor will not be called
      if (dcm) {
        DP_DeleteDipoleChargeModifier(dcm);
      }
      throw;
    }
  };
  /**
   * @brief Initialize the DipoleChargeModifier.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The rank of the GPU to be used.
   * @param[in] name_scope The name scope of the model.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& name_scope = "") {
    if (dcm) {
      std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                   "nothing at the second call of initializer"
                << std::endl;
      return;
    }
    dcm = DP_NewDipoleChargeModifierWithParam(model.c_str(), gpu_rank,
                                              name_scope.c_str());
    DP_CHECK_OK(DP_DipoleChargeModifierCheckOK, dcm);
    nsel_types = DP_DipoleChargeModifierGetNumbSelTypes(dcm);
  };
  /**
   * @brief Evaluate the force and virial correction by using this dipole charge
   *modifier.
   * @param[out] dfcorr_ The force correction on each atom.
   * @param[out] dvcorr_ The virial correction.
   * @param[in] dcoord_ The coordinates of atoms. The array should be of size
   *nall x 3.
   * @param[in] datype_ The atom types. The list should contain nall ints.
   * @param[in] dbox The cell of the region. The array should be of size 9.
   * @param[in] pairs The pairs of atoms. The list should contain npairs pairs
   *of ints.
   * @param[in] delef_ The electric field on each local atom, with size
   * (nall - nghost) x 3.
   * @param[in] nghost The number of ghost atoms.
   * @param[in] lmp_list The neighbor list.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<VALUETYPE>& dfcorr_,
               std::vector<VALUETYPE>& dvcorr_,
               const std::vector<VALUETYPE>& dcoord_,
               const std::vector<int>& datype_,
               const std::vector<VALUETYPE>& dbox,
               const std::vector<std::pair<int, int>>& pairs,
               const std::vector<VALUETYPE>& delef_,
               const int nghost,
               const InputNlist& lmp_list) {
    const size_t natoms = detail::single_frame_atoms(
        dcoord_.size(), datype_.size(), dbox.size(), nghost);
    if (delef_.size() != (natoms - nghost) * 3) {
      throw deepmd_exception(
          "The electric field must contain three values per local atom.");
    }
    const VALUETYPE* dcoord = dcoord_.data();
    const VALUETYPE* dbox_ = dbox.empty() ? nullptr : dbox.data();
    const int* datype = datype_.data();
    const int npairs = detail::checked_count(pairs.size(), "Pair count");
    const int* dpairs = reinterpret_cast<const int*>(pairs.data());
    const VALUETYPE* delef = delef_.data();

    dfcorr_.resize(natoms * 3);
    dvcorr_.resize(9);
    VALUETYPE* dfcorr = dfcorr_.data();
    VALUETYPE* dvcorr = dvcorr_.data();

    _DP_DipoleChargeModifierComputeNList<VALUETYPE>(
        dcm, natoms, dcoord, datype, dbox_, dpairs, npairs, delef, nghost,
        lmp_list.nl, dfcorr, dvcorr);
    DP_CHECK_OK(DP_DipoleChargeModifierCheckOK, dcm);
  };
  /**
   * @brief Get the cutoff radius.
   * @return The cutoff radius.
   **/
  double cutoff() const {
    assert(dcm);
    return DP_DipoleChargeModifierGetCutoff(dcm);
  };
  /**
   * @brief Get the number of types.
   * @return The number of types.
   **/
  int numb_types() const {
    assert(dcm);
    return DP_DipoleChargeModifierGetNumbTypes(dcm);
  };

  std::vector<int> sel_types() const {
    int* sel_types_arr = DP_DipoleChargeModifierGetSelTypes(dcm);
    std::vector<int> sel_types_vec =
        std::vector<int>(sel_types_arr, sel_types_arr + nsel_types);
    return sel_types_vec;
  }

  /**
   * @brief Print the summary of DeePMD-kit, including the version and the build
   * information.
   * @param[in] pre The prefix to each line.
   */
  void print_summary(const std::string& pre) const {
    DP_PrintSummary(pre.c_str());
  }

 private:
  DP_DipoleChargeModifier* dcm;
  int nsel_types;
};

/**
 * @brief Read model file to a string.
 * @param[in] model Path to the model.
 * @param[out] file_content Content of the model file.
 **/
void inline read_file_to_string(std::string model, std::string& file_content) {
  int size;
  const char* c_file_content = DP_ReadFileToChar2(model.c_str(), &size);
  if (size < 0) {
    // negative size indicates error
    std::string error_message = std::string(c_file_content, -size);
    DP_DeleteChar(c_file_content);
    throw deepmd::hpp::deepmd_exception(error_message);
  }
  file_content = std::string(c_file_content, size);
  DP_DeleteChar(c_file_content);
};

/**
 * @brief Get forward and backward map of selected atoms by
 * atom types.
 * @param[out] fwd_map The forward map with size natoms.
 * @param[out] bkw_map The backward map with size nreal.
 * @param[out] nghost_real The number of selected ghost atoms.
 * @param[in] dcoord_ The coordinates of all atoms. Reserved for compatibility.
 * @param[in] datype_ The atom types of all atoms.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] sel_type_ The selected atom types.
 */
template <typename VALUETYPE>
void select_by_type(std::vector<int>& fwd_map,
                    std::vector<int>& bkw_map,
                    int& nghost_real,
                    const std::vector<VALUETYPE>& dcoord_,
                    const std::vector<int>& datype_,
                    const int& nghost,
                    const std::vector<int>& sel_type_) {
  const int natoms = detail::checked_count(datype_.size(), "Atom count");
  const int nsel_type = detail::checked_count(sel_type_.size(), "Type count");
  fwd_map.resize(natoms);
  // do not know nghost_real at this time
  bkw_map.resize(natoms);
  int nreal;
  DP_SelectByType(natoms, datype_.data(), nghost, nsel_type, sel_type_.data(),
                  fwd_map.data(), &nreal, bkw_map.data(), &nghost_real);
  bkw_map.resize(nreal);
};

/**
 * @brief Apply the given map to a vector. Assume nframes is 1.
 * @tparam VT The value type of the vector. Only support int.
 * @param[out] out The output vector.
 * @param[in] in The input vector.
 * @param[in] fwd_map The map.
 * @param[in] stride The stride of the input vector.
 */
template <typename VT>
void select_map(std::vector<VT>& out,
                const std::vector<VT>& in,
                const std::vector<int>& fwd_map,
                const int& stride) {
  static_assert(std::is_same<int, VT>(), "only support int");
  if (stride <= 0 || in.size() % stride != 0) {
    throw deepmd_exception(
        "Input size must be a multiple of a positive stride.");
  }
  const int nall1 = detail::checked_count(in.size(), "Input size") / stride;
  if (fwd_map.size() < static_cast<size_t>(nall1)) {
    throw deepmd_exception("Forward map is shorter than the atom count.");
  }
  // A local input can use the prefix of a map that also includes ghost atoms.
  int nall2 = 0;
  int max_index = -1;
  for (int ii = 0; ii < nall1; ++ii) {
    if (fwd_map[ii] >= 0) {
      ++nall2;
      max_index = std::max(max_index, fwd_map[ii]);
    }
  }
  if (max_index >= nall2) {
    throw deepmd_exception("Forward map index is outside the selected atoms.");
  }
  out.resize(static_cast<size_t>(nall2) * stride);
  DP_SelectMapInt(in.data(), fwd_map.data(), stride, nall1, nall2, out.data());
};

}  // namespace hpp
}  // namespace deepmd
