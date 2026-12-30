// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "fix_ttm.h"

namespace LAMMPS_NS {

// LAMMPS owns the FixTTM instance. Member pointers formed in the derived
// class provide read access to its protected grid without a downcast.
struct FixTTMDP : FixTTM {
  struct Grid {
    int nx, ny, nz, groupbit;
    const double* const* const* temperature;

    double at(int ix, int iy, int iz) const {
#if LAMMPS_VERSION_NUMBER >= 20221222
      // LAMMPS Grid3d stores the x coordinate contiguously.
      return temperature[iz][iy][ix];
#else
      return temperature[ix][iy][iz];
#endif
    }
  };

  static Grid read(const FixTTM& fix) {
    return {fix.*&FixTTMDP::nxgrid, fix.*&FixTTMDP::nygrid,
            fix.*&FixTTMDP::nzgrid, fix.groupbit, fix.*&FixTTMDP::T_electron};
  }
};

}  // namespace LAMMPS_NS
