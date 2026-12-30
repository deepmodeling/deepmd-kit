// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

#include "region.h"

namespace deepmd_test {

inline std::vector<double> box_data(const deepmd::Region<double>& region) {
  std::vector<double> values(region.boxt, region.boxt + 9);
  values.insert(values.end(), region.rec_boxt, region.rec_boxt + 9);
  return values;
}

}  // namespace deepmd_test
