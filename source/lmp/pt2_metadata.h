// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LMP_DEEPMD_PT2_METADATA_H
#define LMP_DEEPMD_PT2_METADATA_H

#include <cfloat>
#include <cstdint>
#include <string>
#include <vector>

namespace LAMMPS_NS {

inline bool is_pt2_path(const std::string& path) {
  return path.size() >= 4 && path.compare(path.size() - 4, 4, ".pt2") == 0;
}

std::vector<double> pt2_virtual_scale(const std::string& path);

struct PrecisionProbe {
  double eps = DBL_EPSILON;
  bool resolved = false;
};

PrecisionProbe detect_pt2_field_eps(const std::string& path);

struct SlabProfile {
  int hops = 0;
  std::int64_t node_bytes = 0, fixed_bytes = 0;
};

// A missing, invalid or ambiguous profile disables spatial subdivision.
SlabProfile detect_canonical_slab(const std::string& path);

}  // namespace LAMMPS_NS
#endif
