// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace LAMMPS_NS {

// The condition describes a whole frame. Count mapped owners exactly once
// per partition, independently of ghost images and per-rank energy slices.
class GlobalAtomCount {
 public:
  template <class Model, class Ensemble>
  void setup(const std::vector<int>& mapping,
             const Model& first,
             const Ensemble& others) {
    active_ = first.requires_global_natoms();
    for (const auto& model : others) {
      active_ = active_ || model.requires_global_natoms();
    }
    filtered_ = std::find(mapping.begin(), mapping.end(), -1) != mapping.end();
    total_ = -1;
  }

  bool needs_membership() const { return active_ && filtered_; }

  template <class Model, class Ensemble>
  void update(Model& first,
              Ensemble& others,
              std::int64_t total,
              std::int64_t owned,
              MPI_Comm world,
              bool distributed,
              bool membership_changed) {
    if (!active_ || (total == total_ && !(filtered_ && membership_changed))) {
      return;
    }
    std::int64_t global = total;
    if (filtered_) {
      if (distributed) {
        MPI_Allreduce(&owned, &global, 1, MPI_INT64_T, MPI_SUM, world);
      } else {
        global = owned;
      }
    }
    first.set_global_natoms(global);
    for (auto& model : others) {
      model.set_global_natoms(global);
    }
    total_ = total;
  }

 private:
  std::int64_t total_ = -1;
  bool active_ = false;
  bool filtered_ = false;
};
}  // namespace LAMMPS_NS
