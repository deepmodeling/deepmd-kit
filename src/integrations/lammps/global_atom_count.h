// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <mpi.h>

#include <algorithm>
#include <vector>

#include "lmptype.h"

namespace LAMMPS_NS {

// The condition describes a whole frame. Count mapped owners exactly once
// per partition, independently of ghost images and per-rank energy slices.
class GlobalAtomCount {
 public:
  template <class Model, class Ensemble>
  void setup(const std::vector<int>& mapping,
             const Model& first,
             const Ensemble& others,
             bool report) {
    report_ = report;
    active_ = first.requires_global_natoms() ||
              (report_ &&
               std::any_of(others.begin(), others.end(), [](const auto& model) {
                 return model.requires_global_natoms();
               }));
    filtered_ = std::find(mapping.begin(), mapping.end(), -1) != mapping.end();
    total_ = -1;
    global_ = -1;
  }

  // A replica domain reads the full-frame size even when the current
  // condition alone would permit normalization by the local rows.
  void require() { active_ = true; }

  bool needs_membership() const { return active_ && filtered_; }

  template <class Model, class Ensemble>
  void update(Model& first,
              Ensemble& others,
              bigint total,
              bigint owned,
              MPI_Comm world,
              bool distributed,
              bool membership_changed) {
    if (!active_ || (total == total_ && !(filtered_ && membership_changed))) {
      return;
    }
    bigint global = total;
    if (filtered_) {
      if (distributed) {
        MPI_Allreduce(&owned, &global, 1, MPI_LMP_BIGINT, MPI_SUM, world);
      } else {
        global = owned;
      }
    }
    total_ = total;
    if (global == global_) {
      return;
    }
    first.set_global_natoms(global);
    if (report_) {
      for (auto& model : others) {
        model.set_global_natoms(global);
      }
    }
    global_ = global;
  }

 private:
  bigint total_ = -1;
  bigint global_ = -1;
  bool report_ = false;
  bool active_ = false;
  bool filtered_ = false;
};
}  // namespace LAMMPS_NS
