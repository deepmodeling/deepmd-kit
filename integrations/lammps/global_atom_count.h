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
             const Ensemble& others) {
    active_ = first.requires_global_natoms();
    for (const auto& model : others) {
      active_ = active_ || model.requires_global_natoms();
    }
    filtered_ = std::find(mapping.begin(), mapping.end(), -1) != mapping.end();
    total_ = -1;
    nlocal_ = -1;
    nall_ = 0;
    membership_.clear();
    mapping_.clear();
  }

  // A replica domain reads the full-frame size even when the current
  // condition alone would permit normalization by the local rows.
  void require() { active_ = true; }

  bool needs_membership() const { return active_ && filtered_; }

  std::size_t memory_usage() const {
    return membership_.capacity() + sizeof(int) * mapping_.capacity();
  }

  // The owner boundary, retained atoms and single-rank ghost mapping define
  // the compact topology even when no model uses a global denominator.
  template <class Model, class Ensemble>
  int update_host(Model& first,
                  Ensemble& others,
                  bigint total,
                  const std::vector<int>& types,
                  int nlocal,
                  int ago,
                  MPI_Comm world,
                  bool distributed,
                  const std::vector<int>& mapping) {
    int changed = nlocal_ != nlocal || nall_ != types.size();
    nlocal_ = nlocal;
    nall_ = types.size();
    if (!distributed && (ago == 0 || changed || mapping_ != mapping)) {
      mapping_ = mapping;
      changed = 1;
    }
    int owned = nlocal;
    if (filtered_) {
      membership_.resize(types.size());
      owned = 0;
      for (std::size_t i = 0; i < types.size(); ++i) {
        const bool member = types[i] >= 0;
        changed |= member != membership_[i];
        membership_[i] = member;
        if (active_) {
          owned += member && i < static_cast<std::size_t>(nlocal);
        }
      }
      // A graph rebuild can include collective preflight even when the
      // model has no global denominator. Empty ranks join the same vote.
      if (distributed && ago != 0) {
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, world);
      }
    }
    if (changed) {
      ago = 0;
    }
    update(first, others, total, owned, world, distributed, ago == 0);
    return ago;
  }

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
    first.set_global_natoms(global);
    for (auto& model : others) {
      model.set_global_natoms(global);
    }
    total_ = total;
  }

 private:
  bigint total_ = -1;
  int nlocal_ = -1;
  std::size_t nall_ = 0;
  std::vector<unsigned char> membership_;
  std::vector<int> mapping_;
  bool active_ = false;
  bool filtered_ = false;
};
}  // namespace LAMMPS_NS
