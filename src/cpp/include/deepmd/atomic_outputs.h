// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

namespace deepmd {

/// Optional per-atom results. Each non-null pointer requests one field.
/// A single model writes one energy and nine row-major virial components
/// per atom. An ensemble stores one such vector per model.
template <typename T>
struct AtomicOutputs {
  AtomicOutputs(std::vector<T>* energy, std::vector<T>* virial)
      : energy(energy), virial(virial) {}

  std::vector<T>* energy;
  std::vector<T>* virial;
};

}  // namespace deepmd
