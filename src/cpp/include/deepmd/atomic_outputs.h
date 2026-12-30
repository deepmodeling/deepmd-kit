// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

namespace deepmd {

/**
 * @brief Optional per-atom energy and virial outputs for host evaluation.
 *
 * Each non-null pointer requests one field, even for an empty domain.
 * Results follow input order. Each frame contributes one energy in eV
 * and nine row-major virial components in eV per atom. An ensemble
 * stores one such vector per model. Request atomic virials only when
 * the model supplies them.
 *
 * With an external neighbor list, pass one frame with local atoms first,
 * followed by nghost images. Set ago to zero when rebuilding the list or
 * changing atom order. For .pt2 models, supply one aparam row per owned
 * atom. The native C++ interface reports this layout through
 * is_aparam_nall(). Only owners contribute energy. Complete single-domain
 * graphs fold periodic images onto owners. A bounded or distributed graph
 * can retain image rows. Return their forces, magnetic forces and atomic
 * virials to their owners.
 */
template <typename T>
struct AtomicOutputs {
  AtomicOutputs(std::vector<T>* energy, std::vector<T>* virial)
      : energy(energy), virial(virial) {}

  std::vector<T>* energy;
  std::vector<T>* virial;
};

}  // namespace deepmd
