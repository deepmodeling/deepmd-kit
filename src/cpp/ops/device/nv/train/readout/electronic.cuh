// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/train/traversal/program.cuh"

namespace deepmd::training {

// Each row of values holds a charge and a multiplicity. The lookup preserves
// the order of the supplied frames or distinct electronic states.
Var charge_spin_lookup(Program& p, const float* values, Index rows);

}  // namespace deepmd::training
