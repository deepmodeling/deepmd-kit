// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// The energy and charge readouts use the same derivative request.
enum class Tally { Forces, Global, Atomic, EnergyOnly };

constexpr bool needs_forces(Tally request) {
  return request != Tally::EnergyOnly;
}

constexpr bool needs_stress(Tally request) {
  return request == Tally::Global || request == Tally::Atomic;
}

}  // namespace deepmd
