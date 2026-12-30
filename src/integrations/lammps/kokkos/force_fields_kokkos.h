// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "deepmd/canonical_graph.h"
#include "error.h"

namespace LAMMPS_NS {

// The SDK owns each contiguous field until the callback returns. Spatial
// and magnetic forces can have different component widths.
template <class Consumer>
void consume_force_field(Error* error,
                         const DP_DeviceField& field,
                         const Consumer& consume) {
  if (field.item_size == sizeof(float)) {
    consume(static_cast<const float*>(field.data));
  } else if (field.item_size == sizeof(double)) {
    consume(static_cast<const double*>(field.data));
  } else {
    error->one(FLERR, "Expected 4- or 8-byte force components, got {} bytes.",
               field.item_size);
  }
}

template <bool Magnetic, class Consumer>
void consume_force_fields(Error* error,
                          const DP_DeviceField* fields,
                          int count,
                          const Consumer& consume) {
  constexpr int expected = Magnetic ? 2 : 1;
  if (count != expected) {
    error->one(FLERR, "Expected {} DeePMD force fields, got {}.", expected,
               count);
  }
  consume_force_field(error, fields[0], [&](const auto* force) {
    if constexpr (Magnetic) {
      consume_force_field(error, fields[1], [&](const auto* magnetic) {
        consume(force, magnetic);
      });
    } else {
      consume(force, static_cast<const double*>(nullptr));
    }
  });
}

}  // namespace LAMMPS_NS
