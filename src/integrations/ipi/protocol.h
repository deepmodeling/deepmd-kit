// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ipi {

constexpr double angstrom_per_bohr = 0.52917721;
constexpr double ev_per_hartree = 27.21138602;
constexpr size_t header_size = 12;
static_assert(sizeof(double) == 8, "i-PI requires 64-bit floating-point data.");

// i-PI sends lattice vectors as columns and expects the position axis of
// the virial first. DeePMD stores lattice vectors as rows and force first.
inline std::array<double, 9> transpose_and_scale(const double* in,
                                                 double scale) {
  std::array<double, 9> out;
  for (int i = 0; i < 9; ++i) {
    out[i] = in[(i % 3) * 3 + i / 3] * scale;
  }
  return out;
}

// Serialize one contiguous reply to avoid a sequence of short TCP writes.
// Input values are read-only and in eV, eV/angstrom and eV respectively.
inline void encode_forces(std::string& reply,
                          int32_t atoms,
                          double energy,
                          const double* force,
                          const double* virial) {
  const auto append = [&](const auto& value) {
    reply.append(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  reply = "FORCEREADY  ";
  append(energy / ev_per_hartree);
  append(atoms);
  for (size_t i = 0; i < 3 * static_cast<size_t>(atoms); ++i) {
    append(force[i] * (angstrom_per_bohr / ev_per_hartree));
  }
  for (double component : transpose_and_scale(virial, 1.0 / ev_per_hartree)) {
    append(component);
  }
  constexpr int32_t extra_size = 7;
  append(extra_size);
  reply += "nothing";
}

}  // namespace ipi
