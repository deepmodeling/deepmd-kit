// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stdio.h>

// One H-O-H molecule in a cubic cell. Lengths are in angstroms.
static const double xyz[] = {5.9572, 5., 5., 5., 5., 5., 4.76, 5.927, 5.};
static const double box[] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
static const int types[] = {1, 0, 1};

#ifdef __cplusplus
#include <vector>

const std::vector<double> coord(xyz, xyz + 9);
const std::vector<double> cell(box, box + 9);
const std::vector<int> atype(types, types + 3);
#endif

static void print_result(double energy,
                         const double* force,
                         const double* virial) {
  printf("energy (eV) %.15g\n", energy);
  for (int i = 0; i < 3; ++i) {
    printf("force[%d] (eV/angstrom) %.15g %.15g %.15g\n", i, force[3 * i],
           force[3 * i + 1], force[3 * i + 2]);
  }
  for (int i = 0; i < 3; ++i) {
    printf("virial[%d] (eV) %.15g %.15g %.15g\n", i, virial[3 * i],
           virial[3 * i + 1], virial[3 * i + 2]);
  }
}
