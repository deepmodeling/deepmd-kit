// SPDX-License-Identifier: LGPL-3.0-or-later
#include "deepmd/deepmd.hpp"
#include "water.h"

int main(int argc, char** argv) {
  deepmd::hpp::DeepPot dp(argc > 1 ? argv[1] : "model.pt2");

  // Each row lists the other two atoms. No periodic image is within the cutoff.
  int centers[] = {0, 1, 2};
  int counts[] = {2, 2, 2};
  int indices[][2] = {{1, 2}, {0, 2}, {0, 1}};
  int* rows[] = {indices[0], indices[1], indices[2]};
  deepmd::hpp::InputNlist neighbors(3, centers, counts, rows);

  double energy;
  std::vector<double> force, virial;
  dp.compute(energy, force, virial, coord, atype, cell, 0, neighbors, 0);
  print_result(energy, force.data(), virial.data());
}
