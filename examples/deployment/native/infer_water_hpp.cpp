// SPDX-License-Identifier: LGPL-3.0-or-later
#include "deepmd/deepmd.hpp"
#include "water.h"

int main(int argc, char** argv) {
  deepmd::hpp::DeepPot dp(argc > 1 ? argv[1] : "model.pt2");
  double energy;
  std::vector<double> force, virial;
  dp.compute(energy, force, virial, coord, atype, cell);
  print_result(energy, force.data(), virial.data());
}
