// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cstdio>

#include "deepmd/deepmd.hpp"

int main(int argc, char** argv) {
  deepmd::hpp::DeepPot dp(argc > 1 ? argv[1] : "model.pt2");
  std::vector<double> coord = {1., 0., 0., 0., 0., 1.5, 1., 0., 3.};
  std::vector<double> cell = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
  std::vector<int> atype = {1, 0, 1};
  double e;
  std::vector<double> f, v;
  dp.compute(e, f, v, coord, atype, cell);
  std::printf("energy: %f\n", e);
  for (int ii = 0; ii < 9; ++ii) {
    std::printf("force[%d]: %f\n", ii, f[ii]);
  }
  for (int ii = 0; ii < 9; ++ii) {
    std::printf("virial[%d]: %f\n", ii, v[ii]);
  }
}
