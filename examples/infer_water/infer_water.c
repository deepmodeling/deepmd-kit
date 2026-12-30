// SPDX-License-Identifier: LGPL-3.0-or-later
#include <stdio.h>
#include <stdlib.h>

#include "deepmd/c_api.h"

int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : "model.pt2";
  const double coord[] = {1., 0., 0., 0., 0., 1.5, 1., 0., 3.};
  const double cell[] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
  const int atype[] = {1, 0, 1};
  double e, f[9], v[9];

  DP_DeepPot* dp = DP_NewDeepPot(model);
  const char* error = DP_DeepPotCheckOK(dp);
  if (!*error) {
    DP_DeleteChar(error);
    DP_DeepPotCompute2(dp, 1, 3, coord, atype, cell, NULL, NULL, &e, f, v, NULL,
                       NULL);
    error = DP_DeepPotCheckOK(dp);
  }
  DP_DeleteDeepPot(dp);
  if (*error) {
    fprintf(stderr, "%s\n", error);
    DP_DeleteChar(error);
    return EXIT_FAILURE;
  }
  DP_DeleteChar(error);

  printf("energy: %f\n", e);
  for (int ii = 0; ii < 9; ++ii) {
    printf("force[%d]: %f\n", ii, f[ii]);
  }
  for (int ii = 0; ii < 9; ++ii) {
    printf("virial[%d]: %f\n", ii, v[ii]);
  }
  return EXIT_SUCCESS;
}
