// SPDX-License-Identifier: LGPL-3.0-or-later
#include <stdlib.h>

#include "deepmd/c_api.h"
#include "water.h"

int main(int argc, char** argv) {
  DP_DeepPot* dp = DP_NewDeepPot(argc > 1 ? argv[1] : "model.pt2");
  double energy, force[9], virial[9];
  const char* error = DP_DeepPotCheckOK(dp);
  if (error && !*error) {
    DP_DeleteChar(error);
    DP_DeepPotCompute2(dp, 1, 3, xyz, types, box, NULL, NULL, &energy, force,
                       virial, NULL, NULL);
    error = DP_DeepPotCheckOK(dp);
  }
  DP_DeleteDeepPot(dp);
  if (!error || *error) {
    fprintf(stderr, "%s\n", error ? error : "Could not read the model status.");
    DP_DeleteChar(error);
    return EXIT_FAILURE;
  }
  DP_DeleteChar(error);
  print_result(energy, force, virial);
  return EXIT_SUCCESS;
}
