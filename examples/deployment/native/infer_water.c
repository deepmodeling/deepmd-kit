// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/c_api.h>

#include "water.h"

static int success(DP_Status status, const DP_Error* error) {
  if (status == DP_OK) {
    return 1;
  }
  fprintf(
      stderr, "%s\n",
      status == DP_ABI_MISMATCH ? "Incompatible DeePMD ABI." : error->message);
  return 0;
}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "model.pt2";
  char message[1024];
  DP_Error error = {message, sizeof(message), 0, 0};
  DP_Program* program = NULL;
  DP_Session* session = NULL;
  DP_Result* result = NULL;
  DP_ProgramInfo info;
  const DP_Device cpu = {DP_CPU, 0};
  const DP_Call call = water_call(NULL);
  DP_OutputView energy, force, virial;
  int status = EXIT_FAILURE;

  if (!success(dp_initialize(DP_ABI_VERSION, DP_BUILD_ID, &error), &error) ||
      !success(dp_open(DP_ABI_VERSION, path, &program, &error), &error) ||
      !success(dp_describe(program, &info, &error), &error)) {
    goto cleanup;
  }
  const char* entry = water_entry(&info, &call);
  if (!entry ||
      !success(dp_create_session(program, entry, cpu, &session, &error),
               &error) ||
      !success(dp_submit(session, &call, &result, &error), &error) ||
      !success(dp_wait(result, NULL, &error), &error)) {
    goto cleanup;
  }
  if (success(dp_get_output(result, "energy", &energy, &error), &error) &&
      success(dp_get_output(result, "force", &force, &error), &error) &&
      success(dp_get_output(result, "virial", &virial, &error), &error)) {
    status = print_result(energy, force, virial);
  }

cleanup:
  if (result && !success(dp_release(result, NULL, &error), &error)) {
    status = EXIT_FAILURE;
  }
  if (session && !success(dp_destroy_session(session, &error), &error)) {
    status = EXIT_FAILURE;
  }
  if (program && !success(dp_close(program, &error), &error)) {
    status = EXIT_FAILURE;
  }
  return status;
}
