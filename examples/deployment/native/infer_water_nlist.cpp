// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/deepmd.hpp>

#include "water.h"

int main(int argc, char** argv) {
  try {
    deepmd::Program program(argc > 1 ? argv[1] : "model.pt2");
    const auto& info = program.describe();

    // Each center sees the other two atoms. All periodic images lie beyond 6 Å.
    if (info.cutoff > 6.) {
      fputs("The fixed candidate list covers cutoffs up to 6 Å.\n", stderr);
      return EXIT_FAILURE;
    }
    const int64_t offsets[] = {0, 2, 4, 6};
    const int64_t source[] = {1, 2, 0, 2, 0, 1};
    const int64_t shifts[6][3] = {};
    const int64_t offset_shape[] = {4};
    const int64_t source_shape[] = {6};
    const int64_t shift_shape[] = {6, 3};
    const DP_Device cpu = {DP_CPU, 0};
    const DP_Neighbors neighbors = {
        {offsets, {cpu, DP_INT64, 1, offset_shape, nullptr, sizeof(offsets)}},
        {source, {cpu, DP_INT64, 1, source_shape, nullptr, sizeof(source)}},
        {shifts, {cpu, DP_INT64, 2, shift_shape, nullptr, sizeof(shifts)}},
        nullptr};

    const auto call = water_call(&neighbors);
    const char* entry = water_entry(&info, &call);
    if (!entry) {
      return EXIT_FAILURE;
    }
    deepmd::Session session(program, entry, cpu);
    auto result = session.submit(call);
    result.wait();
    return print_result(result.get_output("energy"), result.get_output("force"),
                        result.get_output("virial"));
  } catch (const deepmd::Error& error) {
    fprintf(stderr, "%s\n", error.what());
    return EXIT_FAILURE;
  }
}
