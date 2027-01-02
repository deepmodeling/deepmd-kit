// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/deepmd.hpp>

#include "water.h"

int main(int argc, char** argv) {
  try {
    deepmd::Program program(argc > 1 ? argv[1] : "model.pt2");
    const auto call = water_call(nullptr);
    const char* entry = water_entry(&program.describe(), &call);
    if (!entry) {
      return EXIT_FAILURE;
    }

    deepmd::Session session(program, entry, {DP_CPU, 0});
    auto result = session.evaluate(call);
    session.close();

    // The result owns the managed arrays even after the session closes.
    return print_result(result.get_output("energy"), result.get_output("force"),
                        result.get_output("virial"));
  } catch (const deepmd::Error& error) {
    fprintf(stderr, "%s\n", error.what());
    return EXIT_FAILURE;
  }
}
