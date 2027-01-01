// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/c_api.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr)                                             \
  do {                                                          \
    if (!(expr)) {                                              \
      fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); \
      return 1;                                                 \
    }                                                           \
  } while (0)

#define RUN(expr)                                                           \
  do {                                                                      \
    DP_Status status = (expr);                                              \
    if (status != DP_OK) {                                                  \
      fprintf(stderr, "%s failed (%d): %s\n", #expr, (int)status, message); \
      return 1;                                                             \
    }                                                                       \
  } while (0)

static int evaluate(DP_Program* program,
                    const DP_EntryInfo* entry,
                    double values[5][16],
                    int close_program) {
  char message[512] = {0};
  DP_Error error = {message, sizeof message, 0, 0};
  const DP_Device cpu = {DP_CPU, 0};
  DP_Session* session;
  DP_Result *batch, *single;
  CHECK(dp_create_session(program, entry->entry_id, (DP_Device){DP_CPU, 1},
                          &session, &error) == DP_INVALID_ARGUMENT);
  CHECK(!session);
  RUN(dp_create_session(program, entry->entry_id, cpu, &session, &error));

  if (close_program) {
    RUN(dp_close(program, &error));
  }

  // A single periodic box is broadcast across both sides of the 4 Å cutoff.
  const double distance[] = {1.25, 3.999999, 4, 4.000001, 5};
  const double cell[3][3] = {{24, 0, 0}, {0, 24, 0}, {0, 0, 24}};
  const int64_t types[] = {0, 1};
  const uint8_t periodic[] = {1, 1, 1};
  double positions[5][2][3] = {0};
  double force[5][2][4] = {0};
  for (int i = 0; i < 5; ++i) {
    positions[i][1][0] = distance[i];
    force[i][0][3] = force[i][1][3] = 123;
  }
  int64_t xyz_shape[] = {5, 2, 3};
  int64_t box_shape[] = {5, 3, 3};
  const int64_t box_strides[] = {0, 3, 1};
  const int64_t pbc_strides[] = {0, 1};
  const int64_t force_strides[] = {8, 4, 1};
  const DP_View xyz = {positions,
                       {cpu, DP_FLOAT64, 3, xyz_shape, NULL, sizeof positions}};
  const DP_View box = {
      cell, {cpu, DP_FLOAT64, 3, box_shape, box_strides, sizeof cell}};
  DP_Buffer forces = {
      force, {cpu, DP_FLOAT64, 3, xyz_shape, force_strides, sizeof force}};
  DP_OutputRequest requests[] = {
      {"energy", NULL, NULL}, {"virial", NULL, NULL}, {"force", &forces, NULL}};
  DP_Call call = {0};
  call.frames.positions = &xyz;
  call.frames.cell = &box;
  call.frames.atom_types =
      (DP_View){types, {cpu, DP_INT64, 1, xyz_shape + 1, NULL, sizeof types}};
  call.frames.pbc = (DP_View){
      periodic, {cpu, DP_BOOL, 2, box_shape, pbc_strides, sizeof periodic}};
  call.outputs = requests;
  call.output_count = 3;

  DP_Buffer alias = {positions,
                     {cpu, DP_FLOAT64, 3, xyz_shape, NULL, sizeof positions}};
  requests[2].values_buffer = &alias;
  CHECK(dp_submit(session, &call, &batch, &error) == DP_INVALID_ARGUMENT);
  CHECK(!batch && positions[0][1][0] == distance[0]);
  requests[2].values_buffer = &forces;

  // The final padding element is never touched. One byte less must fail.
  forces.layout.accessible_bytes = sizeof force - sizeof(double) - 1;
  CHECK(dp_submit(session, &call, &batch, &error) == DP_INSUFFICIENT_CAPACITY);
  CHECK(!batch && error.required_bytes == sizeof force - sizeof(double));
  CHECK(force[0][0][0] == 0);
  forces.layout.accessible_bytes = error.required_bytes;
  RUN(dp_submit(session, &call, &batch, &error));
  RUN(dp_wait(batch, NULL, &error));

  // Reuse the input descriptors, change the first frame, and keep both
  // results beyond the lifetime of the session and the program handle.
  xyz_shape[0] = box_shape[0] = 1;
  positions[0][1][0] = distance[4];
  call.output_count = 1;
  RUN(dp_submit(session, &call, &single, &error));
  RUN(dp_destroy_session(session, &error));
  RUN(dp_wait(single, NULL, &error));

  DP_OutputView one, energies, virials, rows;
  CHECK(dp_get_output(single, "force", &one, &error) == DP_NOT_REQUESTED);
  RUN(dp_get_output(single, "energy", &one, &error));
  RUN(dp_get_output(batch, "energy", &energies, &error));
  RUN(dp_get_output(batch, "force", &rows, &error));
  RUN(dp_get_output(batch, "virial", &virials, &error));
  CHECK(energies.values.layout.rank == 1 &&
        energies.values.layout.shape[0] == 5);
  CHECK(virials.values.layout.rank == 3 &&
        virials.values.layout.shape[1] == 3 &&
        virials.values.layout.shape[2] == 3);
  CHECK(rows.values.data == force && rows.values.layout.strides[1] == 4);
  CHECK(rows.values.layout.shape[0] == 5 && rows.distribution == DP_OWNED_ROWS);
  CHECK(energies.values.layout.dtype == DP_FLOAT64 &&
        virials.values.layout.dtype == DP_FLOAT64 &&
        one.values.layout.dtype == DP_FLOAT64);
  CHECK(!strcmp(energies.definition.unit, "eV") &&
        !strcmp(virials.definition.unit, "eV") &&
        !strcmp(rows.definition.unit, "eV/Å"));
  const double* energy = energies.values.data;
  const double* virial = virials.values.data;
  const double delta = *(const double*)one.values.data - energy[4];
  CHECK(-1e-12 < delta && delta < 1e-12);
  for (int i = 0; i < 5; ++i) {
    values[i][0] = energy[i];
    for (int j = 0; j < 2; ++j) {
      CHECK(!rows.valid || ((const uint8_t*)rows.valid->data)[2 * i + j]);
      CHECK(force[i][j][3] == 123);
      for (int k = 0; k < 3; ++k) {
        values[i][1 + 3 * j + k] = force[i][j][k];
      }
    }
    for (int k = 0; k < 9; ++k) {
      values[i][7 + k] = virial[9 * i + k];
    }
  }
  const DP_Stream invalid = {{DP_CUDA, 0}, NULL};
  CHECK(dp_release(single, &invalid, &error) == DP_INVALID_ARGUMENT);
  RUN(dp_release(single, NULL, &error));
  RUN(dp_release(batch, NULL, &error));
  return 0;
}

int main(int argc, char** argv) {
  CHECK(argc == 2 || argc >= 4);
  DP_Session* session;
  char message[512] = {0};
  DP_Error error = {message, sizeof message, 0, 0};
  DP_Program* program;
  DP_ProgramInfo info;
  const DP_Device cpu = {DP_CPU, 0};
  CHECK(dp_initialize(0, NULL, &error) == DP_ABI_MISMATCH);
  CHECK(error.required == 0);
  CHECK(dp_initialize(DP_ABI_VERSION, "incorrect", &error) ==
        DP_BUILD_MISMATCH);
  // A truncated diagnostic still reports the required length. The caller
  // can keep that error across unrelated queries and retry with a valid file.
  char short_message[2] = {0};
  DP_Error diagnostic = {short_message, sizeof short_message, 0, 0};
  CHECK(dp_open(DP_ABI_VERSION, "", &program, &diagnostic) ==
        DP_INVALID_ARGUMENT);
  CHECK(!program && diagnostic.required > sizeof short_message);
  CHECK(short_message[0] && short_message[1] == '\0');
  CHECK(dp_describe(program, &info, NULL) == DP_INVALID_ARGUMENT);
  const uint64_t required = diagnostic.required;
  RUN(dp_initialize(DP_ABI_VERSION, DP_BUILD_ID, &error));
  double reference[5][16];
  for (int archive = 1; archive <= (argc > 2 ? 2 : 1); ++archive) {
    RUN(dp_open(DP_ABI_VERSION, argv[archive], &program, &error));
    CHECK(diagnostic.required == required && short_message[0]);
    RUN(dp_describe(program, &info, &error));
    CHECK(info.type_count == 2 && !strcmp(info.type_map[0], "C") &&
          !strcmp(info.type_map[1], "N"));
    const DP_EntryInfo *entry = NULL, *secondary = NULL;
    for (uint64_t i = 0; i < info.entry_count; ++i) {
      const DP_EntryInfo* candidate = info.entries + i;
      if (candidate->device_kind == DP_CPU && candidate->layout == DP_PADDED &&
          candidate->boundary == DP_PERIODIC) {
        entry = candidate;
      }
      if (candidate->device_kind == DP_CPU && candidate->layout == DP_PADDED &&
          candidate->boundary == DP_OPEN) {
        secondary = candidate;
      }
    }
    CHECK(entry);
    if (archive == 1) {
      CHECK(evaluate(program, entry, reference, 1) == 0);
    } else {
      CHECK(secondary);
      for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
          for (int attempt = 0; attempt < 2; ++attempt) {
            CHECK(dp_create_session(program, secondary->entry_id, cpu, &session,
                                    &error) == DP_INVALID_PROGRAM);
            CHECK(!session && error.required > 1);
          }
        }
        double actual[5][16];
        CHECK(evaluate(program, entry, actual, 0) == 0);
        for (int i = 0; i < 5; ++i) {
          for (int j = 0; j < 16; ++j) {
            const double delta = actual[i][j] - reference[i][j];
            CHECK(-1e-11 < delta && delta < 1e-11);
          }
        }
      }
      RUN(dp_close(program, &error));
    }
  }
  for (int i = 3; i < argc; ++i) {
    if (dp_open(DP_ABI_VERSION, argv[i], &program, &error) !=
        DP_INVALID_PROGRAM) {
      fprintf(stderr, "Expected rejection while opening %s\n", argv[i]);
      return 1;
    }
    CHECK(!program && error.required > 1);
  }
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 16; ++j) {
      printf(j ? " %.17g" : "%.17g", reference[i][j]);
    }
    putchar('\n');
  }
  return 0;
}
