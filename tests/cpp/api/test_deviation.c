// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/c_api.h>
#include <math.h>
#include <stdio.h>

#define CHECK(condition)                                                \
  do {                                                                  \
    if (!(condition)) {                                                 \
      fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #condition); \
      return 1;                                                         \
    }                                                                   \
  } while (0)

int main(void) {
  // Two ranks contribute (8,-2) and (0,2) eV to the two models. Frame 1
  // rotates both tensors by 45 degrees. Frame 2 has no physical atoms.
  double first[3][9] = {{8 - 2}, {3, 3, 0, 3, 3}, {NAN}};
  float second[3][9] = {{0 + 2}, {1, 1, 0, 1, 1}, {NAN}};
  const int64_t shape[] = {3, 3, 3};
  const int64_t atoms[] = {2, 2, 0};
  const DP_Device cpu = {DP_CPU, 0};
  const DP_View counts = {atoms, {cpu, DP_INT64, 1, shape, NULL, sizeof atoms}};
  DP_View members[] = {
      {first, {cpu, DP_FLOAT64, 3, shape, NULL, sizeof first}},
      {second, {cpu, DP_FLOAT32, 3, shape, NULL, sizeof second}}};
  double result[3] = {-1, -1, -1};
  uint8_t valid[3];
  DP_Destination output = {
      {result, {cpu, DP_FLOAT64, 1, shape, NULL, sizeof result}},
      {valid, {cpu, DP_BOOL, 1, shape, NULL, sizeof valid}},
      NULL};
  DP_Comparison input = {"virial", members, 2, NULL, &counts, NULL, NULL};
  // A shorter member has valid storage but cannot be aligned frame by frame.
  const int64_t shorter[] = {2, 3, 3};
  members[1].layout.shape = shorter;
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, NULL) ==
        DP_INVALID_ARGUMENT);
  CHECK(result[0] == -1. && result[1] == -1. && result[2] == -1.);
  members[1].layout.shape = shape;
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, NULL) == DP_OK);
  CHECK(valid[0] && valid[1] && !valid[2]);
  CHECK(result[0] == 1. && result[1] == 1.);
  double level = 0.5;
  input.relative_level = &level;
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, NULL) == DP_OK);
  CHECK(fabs(result[0] - 0.4) < 1e-14 && fabs(result[1] - 0.4) < 1e-14);

  // Interleaved model rows after reverse communication, including a masked
  // site and a site whose ghost and owner contributions cancel.
  const int64_t strides[] = {6, 1};
  const uint8_t mask[] = {1, 0, 1};
  double rows[3][6] = {{3 - 3}, {NAN}, {0, 6, 8, 0, 0, 0}};
  const DP_View selection = {mask, {cpu, DP_BOOL, 1, shape, NULL, sizeof mask}};
  const DP_View forces[] = {
      {rows, {cpu, DP_FLOAT64, 2, shape, strides, sizeof rows}},
      {&rows[0][3],
       {cpu, DP_FLOAT64, 2, shape, strides, sizeof rows - 3 * sizeof(double)}}};
  input.quantity = "force";
  input.members = forces;
  input.valid = &selection;
  input.atom_counts = NULL;
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, NULL) == DP_OK);
  CHECK(valid[0] && !valid[1] && valid[2]);
  CHECK(result[0] == 0. && fabs(result[2] - 5. / 5.5) < 1e-14);
  level = 0.;
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, NULL) ==
        DP_INVALID_ARGUMENT);
  input.relative_level = NULL;
  input.valid = NULL;
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, NULL) ==
        DP_INVALID_ARGUMENT);
  return 0;
}
