// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <deepmd/c_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// One H-O-H molecule in a periodic cube. Lengths are in angstroms.
static const double xyz[] = {5.9572, 5., 5., 5., 5., 5., 4.76, 5.927, 5.};
static const double box[] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
static const int64_t types[] = {1, 0, 1};
static const uint8_t periodic[] = {1, 1, 1};

static DP_Call water_call(const DP_Neighbors* neighbors) {
  static const int64_t matrix_shape[] = {1, 3, 3};
  static const int64_t types_shape[] = {3};
  static const int64_t pbc_shape[] = {1, 3};
  static const DP_View positions = {
      xyz, {{DP_CPU, 0}, DP_FLOAT64, 3, matrix_shape, NULL, sizeof(xyz)}};
  static const DP_View cell = {
      box, {{DP_CPU, 0}, DP_FLOAT64, 3, matrix_shape, NULL, sizeof(box)}};
  const DP_View atom_types = {
      types, {{DP_CPU, 0}, DP_INT64, 1, types_shape, NULL, sizeof(types)}};
  const DP_View pbc = {
      periodic, {{DP_CPU, 0}, DP_BOOL, 2, pbc_shape, NULL, sizeof(periodic)}};
  const DP_Frames frames = {&positions, atom_types, pbc,  &cell,
                            NULL,       NULL,       NULL, 0};
  static const DP_OutputRequest outputs[] = {
      {"energy", NULL, NULL}, {"force", NULL, NULL}, {"virial", NULL, NULL}};
  const DP_Call call = {
      frames, neighbors, NULL, outputs, sizeof(outputs) / sizeof(outputs[0]),
      NULL};
  return call;
}

static int provides_outputs(const DP_EntryInfo* entry, const DP_Call* call) {
  for (uint64_t i = 0; i < call->output_count; ++i) {
    uint64_t j = 0;
    while (j < entry->output_count &&
           strcmp(entry->outputs[j].name, call->outputs[i].name) != 0) {
      ++j;
    }
    if (j == entry->output_count) {
      return 0;
    }
  }
  return 1;
}

static const char* water_entry(const DP_ProgramInfo* info,
                               const DP_Call* call) {
  if (info->type_count != 2 || strcmp(info->type_map[0], "O") != 0 ||
      strcmp(info->type_map[1], "H") != 0) {
    fputs("The example expects the type map [O, H].\n", stderr);
    return NULL;
  }
  const DP_Neighbors* neighbors = call->neighbors;
  const int32_t layout = neighbors ? DP_CANDIDATES : DP_PADDED;
  const int64_t edges = neighbors ? neighbors->source.layout.shape[0] : 0;
  for (uint64_t i = 0; i < info->entry_count; ++i) {
    const DP_EntryInfo* entry = &info->entries[i];
    if (entry->device_kind == DP_CPU && entry->boundary == DP_PERIODIC &&
        entry->layout == layout && entry->inputs[0].dtype == DP_FLOAT64 &&
        (!entry->frame_count || entry->frame_count == 1) &&
        entry->frame_min <= 1 && entry->slot_min <= 3 &&
        (!entry->slot_count || entry->slot_count == 3) &&
        (!entry->edge_count || entry->edge_count == edges) &&
        provides_outputs(entry, call)) {
      return entry->entry_id;
    }
  }
  fprintf(stderr,
          "No periodic CPU %s entry provides energy, force and virial "
          "for this water frame.\n",
          neighbors ? "candidates" : "padded");
  return NULL;
}

// Managed outputs retain the frame axis. Check validity before reading values.
static int read_output(DP_OutputView output,
                       const char* unit,
                       const char* row_axis,
                       double* values) {
  const DP_Quantity* quantity = &output.definition;
  const DP_Layout* layout = &output.values.layout;
  const int atomic = row_axis && strcmp(row_axis, "atom") == 0;
  if (!quantity->unit || strcmp(quantity->unit, unit) != 0 ||
      layout->device.kind != DP_CPU || layout->strides ||
      (layout->dtype != DP_FLOAT64 && layout->dtype != DP_FLOAT32) ||
      layout->rank != (row_axis ? 3u : 1u) || layout->shape[0] != 1 ||
      (row_axis && (layout->shape[1] != 3 || layout->shape[2] != 3 ||
                    strcmp(quantity->axes[0], row_axis) != 0 ||
                    strcmp(quantity->axes[1], "xyz") != 0))) {
    fprintf(stderr, "Unexpected layout or unit for %s.\n", quantity->name);
    return 0;
  }
  if (output.valid) {
    const DP_Layout* mask = &output.valid->layout;
    if (mask->device.kind != DP_CPU || mask->strides ||
        mask->dtype != DP_BOOL || mask->rank != (atomic ? 2u : 1u) ||
        mask->shape[0] != 1 || (atomic && mask->shape[1] != 3)) {
      fprintf(stderr, "Unexpected validity mask for %s.\n", quantity->name);
      return 0;
    }
    const uint8_t* valid = (const uint8_t*)output.valid->data;
    for (int i = 0; i < (atomic ? 3 : 1); ++i) {
      if (!valid[i]) {
        fprintf(stderr, "Invalid %s row %d.\n", quantity->name, i);
        return 0;
      }
    }
  }
  const void* data = output.values.data;
  for (int i = 0; i < (row_axis ? 9 : 1); ++i) {
    values[i] = layout->dtype == DP_FLOAT64 ? ((const double*)data)[i]
                                            : ((const float*)data)[i];
    if (!isfinite(values[i])) {
      fprintf(stderr, "Nonfinite %s component %d.\n", quantity->name, i);
      return 0;
    }
  }
  return 1;
}

static int print_result(DP_OutputView energy,
                        DP_OutputView force,
                        DP_OutputView virial) {
  double e, f[9], w[9];
  if (!read_output(energy, "eV", NULL, &e) ||
      !read_output(force, "eV/Å", "atom", f) ||
      !read_output(virial, "eV", "xyz", w)) {
    return EXIT_FAILURE;
  }
  printf("energy (eV) %.17g\n", e);
  for (int i = 0; i < 3; ++i) {
    printf("force[%d] (eV/angstrom) %.17g %.17g %.17g\n", i, f[3 * i],
           f[3 * i + 1], f[3 * i + 2]);
  }
  for (int i = 0; i < 3; ++i) {
    printf("virial[%d] (eV) %.17g %.17g %.17g\n", i, w[3 * i], w[3 * i + 1],
           w[3 * i + 2]);
  }
  return EXIT_SUCCESS;
}
