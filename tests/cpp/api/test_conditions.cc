// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <string>

#include "water.h"

namespace {
using namespace deepmd_test;

void frame_and_site(const std::string& directory) {
  ExpectedRef reference;
  reference.load(directory + "/fparam_aparam_default.expected");
  deepmd::Program required(directory + "/fparam_aparam.pt2");
  deepmd::Program optional(directory + "/fparam_aparam_default.pt2");
  deepmd::Session first(required, entry(required, DP_PERIODIC).entry_id, cpu);
  deepmd::Session second(optional, entry(optional, DP_PERIODIC).entry_id, cpu);
  const int64_t rows[] = {2, 6, 1}, frames[] = {2, 1};
  int64_t oxygen[2][6]{};
  double ap[12];
  std::fill_n(ap, 12, 0.25852028);
  double fp[] = {NAN, 0.5};
  uint8_t present[] = {0, 1};
  uint8_t occupied[12];
  std::fill_n(occupied, 12, 1);
  const DP_View frame_mask{present,
                           {cpu, DP_BOOL, 1, frames, nullptr, sizeof present}};
  const DP_View row_mask{occupied,
                         {cpu, DP_BOOL, 2, rows, nullptr, sizeof occupied}};
  DP_Input inputs[] = {{"aparam",
                        {ap, {cpu, DP_FLOAT64, 3, rows, nullptr, sizeof ap}},
                        nullptr,
                        &row_mask},
                       {"fparam",
                        {fp, {cpu, DP_FLOAT64, 2, frames, nullptr, sizeof fp}},
                        &frame_mask,
                        nullptr}};
  auto call = water<2>(DP_PERIODIC);
  call.frames.atom_types = {oxygen,
                            {cpu, DP_INT64, 2, rows, nullptr, sizeof oxygen}};
  call.frames.inputs = inputs;
  call.frames.input_count = 2;
  reject(DP_INVALID_ARGUMENT, [&] { first.evaluate(call); });
  auto mixed = second.evaluate(call);
  inputs[0].frame_present = &frame_mask;
  reject(DP_INVALID_ARGUMENT, [&] { second.evaluate(call); });
  inputs[0].frame_present = nullptr;
  occupied[6] = 0;
  reject(DP_INVALID_ARGUMENT, [&] { second.evaluate(call); });
  occupied[6] = 1;
  fp[0] = 0.25852028;
  inputs[1].frame_present = nullptr;
  check_frames(first.evaluate(call), reference, {"default", "override"});
  call.frames.input_count = 1;
  reject(DP_INVALID_ARGUMENT, [&] { first.evaluate(call); });
  check_frames(second.evaluate(call), reference, {"default", "default"});

  // Change just one site of the second frame. Compare with the same
  // geometry and this frame's six parameters in an independent call.
  ap[8] = 0.75;
  auto distinct = second.evaluate(call);
  auto one = water(DP_PERIODIC);
  one.frames.atom_types.data = oxygen[1];
  auto site = inputs[0];
  site.values = {ap + 6,
                 {cpu, DP_FLOAT64, 2, rows + 1, nullptr, 6 * sizeof(double)}};
  site.row_present = nullptr;
  one.frames.inputs = &site;
  one.frames.input_count = 1;
  auto single = second.evaluate(one);
  const auto* energy = values(distinct, "energy", 2);
  check(std::abs(energy[0] - energy[1]) > 1e-6,
        "The atomic parameter had no effect");
  compare("atom_energy", values(distinct, "atom_energy", 12) + 6,
          values(single, "atom_energy", 6), 6);

  // A missing value at a padding slot does not invalidate a physical row.
  occupied[6] = 0;
  oxygen[1][0] = -1;
  ap[6] = NAN;
  auto padded = second.evaluate(call);
  const auto force = padded.get_output("force");
  check(force.valid && !static_cast<const uint8_t*>(force.valid->data)[6],
        "Padding was treated as a physical atom");
  check_frames(mixed, reference, {"default", "override"});
}

void site_channels(const std::string& directory) {
  const std::string stem = directory + "/deeppot_dpa1_graph_aparam";
  ExpectedRef reference;
  reference.load(stem + ".expected");
  deepmd::Program program(stem + ".pt2");
  deepmd::Session session(
      program, entry(program, DP_PERIODIC, DP_CANDIDATES).entry_id, cpu);
  auto call = water(DP_PERIODIC);
  WaterNeighbors list(DP_PERIODIC);
  const auto candidates = list.view();
  call.neighbors = &candidates;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  int64_t shape[] = {6, 2};
  double params[12];
  for (int i = 0; i < 12; ++i) {
    params[i] = (i + 1) * 0.1;
  }
  DP_Input input{"aparam",
                 {params, {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof params}},
                 nullptr,
                 nullptr};
  call.frames.inputs = &input;
  call.frames.input_count = 1;
  auto original = session.evaluate(call);
  check_frames(original, reference, {"pbc"});
  for (int i = 0; i < 12; i += 2) {
    std::swap(params[i], params[i + 1]);
  }
  auto swapped = session.evaluate(call);
  check(std::abs(*values(original, "energy", 1) -
                 *values(swapped, "energy", 1)) > 1e-10,
        "Interchanging parameter channels had no effect");
}

void cluster(const std::string& stem) {
  ExpectedRef reference;
  reference.load(stem + ".expected");
  deepmd::Program program(stem + ".pt2");
  deepmd::Session session(program,
                          entry(program, DP_OPEN, DP_CANDIDATES).entry_id, cpu);
  WaterNeighbors list(DP_OPEN);
  const auto neighbors = list.view();
  auto call = water(DP_OPEN);
  call.neighbors = &neighbors;
  auto neutral = session.evaluate(call);
  const int64_t state[] = {1, 2}, width = 2;
  const DP_Input input{
      "charge_spin",
      {state, {cpu, DP_INT64, 1, &width, nullptr, sizeof state}},
      nullptr,
      nullptr};
  call.frames.inputs = &input;
  call.frames.input_count = 1;
  check_frames(session.evaluate(call), reference, {"explicit"});
  check_frames(neutral, reference, {"default"});
}

void periodic_sum(const std::string& stem) {
  ExpectedRef reference;
  reference.load(stem + ".expected");
  deepmd::Program program(stem + ".pt2");
  // A skew cell brings two groups within range across the first face.
  const double cell[] = {13, 0, 0, 0.6, 12.5, 0, -0.4, 0.8, 13.5};
  const DP_View lattice{cell, water(DP_PERIODIC).frames.cell->layout};
  for (const auto boundary : {DP_OPEN, DP_PERIODIC}) {
    deepmd::Session session(
        program, entry(program, boundary, DP_CANDIDATES).entry_id, cpu);
    WaterNeighbors list(boundary);
    const auto neighbors = list.view();
    auto call = water(boundary);
    call.neighbors = &neighbors;
    if (boundary == DP_PERIODIC) {
      const float rounded[] = {13, 0, 0, 0.6f, 12.5f, 0, -0.4f, 0.8f, 13.5f};
      DP_View narrow{rounded, lattice.layout};
      narrow.layout.dtype = DP_FLOAT32;
      narrow.layout.accessible_bytes = sizeof rounded;
      call.frames.cell = &narrow;
      reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
      // Invertible, but too ill-conditioned for the reciprocal sum.
      const double flat[] = {13, 0, 0, 0, 13, 0, 13, 0, 1e-6};
      const DP_View thin{flat, lattice.layout};
      call.frames.cell = &thin;
      reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
      // Check the mesh bound before a generated conversion to int64.
      const double huge[] = {1e20, 0, 0, 0, 13, 0, 0, 0, 13};
      const DP_View unbounded{huge, lattice.layout};
      call.frames.cell = &unbounded;
      reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
      call.frames.cell = &lattice;
    }
    check_frames(session.evaluate(call), reference,
                 {boundary == DP_PERIODIC ? "periodic" : "cluster"});
  }
}

void charge_spin(const std::string& directory) {
  ExpectedRef reference;
  reference.load(directory + "/chg_spin.expected");
  deepmd::Program program(directory + "/chg_spin.pt2");
  const int64_t shape[] = {2, 2};
  const uint8_t present[] = {0, 1};
  const DP_View mask{present,
                     {cpu, DP_BOOL, 1, shape, nullptr, sizeof present}};
  for (const auto boundary : {DP_OPEN, DP_PERIODIC}) {
    const std::string prefix = boundary == DP_OPEN ? "nopbc_" : "";
    const auto& selected = entry(program, boundary);
    const auto* end = selected.inputs + selected.input_count;
    const auto* condition =
        std::find_if(selected.inputs, end, [](const auto& item) {
          return std::string(item.name) == "charge_spin";
        });
    check(condition != end && condition->rank == 1 &&
              std::string(condition->axes[0]) == "2" &&
              condition->index_ranges && condition->default_values &&
              condition->default_values[0] == 0 &&
              condition->default_values[1] == 1,
          "Incomplete electronic state declaration");
    deepmd::Session session(program, selected.entry_id, cpu);
    auto call = water<2>(boundary);
    int64_t states[] = {1, 2, 1, 2};
    DP_Input input{"charge_spin",
                   {states, {cpu, DP_INT64, 2, shape, nullptr, sizeof states}},
                   &mask,
                   nullptr};
    call.frames.inputs = &input;
    call.frames.input_count = 1;
    const auto fallback = prefix + "default",
               explicit_state = prefix + "explicit";
    check_frames(session.evaluate(call), reference, {fallback, explicit_state});
    states[2] = condition->index_ranges[0].end;
    reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
    input.frame_present = nullptr;
    input.values.layout.rank = 1;
    check_frames(session.evaluate(call), reference,
                 {explicit_state, explicit_state});
    input.values.data = nullptr;
    reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
    call.frames.input_count = 0;
    check_frames(session.evaluate(call), reference, {fallback, fallback});
  }
}
}  // namespace

int main(int, char** argv) {
  frame_and_site(argv[1]);
  charge_spin(argv[1]);
  site_channels(argv[1]);
  const std::string prefix = std::string(argv[1]) + "/deeppot_";
  for (const auto family : {"dpa4", "dpa4c"}) {
    const auto stem = prefix + family + "_long_range";
    cluster(stem);
    periodic_sum(stem + "_periodic");
  }
  periodic_sum(prefix + "dpa4c_long_range_periodic_bridged");
}
