// SPDX-License-Identifier: LGPL-3.0-or-later
#include <array>
#include <string>

#include "water.h"

namespace {
using namespace deepmd_test;

void tensors(const deepmd::Program& program,
             const ExpectedRef& reference,
             const std::string& task,
             int boundary) {
  const bool dipole = task == "dipole";
  const auto total = "global_" + task;
  const int width = dipole ? 3 : 9;
  const int64_t shape[] = {1, 6, 3, 3};
  std::array<double, 54> sites{};
  DP_Buffer tensor{
      sites.data(),
      {cpu, DP_FLOAT64, dipole ? 3u : 4u, shape, nullptr, sizeof sites}};
  DP_OutputRequest outputs[] = {{task.c_str(), nullptr, nullptr},
                                {total.c_str(), nullptr, nullptr},
                                {"dipole_force", nullptr, nullptr},
                                {"dipole_virial", nullptr, nullptr},
                                {"dipole_atom_virial", nullptr, nullptr}};
  auto call = water(boundary);
  call.outputs = outputs;
  call.output_count = dipole ? 5 : 2;
  deepmd::Session full(program, entry(program, boundary).entry_id, cpu);
  if (boundary == DP_PERIODIC) {
    double cell[] = {13, 0, 0, 0, 13, 0, 0, 0, 0};
    auto invalid = call;
    DP_View box{cell, call.frames.cell->layout};
    invalid.frames.cell = &box;
    reject(DP_INVALID_ARGUMENT, [&] { full.evaluate(invalid); });
    cell[8] = NAN;
    reject(DP_INVALID_ARGUMENT, [&] { full.evaluate(invalid); });
  }
  auto baseline = full.evaluate(call);

  deepmd::Session external(
      program, entry(program, boundary, DP_CANDIDATES).entry_id, cpu);
  WaterNeighbors list(boundary);
  const auto candidates = list.view();
  call.neighbors = &candidates;
  outputs[0].values_buffer = &tensor;
  double xyz[18];
  std::copy_n(static_cast<const double*>(call.frames.positions->data), 18, xyz);
  DP_View positions{xyz, call.frames.positions->layout};
  auto invalid = call;
  invalid.frames.positions = &positions;
  xyz[17] = NAN;
  reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(invalid); });
  if (dipole && boundary == DP_OPEN) {
    int64_t types[] = {0, 1, 1, 0, 1, -1};
    DP_OutputRequest output{"dipole", nullptr, nullptr};
    auto padded = invalid;
    padded.frames.atom_types.data = types;
    padded.outputs = &output;
    padded.output_count = 1;
    auto missing = external.evaluate(padded);
    xyz[17] = 1.56;
    auto finite = external.evaluate(padded);
    compare("dipole", values(missing, "dipole", 18),
            values(finite, "dipole", 18), 18);
    const auto* a = missing.get_output("dipole").valid;
    const auto* b = finite.get_output("dipole").valid;
    check(a && b, "Missing dipole validity");
    check_shape(*a, {1, 6});
    check_shape(*b, {1, 6});
    const auto* valid = static_cast<const uint8_t*>(a->data);
    check(!valid[5] && std::equal(valid, valid + 6,
                                  static_cast<const uint8_t*>(b->data)),
          "Padding changed the dipole validity");
  }
  list.source[0] = 6;
  reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });
  list.source[0] = 1;
  if (!dipole) {
    outputs[1].name = "polar_force";
    reject(DP_UNSUPPORTED, [&] { external.evaluate(call); });
    outputs[1].name = total.c_str();
  }
  auto result = external.evaluate(call);
  external.close();
  auto atomic = result.get_output(task.c_str());
  auto global = result.get_output(total.c_str());
  check(
      atomic.values.data == sites.data() && atomic.valid && global.contributors,
      "Missing caller buffer or tensor masks");
  check_shape(*atomic.valid, {1, 6});
  check_shape(*global.contributors, {1, 6});
  const auto mask = reference.get("pbc", "mask");
  const auto* contributors =
      static_cast<const uint8_t*>(global.contributors->data);
  const auto* valid = static_cast<const uint8_t*>(atomic.valid->data);
  double sum[9]{};
  for (int i = 0; i < 6; ++i) {
    check(contributors[i] == mask.at(i) && valid[i] == mask.at(i),
          "Incorrect tensor site selection");
    if (contributors[i]) {
      for (int j = 0; j < width; ++j) {
        sum[j] += sites[i * width + j];
      }
    }
  }
  compare(total.c_str(), values(result, total.c_str(), width), sum, width);
  const auto verify = [&](const char* name, const char* field, size_t n) {
    const auto* actual = values(result, name, n);
    compare(name, actual, values(baseline, name, n), n);
    if (boundary == DP_PERIODIC) {
      const auto expected = reference.get("pbc", field);
      check(expected.size() == n, "Wrong reference size");
      compare(name, actual, expected.data(), n);
    }
  };
  verify(task.c_str(), task.c_str(), 6 * width);
  verify(total.c_str(), total.c_str(), width);
  if (dipole) {
    const auto response = result.get_output("dipole_force");
    check_shape(response.values, {1, 3, 6, 3});
    check(
        response.valid && static_cast<const uint8_t*>(response.valid->data)[1],
        "A noncontributing site must still receive its response");
    check_shape(result.get_output("dipole_atom_virial").values,
                {1, 3, 6, 3, 3});
    verify("dipole_force", "force", 54);
    verify("dipole_virial", "virial", 27);
    verify("dipole_atom_virial", "atom_virial", 162);
  }
}
}  // namespace

int main(int, char** argv) {
  const std::string directory = argv[1];
  deepmd_test::ExpectedRef reference;
  reference.load(directory + "/deeptensor.expected");
  for (const auto task : {"dipole", "polar"}) {
    deepmd::Program program(directory + "/deeptensor_" + task + ".pt2");
    for (const auto boundary : {DP_PERIODIC, DP_OPEN}) {
      tensors(program, reference, task, boundary);
    }
  }
}
