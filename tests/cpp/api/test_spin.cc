// SPDX-License-Identifier: LGPL-3.0-or-later
#include <array>
#include <numeric>
#include <string>

#include "water.h"

namespace {
using namespace deepmd_test;

void compare_members(const deepmd::Result& first,
                     const deepmd::Result& second) {
  const auto a = first.get_output("force_mag");
  const auto b = second.get_output("force_mag");
  check(a.valid && b.valid, "Missing magnetic mask");
  check_shape(*a.valid, {1, 6});
  check_shape(*b.valid, {1, 6});
  const DP_View members[] = {a.values, b.values};
  const DP_Comparison comparison{"force_mag", members, 2,      a.valid,
                                 nullptr,     nullptr, nullptr};
  double deviation[6]{};
  uint8_t valid[6]{};
  const int64_t shape[] = {1, 6};
  const DP_Destination destination{
      {deviation, {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof deviation}},
      {valid, {cpu, DP_BOOL, 2, shape, nullptr, sizeof valid}},
      nullptr};
  check(
      dp_deviation(DP_ABI_VERSION, &comparison, &destination, nullptr) == DP_OK,
      "Magnetic force comparison failed");
  const auto* left = values(first, "force_mag", 18);
  const auto* right = values(second, "force_mag", 18);
  for (int i = 0; i < 6; ++i) {
    check(valid[i] == (i == 0 || i == 3) &&
              valid[i] == static_cast<const uint8_t*>(b.valid->data)[i],
          "Members disagree on the magnetic sites");
    if (valid[i]) {
      double norm = 0;
      for (int j = 3 * i; j < 3 * i + 3; ++j) {
        norm = std::hypot(norm, left[j] - right[j]);
      }
      check(norm > 1e-6 && std::abs(deviation[i] - 0.5 * norm) < 1e-10,
            "Invalid magnetic force deviation");
    }
  }
  const auto* left_virial = values(first, "atom_virial", 54);
  const auto* right_virial = values(second, "atom_virial", 54);
  check(!std::equal(left_virial, left_virial + 54, right_virial),
        "Indistinguishable model virials");
  double sum[9]{};
  for (int i = 0; i < 54; ++i) {
    sum[i % 9] += right_virial[i];
  }
  compare("virial", values(second, "virial", 9), sum, 9);
}

void check_prediction(const deepmd::Result& result,
                      const ExpectedRef& reference,
                      const std::string& section,
                      bool magnetic) {
  const auto verify = [&](const char* name, const char* key) {
    const auto expected = reference.get(section, key);
    compare(name, values(result, name, expected.size()), expected.data(),
            expected.size());
  };
  const auto sites = reference.get(section, "expected_e");
  const double sum = std::accumulate(sites.begin(), sites.end(), 0.);
  compare("energy", values(result, "energy", 1), &sum, 1);
  verify("atom_energy", "expected_e");
  verify("force", "expected_f");
  if (magnetic) {
    verify("force_mag", "expected_fm");
    check_shape(result.get_output("force_mag").values, {1, 6, 3});
  }
  verify("virial", "expected_tot_v");
  verify("atom_virial", "expected_atom_v");
}

// Insert a vacant slot before the second magnetic site. Its moment must
// neither contribute to the energy nor shift the magnetic response.
void vacant_spin(deepmd::Session& session,
                 DP_Call call,
                 WaterNeighbors list,
                 const deepmd::Result& compact) {
  const auto* positions =
      static_cast<const double*>(call.frames.positions->data);
  const auto* moments =
      static_cast<const double*>(call.frames.inputs[0].values.data);
  double xyz[21]{}, spin[21]{};
  std::copy_n(positions, 9, xyz);
  std::copy_n(positions + 9, 9, xyz + 12);
  std::copy_n(moments, 9, spin);
  spin[9] = 0.75;
  std::copy_n(moments + 9, 9, spin + 12);
  const int64_t types[] = {0, 1, 1, -1, 0, 1, 1};
  const int64_t shape[] = {1, 7, 3}, rows = 8;
  const int64_t offsets[] = {0, 5, 10, 15, 15, 20, 25, 30};
  for (auto& source : list.source) {
    if (source >= 3) {
      ++source;
    }
  }
  auto candidates = list.view();
  candidates.offsets = {offsets,
                        {cpu, DP_INT64, 1, &rows, nullptr, sizeof offsets}};
  const DP_View padded{xyz, {cpu, DP_FLOAT64, 3, shape, nullptr, sizeof xyz}};
  const DP_Input input{
      "spin",
      {spin, {cpu, DP_FLOAT64, 3, shape, nullptr, sizeof spin}},
      nullptr,
      nullptr};
  call.frames.positions = &padded;
  call.frames.atom_types = {
      types, {cpu, DP_INT64, 1, shape + 1, nullptr, sizeof types}};
  call.frames.inputs = &input;
  call.neighbors = &candidates;
  const auto verify = [&] {
    const auto result = session.evaluate(call);
    check_water_rows(result, compact, types, 0, 7, 7, true);
    compare("energy", values(result, "energy", 1), values(compact, "energy", 1),
            1);
    compare("virial", values(result, "virial", 9), values(compact, "virial", 9),
            9);
  };
  verify();
  std::reverse(list.source, list.source + 5);
  std::reverse(list.images, list.images + 5);
  verify();
}

void spin(const deepmd::Program& program,
          const deepmd::Program& other,
          const ExpectedRef& reference,
          int boundary) {
  deepmd::Session session(
      program, entry(program, boundary, DP_CANDIDATES).entry_id, cpu);
  auto call = water(boundary);
  WaterNeighbors list(boundary);
  const auto candidates = list.view();
  call.neighbors = &candidates;
  double moments[6][3] = {{0.13, 0.02, 0.03}, {}, {}, {0.14, 0.10, 0.12}};
  const int64_t shape[] = {1, 6, 3};
  DP_Input input{
      "spin",
      {moments, {cpu, DP_FLOAT64, 3, shape, nullptr, sizeof moments}},
      nullptr,
      nullptr};
  call.frames.inputs = &input;
  call.frames.input_count = 1;
  request_energy(call, true);
  input.values.layout.accessible_bytes--;
  reject(DP_INSUFFICIENT_CAPACITY, [&] { session.evaluate(call); });
  input.values.layout.accessible_bytes++;
  auto result = session.evaluate(call);

  deepmd::Session second(other, entry(other, boundary, DP_CANDIDATES).entry_id,
                         cpu);
  compare_members(result, second.evaluate(call));
  const auto section = boundary == DP_PERIODIC ? "pbc" : "nopbc";
  check_prediction(result, reference, section, true);
  vacant_spin(session, call, list, result);
  if (boundary == DP_PERIODIC) {
    // Move one magnetic site by two lattice periods and exchange the first
    // two cell vectors. The physical moment stays in Cartesian coordinates.
    deepmd::Session full(program, entry(program, boundary).entry_id, cpu);
    auto translated = call;
    double xyz[18];
    std::copy_n(static_cast<const double*>(call.frames.positions->data), 18,
                xyz);
    xyz[1] -= 26;
    const double cell[] = {0, 13, 0, 13, 0, 0, 0, 0, 13};
    const DP_View positions{xyz, call.frames.positions->layout};
    const DP_View lattice{cell, call.frames.cell->layout};
    translated.frames.positions = &positions;
    translated.frames.cell = &lattice;
    translated.neighbors = nullptr;
    check_prediction(full.evaluate(translated), reference, section, true);
  }
  const auto energy = [&](double mx) {
    moments[0][0] = mx;
    auto step = session.evaluate(call);
    return values(step, "energy", 1)[0];
  };
  for (const double step : {1e-5, 5e-6}) {
    const double minus = energy(0.13 - step);
    const double plus = energy(0.13 + step);
    const double expected = (minus - plus) / (2 * step);
    compare("force_mag", values(result, "force_mag", 18), &expected, 1, 1e-6);
  }
}

void filtered_spin(const std::string& path) {
  deepmd::Program program(path);
  deepmd::Session session(program,
                          entry(program, DP_OPEN, DP_CANDIDATES).entry_id, cpu);
  const int64_t type = -1, shape[] = {1, 3}, rows = 2, offsets[] = {0, 0},
                edges[] = {0, 3};
  const double zero[9]{};
  const DP_View position{zero,
                         {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof zero}};
  const DP_Input spin{"spin", position, nullptr, nullptr};
  const DP_Neighbors list{
      {offsets, {cpu, DP_INT64, 1, &rows, nullptr, sizeof offsets}},
      {nullptr, {cpu, DP_INT64, 1, edges, nullptr, 0}},
      {nullptr, {cpu, DP_INT64, 2, edges, nullptr, 0}},
      nullptr};
  auto call = water(DP_OPEN);
  call.frames.positions = &position;
  call.frames.atom_types = {&type,
                            {cpu, DP_INT64, 1, shape, nullptr, sizeof type}};
  call.neighbors = &list;
  request_energy(call, true);
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  call.frames.inputs = &spin;
  call.frames.input_count = 1;
  auto result = session.evaluate(call);
  compare("energy", values(result, "energy", 1), zero, 1);
  compare("virial", values(result, "virial", 9), zero, 9);
  for (auto name : {"force", "force_mag"}) {
    compare(name, values(result, name, 3), zero, 3);
    const auto* valid = result.get_output(name).valid;
    check(valid && !*static_cast<const uint8_t*>(valid->data),
          "Padding produced a valid force");
  }
}

struct PeriodicResponse {
  double energy;
  std::array<double, 18> force;
};

PeriodicResponse nickel_oxide(const std::string& stem,
                              bool magnetic,
                              bool conditioned = false) {
  PeriodicResponse periodic{};
  ExpectedRef reference;
  reference.load(stem + ".expected");
  deepmd::Program program(stem + ".pt2");
  const auto& info = program.describe();
  check(info.type_count == 2 && std::string(info.type_map[0]) == "Ni" &&
            std::string(info.type_map[1]) == "O" && !info.virtual_scale &&
            (magnetic
                 ? info.spin_scheme && std::string(info.spin_scheme) == "native"
                 : !info.spin_scheme),
        "Incorrect nickel oxide program");

  const auto xyz = reference.get("system", "coord");
  const auto types = reference.get<int64_t>("system", "atype");
  const auto box = reference.get("system", "box");
  const auto spin =
      magnetic ? reference.get("system", "spin") : std::vector<double>{};
  const int64_t atoms[] = {6, 3}, cell[] = {3, 3}, width = 2;
  const DP_View positions{
      xyz.data(),
      {cpu, DP_FLOAT64, 2, atoms, nullptr, xyz.size() * sizeof(double)}};
  const DP_View lattice{
      box.data(),
      {cpu, DP_FLOAT64, 2, cell, nullptr, box.size() * sizeof(double)}};
  const int64_t state[] = {1, 2};
  const DP_Input inputs[] = {
      {"spin",
       {spin.data(),
        {cpu, DP_FLOAT64, 2, atoms, nullptr, spin.size() * sizeof(double)}},
       nullptr,
       nullptr},
      {"charge_spin",
       {state, {cpu, DP_INT64, 1, &width, nullptr, sizeof state}},
       nullptr,
       nullptr}};
  for (const auto boundary : {DP_PERIODIC, DP_OPEN}) {
    deepmd::Session session(program, entry(program, boundary).entry_id, cpu);
    const uint8_t pbc[2][3] = {{0, 0, 0}, {1, 1, 1}};
    DP_Call call{};
    call.frames.positions = &positions;
    call.frames.atom_types = {
        types.data(),
        {cpu, DP_INT64, 1, atoms, nullptr, types.size() * sizeof(int64_t)}};
    call.frames.pbc = {pbc[boundary],
                       {cpu, DP_BOOL, 1, cell, nullptr, sizeof pbc[0]}};
    call.frames.cell = boundary == DP_PERIODIC ? &lattice : nullptr;
    call.frames.inputs = inputs;
    call.frames.input_count = magnetic;
    request_energy(call, magnetic);
    const std::string section = boundary == DP_PERIODIC ? "pbc" : "nopbc";
    auto result = session.evaluate(call);
    if (conditioned) {
      call.frames.input_count = 2;
      check_prediction(session.evaluate(call), reference, section + "_explicit",
                       true);
      call.frames.input_count = 1;
      check_prediction(session.evaluate(call), reference, section + "_default",
                       true);
    }
    if (boundary == DP_PERIODIC) {
      periodic.energy = *values(result, "energy", 1);
      std::copy_n(values(result, "force", 18), 18, periodic.force.begin());
    }
    check_prediction(result, reference,
                     conditioned ? section + "_default" : section, magnetic);
  }
  return periodic;
}

}  // namespace

int main(int, char** argv) {
  const auto prefix = std::string(argv[1]) + "/deeppot_dpa4_";
  filtered_spin(prefix + "spin_graph.pt2");
  nickel_oxide(prefix + "zbl_graph", false);
  const auto base = nickel_oxide(prefix + "spin_graph", true);
  const auto excluded = nickel_oxide(prefix + "spin_pairexcl", true);
  deepmd_test::check(std::abs(base.energy - excluded.energy) > 1e-6,
                     "Excluding Ni-O pairs did not change the energy");
  deepmd_test::check(
      !std::equal(base.force.begin(), base.force.end(), excluded.force.begin(),
                  [](double a, double b) { return std::abs(a - b) <= 1e-6; }),
      "Excluding Ni-O pairs did not change the force");
  nickel_oxide(prefix + "spin_zbl_graph", true);
  nickel_oxide(prefix + "spin_chgspin", true, true);
  const auto stem = std::string(argv[1]) + "/deeppot_dpa_spin";
  deepmd::Program program(stem + ".pt2");
  deepmd::Program other(stem + "_md1.pt2");
  const auto& info = program.describe();
  deepmd_test::check(
      info.type_count == 3 && std::string(info.type_map[0]) == "Ni" &&
          std::string(info.type_map[1]) == "O" &&
          std::string(info.type_map[2]) == "H" && info.spin_scheme &&
          std::string(info.spin_scheme) == "virtual" && info.virtual_scale &&
          info.virtual_scale[0] == 0.314 && info.virtual_scale[1] == 0. &&
          info.virtual_scale[2] == 0.,
      "Incorrect virtual spin declaration");
  deepmd_test::ExpectedRef reference;
  reference.load(stem + ".expected");
  for (const auto boundary : {DP_PERIODIC, DP_OPEN}) {
    spin(program, other, reference, boundary);
  }
}
