// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <numeric>
#include <string>

#include "water.h"

namespace {
using namespace deepmd_test;

void below_limit(const deepmd::Program& program, const ExpectedRef& reference) {
  deepmd::Session session(
      program, entry(program, DP_PERIODIC, DP_CANDIDATES).entry_id, cpu);
  auto call = water(DP_PERIODIC);
  WaterNeighbors list(DP_PERIODIC);
  auto candidates = list.view();
  call.neighbors = &candidates;
  auto result = session.evaluate(call);
  for (auto name : {"energy", "force", "virial"}) {
    const auto expected = reference.get("pbc", name);
    compare(name, values(result, name, expected.size()), expected.data(),
            expected.size());
  }
}

void last_slot(const deepmd::Program& full, const deepmd::Program& bounded) {
  // A nearby H and 29 O atoms occupy all 30 nearest slots. Removing H
  // from the selected pairs leaves a vacancy. Making it padding instead
  // lets two equidistant O atoms compete for the last slot. Their distinct
  // directions are observable because the remaining neighbors break the
  // rotational symmetry.
  constexpr int64_t n = 33, edges = n * (n - 1);
  double xyz[n][3]{};
  int64_t types[n]{}, ids[n];
  std::iota(ids, ids + n, 0);
  types[1] = 1;
  xyz[1][0] = 0.5;
  for (int i = 2; i <= 30; ++i) {
    xyz[i][0] = 1 + i / 20.;
  }
  xyz[31][0] = -3;
  xyz[32][1] = 3;
  int64_t offsets[n + 1]{}, sources[edges], shifts[edges][3]{};
  int edge = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = n - 1; j >= 0; --j) {
      if (j != i) {
        sources[edge++] = j;
      }
    }
    offsets[i + 1] = edge;
  }
  const int64_t slots[] = {n, 3}, records[] = {edges, 3};
  int64_t rows = n + 1, id_count = n;
  const DP_View positions{xyz,
                          {cpu, DP_FLOAT64, 2, slots, nullptr, sizeof xyz}};
  const DP_View stable{ids, {cpu, DP_INT64, 1, &id_count, nullptr, sizeof ids}};
  DP_Neighbors list{
      {offsets, {cpu, DP_INT64, 1, &rows, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, records, nullptr, sizeof sources}},
      {shifts, {cpu, DP_INT64, 2, records, nullptr, sizeof shifts}},
      &stable};
  auto call = water(DP_OPEN);
  call.frames.positions = &positions;
  call.frames.atom_types = {types,
                            {cpu, DP_INT64, 1, slots, nullptr, sizeof types}};
  call.output_count = 1;
  deepmd::Session reference(full, entry(full, DP_OPEN).entry_id, cpu);
  deepmd::Session session(bounded,
                          entry(bounded, DP_OPEN, DP_CANDIDATES).entry_id, cpu);
  const auto center = [&](deepmd::Session& model) {
    return values(model.evaluate(call), "atom_energy", n)[0];
  };
  const auto without = [&](int slot) {
    types[slot] = -1;
    const auto value = center(reference);
    types[slot] = 0;
    return value;
  };
  const double first = without(32), second = without(31);
  types[31] = types[32] = -1;
  const double vacant = center(reference);
  types[31] = types[32] = 0;
  check(std::abs(first - second) > 1e-9 && std::abs(first - vacant) > 1e-9 &&
            std::abs(second - vacant) > 1e-9,
        "Indistinguishable selection controls");
  deepmd::Session standalone(bounded, entry(bounded, DP_OPEN).entry_id, cpu);
  const double built = center(standalone);
  compare("atom_energy", &built, &vacant, 1);
  call.neighbors = &list;
  rows = n;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  rows = n + 1;
  id_count = n - 1;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  id_count = n;
  types[1] = 2;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  types[1] = 1;
  const auto expect = [&](double expected) {
    const double actual = center(session);
    compare("atom_energy", &actual, &expected, 1);
  };
  expect(vacant);
  types[1] = -1;
  expect(first);
  std::swap(ids[31], ids[32]);
  expect(second);
  xyz[31][0] = -2.75;
  call.neighbors = nullptr;
  const double closer = without(32);
  call.neighbors = &list;
  expect(closer);
}
}  // namespace

int main(int, char** argv) {
  const std::string stem = std::string(argv[1]) + "/deeppot_dpa1_pairexcl_";
  deepmd_test::ExpectedRef reference;
  reference.load(stem + "graph.expected");
  deepmd::Program graph(stem + "graph.pt2");
  deepmd::Program bounded(stem + "bounded.pt2");
  below_limit(graph, reference);
  below_limit(bounded, reference);
  last_slot(graph, bounded);
}
