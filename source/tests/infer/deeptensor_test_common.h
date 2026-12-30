// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "../../3rdparty/json.hpp"
#include "test_utils.h"

namespace deepmd_test {
namespace tensor {

inline const nlohmann::json& reference() {
  static const auto data = nlohmann::json::parse(
      std::ifstream("../../tests/reference/tensor/case.json"));
  return data;
}

template <typename T>
std::vector<T> values(const nlohmann::json& field) {
  if (!field.at(0).is_array()) {
    return field.get<std::vector<T>>();
  }
  std::vector<T> result;
  for (const auto& row : field) {
    const auto block = values<T>(row);
    result.insert(result.end(), block.begin(), block.end());
  }
  return result;
}

template <typename VALUETYPE>
void check(const std::vector<VALUETYPE>& actual, const std::string& name) {
  SCOPED_TRACE(name);
  const auto expected = values<double>(reference().at(name));
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], EPSILON) << "element " << i;
  }
}

template <typename T, class Model, class List, class Error>
void check_model(const std::string& task) {
  const auto& data = reference();
  const auto coord = values<T>(data.at("coord"));
  const auto types = values<int>(data.at("atype"));
  const auto box = values<T>(data.at("box"));
  const int owned = types.size();
  const int width = task == "dipole" ? 3 : 9;
  Model model("../../tests/infer/deeptensor_" + task + ".pt2");
  std::string names;
  model.get_type_map(names);
  EXPECT_EQ(names, "O H");
  EXPECT_EQ(model.cutoff(), 4.0);
  EXPECT_EQ(model.numb_types(), 2);
  EXPECT_EQ(model.output_dim(), width);
  EXPECT_EQ(model.sel_types(), (std::vector<int>{0, 1}));

  std::vector<T> atomic, global, force, virial, atom_virial;
  model.compute(atomic, coord, types, box);
  check(atomic, task);
  if (task == "dipole") {
    model.compute(global, force, virial, atomic, atom_virial, coord, types,
                  box);
    check(force, "force");
    check(virial, "virial");
    check(atom_virial, "atom_virial");
  } else {
    EXPECT_THROW(model.compute(global, force, virial, coord, types, box),
                 Error);
    model.compute(global, atomic, coord, types, box);
  }
  check(global, "global_" + task);
  check(atomic, task);

  // The reference resolves each periodic image individually, including
  // derivatives on excluded types with zero atomic tensor values.
  auto mapping = values<int>(data.at("mapping"));
  const auto shifts = values<int>(data.at("shifts"));
  const int total = mapping.size();
  std::vector<T> xyz(3 * total);
  std::vector<int> extended(total);
  for (int i = 0; i < total; ++i) {
    extended[i] = types[mapping[i]];
    for (int d = 0; d < 3; ++d) {
      xyz[3 * i + d] = coord[3 * mapping[i] + d];
      for (int j = 0; j < 3; ++j) {
        xyz[3 * i + d] += shifts[3 * i + j] * box[3 * j + d];
      }
    }
  }
  auto neighbors = data.at("nlist").get<std::vector<std::vector<int>>>();
  std::vector<int> centers(owned), counts(owned);
  std::vector<int*> rows(owned);
  List list(owned, centers.data(), counts.data(), rows.data());
  convert_nlist(list, neighbors);
  list.set_mapping(mapping.data());
  const int ghosts = total - owned;
  if (task == "dipole") {
    model.compute(global, force, virial, atomic, atom_virial, xyz, extended,
                  box, ghosts, list);
    check(force, "extended_force");
    check(virial, "virial");
    check(atom_virial, "extended_virial");
  } else {
    model.compute(global, atomic, xyz, extended, box, ghosts, list);
  }
  check(global, "global_" + task);
  ASSERT_EQ(atomic.size(), total * width);
  for (int i = owned * width; i < total * width; ++i) {
    EXPECT_EQ(atomic[i], 0);
  }
  atomic.resize(owned * width);
  check(atomic, task);
}
}  // namespace tensor
}  // namespace deepmd_test
