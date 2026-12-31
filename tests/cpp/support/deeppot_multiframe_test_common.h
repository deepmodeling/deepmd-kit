// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "deeppot_universal_test_common.h"
#include "model_test_utils.h"

namespace deepmd_test {
namespace multiframe {

template <typename T>
std::vector<T> join(std::vector<T> first, const std::vector<T>& second) {
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

template <typename T>
struct Results {
  std::vector<double> energy;
  std::vector<T> force, virial, atom_energy, atom_virial;

  void check(const DeepPotRef& first,
             const DeepPotRef& second,
             bool atomic) const {
    const auto atoms = first.atomic_energy.size();
    ASSERT_NO_FATAL_FAILURE(universal::check_reference_size(first, atoms));
    ASSERT_NO_FATAL_FAILURE(universal::check_reference_size(second, atoms));
    const Tolerance tol{epsilon<T>};
    compare_field(
        "energy", energy,
        std::vector<double>{total_energy(first), total_energy(second)}, tol);
    compare_field("force", force, join(first.force, second.force), tol);
    compare_field("virial", virial,
                  join(total_virial(first), total_virial(second)), tol);
    if (atomic) {
      compare_field("atomic energy", atom_energy,
                    join(first.atomic_energy, second.atomic_energy), tol);
      compare_field("atomic virial", atom_virial,
                    join(first.atomic_virial, second.atomic_virial), tol);
    }
  }
};

template <typename T, typename State, typename Error, typename Model>
void check_conditions(Model& dp, const ExpectedRef& file) {
  const universal::Frame<T> frame;
  const auto xyz = join(frame.coord, frame.coord);
  const auto box = join(frame.box, frame.box);
  const auto first = universal::read_reference(file, "explicit");
  const auto second = universal::read_reference(file, "default");
  Results<T> out;
  dp.compute(out.energy, out.force, out.virial, xyz, frame.types, box, {}, {},
             std::vector<State>{1, 2});
  out.check(first, first, false);
  dp.compute(out.energy, out.force, out.virial, out.atom_energy,
             out.atom_virial, xyz, frame.types, box, {}, {},
             std::vector<State>{1, 2, 0, 1});
  out.check(first, second, true);
  dp.compute(out.energy, out.force, out.virial, xyz, frame.types, box);
  out.check(second, second, false);
  EXPECT_THROW(
      dp.compute(out.energy, out.force, out.virial, frame.coord, frame.types,
                 frame.box, {}, {}, std::vector<State>{1, 2, 3}),
      Error);
}

// The first frame uses the independent model reference. Keeping the geometry
// fixed isolates the two parameter strides in the single-frame comparison.
template <typename T>
struct ParameterBatch {
  std::vector<T> fparam = universal::cast_values<T>(fparam_value());
  std::vector<T> aparam = universal::cast_values<T>(aparam_value());
  DeepPotRef first, second;

  template <typename Model>
  ParameterBatch(Model& dp,
                 const DeepPotRef& ref,
                 bool shared_fparam,
                 bool shared_aparam)
      : first(ref), second(ref) {
    if (shared_fparam && shared_aparam) {
      return;
    }
    const std::vector<double> frame =
        shared_fparam ? fparam_value() : std::vector<double>{0.5};
    const std::vector<double> sites =
        shared_aparam ? aparam_value()
                      : std::vector<double>{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    if (!shared_fparam) {
      fparam.insert(fparam.end(), frame.begin(), frame.end());
    }
    if (!shared_aparam) {
      aparam.insert(aparam.end(), sites.begin(), sites.end());
    }
    double energy;
    std::vector<double> virial;
    dp.compute(energy, second.force, virial, second.atomic_energy,
               second.atomic_virial, deeppot_coord(), fparam_aparam_atype(),
               deeppot_box(), frame, sites);
    EXPECT_GT(std::abs(energy - total_energy(first)), 1e-4);
  }
};

template <typename T, typename Model>
void check_standalone(Model& dp, const ParameterBatch<T>& batch) {
  const auto xyz = universal::cast_values<T>(deeppot_coord());
  const auto cell = universal::cast_values<T>(deeppot_box());
  const auto coord = join(xyz, xyz);
  const auto box = join(cell, cell);
  const auto& types = fparam_aparam_atype();
  Results<T> totals, atomic;
  dp.compute(totals.energy, totals.force, totals.virial, coord, types, box,
             batch.fparam, batch.aparam);
  totals.check(batch.first, batch.second, false);
  dp.compute(atomic.energy, atomic.force, atomic.virial, atomic.atom_energy,
             atomic.atom_virial, coord, types, box, batch.fparam, batch.aparam);
  atomic.check(batch.first, batch.second, true);
}

template <typename T, typename Error, typename Model>
void check_parameters(Model& dp) {
  using universal::cast_values;
  const auto ref = universal::fparam_reference();
  for (bool share_frame : {false, true}) {
    SCOPED_TRACE(share_frame ? "shared fparam" : "per-frame fparam");
    for (bool share_sites : {false, true}) {
      SCOPED_TRACE(share_sites ? "shared aparam" : "per-frame aparam");
      const ParameterBatch<T> batch(dp, ref, share_frame, share_sites);
      check_standalone(dp, batch);
    }
  }

  const auto coord = cast_values<T>(deeppot_coord());
  const auto box = cast_values<T>(deeppot_box());
  const auto fparam = cast_values<T>(fparam_value());
  const auto aparam = cast_values<T>(aparam_value());
  auto invalid = join(aparam, aparam);
  invalid.push_back(0);
  Results<T> out;
  EXPECT_THROW(dp.compute(out.energy, out.force, out.virial, join(coord, coord),
                          fparam_aparam_atype(), join(box, box),
                          join(fparam, fparam), invalid),
               Error);
  invalid.assign(aparam.begin(), aparam.end() - 1);
  EXPECT_THROW(
      dp.compute(out.energy, out.force, out.virial, join(coord, coord),
                 fparam_aparam_atype(), join(box, box), fparam, invalid),
      Error);
}

// Build both frames from the same physical system. Indices refer to atoms
// in the independent SE-A reference, and -1 denotes an unoccupied slot.
template <typename T, typename Model>
void check_mixed_types(Model& dp, bool padded) {
  const auto& ref = sea_deeppot_ref();
  ASSERT_NO_FATAL_FAILURE(
      universal::check_reference_size(ref, deeppot_atype().size()));
  const std::vector<int> order =
      padded ? std::vector<int>{0,  1,  2,  3, 4, 5, -1, -1, -1,
                                -1, -1, -1, 0, 1, 2, 3,  4,  5}
             : std::vector<int>{0, 1, 2, 3, 4, 5, 1, 2, 0, 4, 5, 3};
  std::vector<T> coord;
  std::vector<int> types;
  DeepPotRef frames[2];
  for (std::size_t i = 0; i < order.size(); ++i) {
    const int atom = order[i];
    auto& frame = frames[i / (order.size() / 2)];
    types.push_back(atom < 0 ? -1 : deeppot_atype()[atom]);
    frame.atomic_energy.push_back(atom < 0 ? 0 : ref.atomic_energy[atom]);
    for (int j = 0; j < 3; ++j) {
      coord.push_back(atom < 0 ? 0 : deeppot_coord()[atom * 3 + j]);
      frame.force.push_back(atom < 0 ? 0 : ref.force[atom * 3 + j]);
    }
    for (int j = 0; j < 9; ++j) {
      frame.atomic_virial.push_back(atom < 0 ? 0
                                             : ref.atomic_virial[atom * 9 + j]);
    }
  }
  const auto cell = universal::cast_values<T>(deeppot_box());
  const auto box = join(cell, cell);
  Results<T> out;
  dp.compute_mixed_type(out.energy, out.force, out.virial, 2, coord, types,
                        box);
  out.check(frames[0], frames[1], false);
  out = {};
  dp.compute_mixed_type(out.energy, out.force, out.virial, out.atom_energy,
                        out.atom_virial, 2, coord, types, box);
  out.check(frames[0], frames[1], true);
}

template <typename T, typename Model>
void check_frames(Model& dp) {
  const auto xyz = universal::cast_values<T>(deeppot_coord());
  auto second = deeppot_coord();
  second[3] -= 0.8;
  const auto coord = join(xyz, universal::cast_values<T>(second));
  auto cell = deeppot_box();
  for (bool periodic : {true, false}) {
    SCOPED_TRACE(periodic ? "periodic" : "nonperiodic");
    const auto& ref = periodic ? sea_deeppot_ref() : sea_deeppot_no_pbc_ref();
    DeepPotRef other;
    double energy;
    std::vector<double> virial;
    auto second_cell = cell;
    if (periodic) {
      second_cell[0] += 0.25;
    }
    dp.compute(energy, other.force, virial, other.atomic_energy,
               other.atomic_virial, second, deeppot_atype(), second_cell);
    if (periodic) {
      double same_cell;
      std::vector<double> force;
      dp.compute(same_cell, force, virial, second, deeppot_atype(), cell);
      ASSERT_GT(std::abs(energy - same_cell), 2 * epsilon<T>);
    }
    ASSERT_GT(std::abs(energy - total_energy(ref)), 2 * epsilon<T>);

    const auto box = universal::cast_values<T>(join(cell, second_cell));
    Results<T> totals, atomic;
    dp.compute(totals.energy, totals.force, totals.virial, coord,
               deeppot_atype(), box);
    totals.check(ref, other, false);
    dp.compute(atomic.energy, atomic.force, atomic.virial, atomic.atom_energy,
               atomic.atom_virial, coord, deeppot_atype(), box);
    atomic.check(ref, other, true);
    cell.clear();
  }
  for (bool padded : {false, true}) {
    SCOPED_TRACE(padded ? "virtual atoms" : "permuted atoms");
    check_mixed_types<T>(dp, padded);
  }
}

}  // namespace multiframe
}  // namespace deepmd_test
