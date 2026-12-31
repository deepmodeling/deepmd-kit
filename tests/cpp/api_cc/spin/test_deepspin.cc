// SPDX-License-Identifier: LGPL-3.0-or-later
// DeepSpin inference for virtual-atom and native-spin models.
#include <gtest/gtest.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "DeepSpin.h"
#include "deeppot_multiframe_test_common.h"
#include "model_test_utils.h"
#include "spin_reference.h"

namespace {
using namespace deepmd_test;

enum class SpinModel { Virtual, Native, NativeZbl };

template <class T>
void check_zbl_response(const std::vector<T>& force,
                        const std::vector<T>& magnetic,
                        const std::vector<int>& types) {
  double max_force = 0.0;
  double max_magnetic = 0.0;
  for (std::size_t i = 0; i < force.size(); ++i) {
    max_force = std::max<double>(max_force, std::abs(force[i]));
    if (types[i / 3] == 0) {
      max_magnetic = std::max<double>(max_magnetic, std::abs(magnetic[i]));
    } else {
      EXPECT_EQ(magnetic[i], 0);
    }
  }
  EXPECT_GT(max_force, 1e-3);
  EXPECT_GT(max_magnetic, 1e-6);
}

template <typename T>
void check_periodic_images(deepmd::DeepSpin& dp,
                           const SpinFrame<T>& frame,
                           const SpinOutput<T>& first,
                           bool native) {
  using multiframe::join;
  const auto& [coord, spin, box, types] = frame;
  auto second = coord;
  auto moments = spin;
  auto cell = box;
  second[0] = native ? 1.25 : 12.75;
  second[1] = 2.5;
  moments[0] += 0.03;
  cell[3] = 1.5;
  SpinOutput<T> other;
  dp.compute(other.energy, other.force, other.magnetic, other.virial,
             other.sites, other.tensors, second, moments, types, cell);

  // An image translation and a change of basis handedness leave the
  // periodic system invariant, including in a tilted cell.
  for (int d = 0; d < 3; ++d) {
    second[d] -= 2 * cell[3 + d];
  }
  std::swap_ranges(cell.begin(), cell.begin() + 3, cell.begin() + 3);
  std::vector<double> energies;
  std::vector<T> f, fm, v, e, av;
  dp.compute(energies, f, fm, v, e, av, join(coord, second),
             join(spin, moments), types, join(box, cell));
  ASSERT_EQ(energies.size(), 2u);
  EXPECT_NEAR(energies[0], first.energy, epsilon<T>);
  EXPECT_NEAR(energies[1], other.energy, epsilon<T>);
  compare_field("force", f, join(first.force, other.force), {epsilon<T>});
  compare_field("magnetic force", fm, join(first.magnetic, other.magnetic),
                {epsilon<T>});
  compare_field("virial", v, join(first.virial, other.virial), {epsilon<T>});
  compare_field("atomic energy", e, join(first.sites, other.sites),
                {epsilon<T>});
  compare_field("atomic virial", av, join(first.tensors, other.tensors),
                {epsilon<T>});
}

// Reuse the external-list outputs after dropping the first atom. The
// standalone calculation on the retained cluster supplies every live row.
template <typename T>
void check_filtered_spin_rows(deepmd::DeepSpin& dp,
                              SpinFrame<T> frame,
                              const deepmd::InputNlist& list,
                              SpinOutput<T>& output) {
  auto& [coord, spin, box, types] = frame;
  spin.front() = std::numeric_limits<T>::quiet_NaN();
  EXPECT_THROW(dp.compute(output.energy, output.force, output.magnetic,
                          output.virial, coord, spin, types, box),
               deepmd::deepmd_exception);
  EXPECT_THROW(dp.compute(output.energy, output.force, output.magnetic,
                          output.virial, coord, spin, types, box, 0, list, 1),
               deepmd::deepmd_exception);
  types.front() = -1;
  dp.compute(output.energy, output.force, output.magnetic, output.virial,
             output.sites, output.tensors, coord, spin, types, box, 0, list, 1);
  SpinOutput<T> live;
  dp.compute(live.energy, live.force, live.magnetic, live.virial, live.sites,
             live.tensors, std::vector<T>(coord.begin() + 3, coord.end()),
             std::vector<T>(spin.begin() + 3, spin.end()),
             std::vector<int>(types.begin() + 1, types.end()), box);
  check_filtered_totals(output.energy, output.virial, live.energy, live.virial);
  check_removed_atom(output.force, live.force, 3);
  check_removed_atom(output.magnetic, live.magnetic, 3);
  check_removed_atom(output.sites, live.sites, 1);
  check_removed_atom(output.tensors, live.tensors, 9);
}

template <typename T>
void check_virtual_padding(deepmd::DeepSpin& dp,
                           SpinFrame<T> frame,
                           SpinOutput<T> live) {
  // A distinct moment in the vacant slot must not replace that of the
  // following magnetic atom when the real rows are compacted.
  auto& [xyz, spin, box, types] = frame;
  xyz.insert(xyz.begin() + 9, {8.1, 7.2, 6.3});
  spin.insert(spin.begin() + 9, {0.91, -0.73, 0.57});
  types.insert(types.begin() + 3, -1);
  NeighborRows rows(full_neighbors(types.size()));
  rows.jlist[3].clear();
  for (auto& row : rows.jlist) {
    row.erase(std::remove(row.begin(), row.end(), 3), row.end());
  }
  auto list = rows.view();
  SpinOutput<T> padded;
  dp.compute(padded.energy, padded.force, padded.magnetic, padded.virial, xyz,
             spin, types, box, 0, list, 0);
  live.force.insert(live.force.begin() + 9, 3, 0);
  live.magnetic.insert(live.magnetic.begin() + 9, 3, 0);
  constexpr double tol = std::is_same_v<T, double> ? 1e-10 : 1e-5;
  ASSERT_NO_FATAL_FAILURE(padded.check(live, {tol}));
  for (int i = 9; i < 12; ++i) {
    EXPECT_EQ(padded.force[i], 0);
    EXPECT_EQ(padded.magnetic[i], 0);
  }
}

template <typename T>
void check_truncation(deepmd::DeepSpin& dp,
                      const SpinFrame<T>& frame,
                      NeighborRows& rows,
                      const SpinOutput<T>& ref) {
  // An unshifted self candidate must not duplicate the real-virtual
  // partner pair, even when padding precedes the physical neighbors.
  for (std::size_t i = 0; i < rows.jlist.size(); ++i) {
    rows.jlist[i].push_back(static_cast<int>(i));
  }
  pad_shuffle_nlist(rows.jlist, 50);
  const auto evaluate = [&] {
    auto list = rows.view();
    SpinOutput<T> out;
    dp.compute(out.energy, out.force, out.magnetic, out.virial, frame.coord,
               frame.spin, frame.types, frame.box, 0, list, 0);
    return out;
  };
  evaluate().check(ref);

  // Truncating before sorting must change the prediction.
  for (auto& row : rows.jlist) {
    row.resize(1);
  }
  const auto out = evaluate();
  bool differs = std::abs(out.energy - ref.energy) > 1e-3;
  for (std::size_t i = 0; i < ref.force.size(); ++i) {
    differs |= std::abs(out.force.at(i) - ref.force[i]) > 1e-3;
    differs |= std::abs(out.magnetic.at(i) - ref.magnetic[i]) > 1e-3;
  }
  for (std::size_t i = 0; i < ref.virial.size(); ++i) {
    differs |= std::abs(out.virial.at(i) - ref.virial[i]) > 1e-3;
  }
  EXPECT_TRUE(differs);
}

template <typename T>
void check_spin(deepmd::DeepSpin& dp,
                const ExpectedRef& file,
                SpinModel model) {
  const bool native = model != SpinModel::Virtual;
  const bool zbl = model == SpinModel::NativeZbl;
  auto frame = native ? native_frame<T>(file) : virtual_frame<T>();
  SCOPED_TRACE((std::is_same_v<T, float> ? "float" : "double"));
  const Tolerance tolerance = zbl ? zbl_tolerance<T> : Tolerance{epsilon<T>};
  const auto check = [&](const SpinOutput<T>& ref, SpinOutput<T>& totals,
                         SpinOutput<T>& atomic, const auto&... list) {
    dp.compute(totals.energy, totals.force, totals.magnetic, totals.virial,
               frame.coord, frame.spin, frame.types, frame.box, list...);
    ASSERT_NO_FATAL_FAILURE(totals.check(ref, tolerance));
    dp.compute(atomic.energy, atomic.force, atomic.magnetic, atomic.virial,
               atomic.sites, atomic.tensors, frame.coord, frame.spin,
               frame.types, frame.box, list...);
    ASSERT_NO_FATAL_FAILURE(atomic.check(ref, tolerance));
    atomic.check_atomic(ref, tolerance);
  };
  {
    SCOPED_TRACE("periodic");
    SpinOutput<T> ref, totals, atomic;
    ASSERT_NO_FATAL_FAILURE(
        read_spin_reference(ref, file, "pbc", frame.types.size()));
    ASSERT_NO_FATAL_FAILURE(check(ref, totals, atomic));
    if (zbl) {
      check_zbl_response(totals.force, totals.magnetic, frame.types);
    } else {
      check_periodic_images(dp, frame, atomic, native);
    }
  }
  SCOPED_TRACE("isolated cluster");
  frame.box.clear();
  SpinOutput<T> ref, totals, atomic;
  ASSERT_NO_FATAL_FAILURE(
      read_spin_reference(ref, file, "nopbc", frame.types.size()));
  ASSERT_NO_FATAL_FAILURE(check(ref, totals, atomic));
  NeighborRows rows(full_neighbors(frame.types.size()));
  auto list = rows.view();
  SpinOutput<T> external, external_atomic;
  ASSERT_NO_FATAL_FAILURE(check(ref, external, external_atomic, 0, list, 0));
  if (!zbl) {
    check_filtered_spin_rows(dp, frame, list, external_atomic);
  }
  if (!native) {
    check_virtual_padding(dp, frame, external);
    check_truncation(dp, frame, rows, ref);
  }
}

void check_archive(const std::string& stem, SpinModel model) {
  const std::string path = DP_TEST_MODELS "/" + stem;
  deepmd::DeepSpin dp;
  dp.init(path + ".pt2");
  deepmd_test::ExpectedRef file;
  file.load(path + ".expected");
  const bool native = model != SpinModel::Virtual;
  EXPECT_EQ(dp.uses_native_spin_scheme(), native);
  const std::vector<double> scale =
      native ? std::vector<double>{} : std::vector<double>{0.314, 0., 0.};
  EXPECT_EQ(dp.virtual_scale(), scale);
  std::string type_map;
  dp.get_type_map(type_map);
  EXPECT_EQ(type_map, native ? "Ni O" : "Ni O H");
  const std::vector<bool> use_spin =
      native ? std::vector<bool>{true, false}
             : std::vector<bool>{true, false, false};
  EXPECT_EQ(dp.get_use_spin(), use_spin);
  check_spin<double>(dp, file, model);
  check_spin<float>(dp, file, model);
}

TEST(TestInferDeepSpinDpa, Inference) {
  check_archive("deeppot_dpa_spin", SpinModel::Virtual);
}

TEST(TestInferDeepSpinDpa, periodic_image_derivatives) {
  // Two Ni atoms interact across the periodic boundary. Atom 1 is excluded,
  // so the owner of image 3 moves from row 2 to row 1 in the selected input.
  using Values = std::vector<double>;
  const Values coord{0.25, 1,     1,     0.8, 0,     0, 11.25, 1.125,
                     1,    -0.75, 1.125, 1,   12.25, 1, 1};
  const Values box{12, 0, 0, 0, 12, 0, 0, 0, 12};
  const std::vector<int> types{0, -1, 0, 0, 0};
  std::vector<int> mapping{0, 1, 2, 2, 0};
  deepmd::NeighborListData rows;
  rows.ilist = {2, 0};
  rows.jlist = {{4, 1}, {1, 3}};
  deepmd::InputNlist list;
  rows.make_inlist(list);
  for (bool messages : {false, true}) {
    SCOPED_TRACE(messages);
    deepmd::DeepSpin dp(messages ? DP_TEST_MODELS "/deeppot_dpa3_spin.pt2"
                                 : DP_TEST_MODELS "/deeppot_dpa_spin.pt2");
    list.mapping = messages ? mapping.data() : nullptr;
    const Values params = messages ? Values{0.3, 99, 0.4} : Values{};
    const Values local = messages ? Values{0.3, 0.4} : Values{};
    for (int ago : {0, 1}) {
      SCOPED_TRACE(ago);
      const double x = 0.4 + 0.2 * ago;
      const Values spin{x,   -0.3, 0,   0,   0, 0,    -0.5, 0.2,
                        0.1, -0.5, 0.2, 0.1, x, -0.3, 0};
      double energy, reference;
      Values f, fm, v, e, av, ref_f, ref_fm, ref_v, ref_e, ref_av;
      dp.compute(energy, f, fm, v, e, av, coord, spin, types, box, 2, list, ago,
                 {}, params);
      dp.compute(reference, ref_f, ref_fm, ref_v, ref_e, ref_av,
                 Values{0.25, 1, 1, 11.25, 1.125, 1},
                 Values{x, -0.3, 0, -0.5, 0.2, 0.1}, {0, 0}, box, {}, local);
      check_filtered_totals(energy, v, reference, ref_v);
      ASSERT_EQ(e.size(), 5u);
      ASSERT_EQ(ref_e.size(), 2u);
      EXPECT_NEAR(e[0], ref_e[0], 1e-10);
      EXPECT_NEAR(e[2], ref_e[1], 1e-10);
      EXPECT_EQ(e[1], 0);
      EXPECT_EQ(e[3], 0);
      EXPECT_EQ(e[4], 0);
      const auto check_images = [&](const Values& values, const Values& ref,
                                    int width) {
        ASSERT_EQ(values.size(), 5 * width);
        ASSERT_EQ(ref.size(), 2 * width);
        EXPECT_TRUE(std::any_of(values.begin() + 3 * width, values.end(),
                                [](double v) { return std::abs(v) > 1e-12; }));
        for (int d = 0; d < width; ++d) {
          EXPECT_EQ(values[width + d], 0);
          EXPECT_NEAR(values[d] + values[4 * width + d], ref[d], 1e-10);
          EXPECT_NEAR(values[2 * width + d] + values[3 * width + d],
                      ref[width + d], 1e-10);
        }
      };
      check_images(f, ref_f, 3);
      check_images(fm, ref_fm, 3);
      check_images(av, ref_av, 9);
      if (messages && ago) {
        // A live species change preserves the row map but invalidates
        // the image's cached feature owner.
        auto changed = types;
        changed[3] = 1;
        EXPECT_THROW(dp.compute(energy, f, fm, v, coord, spin, changed, box, 2,
                                list, ago, {}, params),
                     deepmd::deepmd_exception);
        std::swap(mapping[0], mapping[2]);
        EXPECT_THROW(dp.compute(energy, f, fm, v, coord, spin, types, box, 2,
                                list, ago, {}, params),
                     deepmd::deepmd_exception);
      }
    }
  }
}

TEST(TestInferDeepSpinDpa4Graph, Inference) {
  check_archive("deeppot_dpa4_spin_graph", SpinModel::Native);
}

TEST(TestInferDeepSpinDpa4Graph, external_filtered_empty_entry_checks) {
  deepmd::DeepSpin dp(DP_TEST_MODELS "/deeppot_dpa4_spin_graph.pt2");
  const std::vector<int> types{-1};
  const std::vector<double> coord(3, 0.0), spin(3, 0.0), box;
  std::vector<double> energy, force, magnetic, virial;

  deepmd::InputNlist local_list;
  ASSERT_NO_THROW(dp.compute(energy, force, magnetic, virial, coord, spin,
                             types, box, 0, local_list, 0));
  EXPECT_EQ(energy, (std::vector<double>{0.0}));
  EXPECT_EQ(force, (std::vector<double>(3, 0.0)));
  EXPECT_EQ(magnetic, (std::vector<double>(3, 0.0)));
  EXPECT_EQ(virial, (std::vector<double>(9, 0.0)));
  EXPECT_THROW(dp.compute(energy, force, magnetic, virial, coord, spin, types,
                          box, 0, local_list, 0, {1.0}),
               deepmd::deepmd_exception);

  // A missing communicator is invalid. A null MPI communicator exercises
  // local validation only.
  deepmd::InputNlist missing_world;
  missing_world.nprocs = 2;
  EXPECT_THROW(dp.compute(energy, force, magnetic, virial, coord, spin, types,
                          box, 0, missing_world, 0),
               deepmd::deepmd_exception);

#ifdef USE_MPI
  MPI_Comm world = MPI_COMM_NULL;
#else
  std::int64_t world = 0;
#endif
  deepmd::InputNlist distributed_empty;
  distributed_empty.nprocs = 2;
  distributed_empty.world = &world;
  energy.assign(1, 1);
  force.assign(coord.size(), 1);
  magnetic.assign(spin.size(), 1);
  virial.assign(9, 1);
  ASSERT_NO_THROW(dp.compute(energy, force, magnetic, virial, coord, spin,
                             types, box, 0, distributed_empty, 0));
  EXPECT_EQ(energy, (std::vector<double>{0.0}));
  EXPECT_EQ(force, (std::vector<double>(3, 0.0)));
  EXPECT_EQ(magnetic, (std::vector<double>(3, 0.0)));
  EXPECT_EQ(virial, (std::vector<double>(9, 0.0)));

  const std::vector<double> bad_coord{std::numeric_limits<double>::quiet_NaN(),
                                      0.0, 0.0};
  expect_error(
      [&] {
        dp.compute(energy, force, magnetic, virial, bad_coord, spin, {0}, box,
                   0, distributed_empty, 0);
      },
      "Non-finite atom coordinates");
}

TEST(TestInferDeepSpinDpa4Zbl, Inference) {
  check_archive("deeppot_dpa4_spin_zbl_graph", SpinModel::NativeZbl);
}
}  // namespace
