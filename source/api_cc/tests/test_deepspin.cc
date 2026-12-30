// SPDX-License-Identifier: LGPL-3.0-or-later
// DeepSpin inference for virtual-atom and native-spin models.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "DeepSpin.h"
#include "expected_ref.h"
#include "model_test_utils.h"
#include "neighbor_list.h"

namespace {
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

template <class T>
void check_spin(deepmd::DeepSpin& dp,
                const deepmd_test::ExpectedRef& file,
                SpinModel model,
                bool periodic) {
  const bool native = model != SpinModel::Virtual;
  const bool zbl = model == SpinModel::NativeZbl;
  const std::string section = periodic ? "pbc" : "nopbc";
  SCOPED_TRACE(section);
  SCOPED_TRACE((std::is_same<T, float>::value ? "float" : "double"));

  std::vector<T> coord, spin, box;
  std::vector<int> types;
  if (native) {
    coord = {1.0, 1.0, 1.0, 3.2, 1.4, 1.1, 1.3, 1.8, 1.0,
             0.4, 1.2, 1.6, 3.6, 2.0, 1.3, 3.4, 0.7, 1.7};
    if (zbl) {
      // A 0.9 A Ni-Ni pair activates both the analytical and spin terms.
      coord[3] = 1.9;
      coord[4] = coord[5] = 1.0;
    }
    spin = {0.11, 0.05,  -0.02, -0.07, 0.09, 0.03,  0.02,  -0.06, 0.08,
            0.01, -0.01, 0.02,  -0.02, 0.03, -0.01, 0.015, 0.02,  -0.03};
    types = {0, 0, 0, 1, 1, 1};
    box = {6., 0., 0., 0., 6., 0., 0., 0., 6.};
  } else {
    coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74, 0.25, 3.32, 1.68,
             3.36,  3.00, 1.81, 3.51,  2.51, 2.60, 4.27, 3.22, 1.56};
    spin = {0.13, 0.02, 0.03, 0., 0., 0., 0., 0., 0.,
            0.14, 0.10, 0.12, 0., 0., 0., 0., 0., 0.};
    types = {0, 1, 1, 0, 1, 1};
    box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
  }
  if (!periodic) {
    box.clear();
  }

  const auto sites = file.get<T>(section, "expected_e");
  const auto forces = file.get<T>(section, "expected_f");
  const auto magnetic = file.get<T>(section, "expected_fm");
  const auto virial = file.get<T>(section, "expected_tot_v");
  const auto tensors = file.get<T>(section, "expected_atom_v");
  ASSERT_EQ(sites.size(), types.size());
  ASSERT_EQ(forces.size(), coord.size());
  ASSERT_EQ(magnetic.size(), spin.size());
  ASSERT_EQ(virial.size(), 9u);
  ASSERT_EQ(tensors.size(), types.size() * 9);
  const double total = std::accumulate(sites.begin(), sites.end(), 0.0);
  // A single float ULP of the ZBL force at this distance exceeds 1e-4.
  const auto tolerance = [zbl](double expected) {
    if (std::is_same<T, double>::value) {
      return 1e-10;
    }
    return zbl ? 1e-4 + 5e-7 * std::abs(expected) : 1e-4;
  };
  const auto compare = [&](const std::vector<T>& actual,
                           const std::vector<T>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      EXPECT_LT(std::abs(actual[i] - expected[i]), tolerance(expected[i]))
          << "index " << i;
    }
  };

  const auto check = [&](double energy, const std::vector<T>& f,
                         const std::vector<T>& fm, const std::vector<T>& v) {
    EXPECT_LT(std::abs(energy - total), tolerance(total));
    compare(f, forces);
    compare(fm, magnetic);
    compare(v, virial);
  };

  {
    SCOPED_TRACE("standalone");
    double energy;
    std::vector<T> f, fm, v;
    dp.compute(energy, f, fm, v, coord, spin, types, box);
    ASSERT_NO_FATAL_FAILURE(check(energy, f, fm, v));
    if (zbl && periodic) {
      check_zbl_response(f, fm, types);
    }
  }
  {
    SCOPED_TRACE("standalone atomic");
    double energy;
    std::vector<T> f, fm, v, e, av;
    dp.compute(energy, f, fm, v, e, av, coord, spin, types, box);
    check(energy, f, fm, v);
    compare(e, sites);
    compare(av, tensors);

    if (periodic && !zbl) {
      SCOPED_TRACE("two cells with distinct spins and equivalent images");
      auto second = coord;
      auto moments = spin;
      auto cell = box;
      second[0] = native ? 1.25 : 12.75;
      second[1] = 2.5;
      moments[0] += 0.03;
      cell[3] = 1.5;
      double other;
      std::vector<T> f2, fm2, v2, e2, av2;
      dp.compute(other, f2, fm2, v2, e2, av2, second, moments, types, cell);

      // An image translation and a change of basis handedness leave the
      // periodic system invariant, including in a tilted cell.
      for (int d = 0; d < 3; ++d) {
        second[d] -= 2 * cell[3 + d];
      }
      std::swap_ranges(cell.begin(), cell.begin() + 3, cell.begin() + 3);
      const auto join = [](std::vector<T> a, const std::vector<T>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
      };
      std::vector<double> energies;
      std::vector<T> bf, bfm, bv, be, bav;
      dp.compute(energies, bf, bfm, bv, be, bav, join(coord, second),
                 join(spin, moments), types, join(box, cell));
      ASSERT_EQ(energies.size(), 2u);
      EXPECT_NEAR(energies[0], energy, tolerance(energy));
      EXPECT_NEAR(energies[1], other, tolerance(other));
      compare(bf, join(f, f2));
      compare(bfm, join(fm, fm2));
      compare(bv, join(v, v2));
      compare(be, join(e, e2));
      compare(bav, join(av, av2));
    }
  }

  // The external list represents a cluster without periodic images.
  if (periodic) {
    return;
  }
  std::vector<std::vector<int>> rows = {{1, 2, 3, 4, 5}, {0, 2, 3, 4, 5},
                                        {0, 1, 3, 4, 5}, {0, 1, 2, 4, 5},
                                        {0, 1, 2, 3, 5}, {0, 1, 2, 3, 4}};
  std::vector<int> ilist(types.size()), counts(types.size());
  std::vector<int*> neighbors(types.size());
  deepmd::InputNlist list(types.size(), ilist.data(), counts.data(),
                          neighbors.data());
  convert_nlist(list, rows);
  {
    SCOPED_TRACE("external list");
    double energy;
    std::vector<T> f, fm, v;
    dp.compute(energy, f, fm, v, coord, spin, types, box, 0, list, 0);
    check(energy, f, fm, v);
    if (!native) {
      // A null atom between two active sites exercises spin compaction. Its
      // distinct spin cannot replace that of the next magnetic atom.
      auto xyz = coord;
      auto moments = spin;
      auto padded_types = types;
      xyz.insert(xyz.begin() + 9, {8.1, 7.2, 6.3});
      moments.insert(moments.begin() + 9, {0.91, -0.73, 0.57});
      padded_types.insert(padded_types.begin() + 3, -1);
      std::vector<std::vector<int>> padded_rows = {
          {1, 2, 4, 5, 6}, {0, 2, 4, 5, 6}, {0, 1, 4, 5, 6}, {},
          {0, 1, 2, 5, 6}, {0, 1, 2, 4, 6}, {0, 1, 2, 4, 5}};
      int centers[7], sizes[7];
      int* first[7];
      deepmd::InputNlist padded(7, centers, sizes, first);
      convert_nlist(padded, padded_rows);
      double padded_energy;
      std::vector<T> pf, pm, pv;
      dp.compute(padded_energy, pf, pm, pv, xyz, moments, padded_types, box, 0,
                 padded, 0);
      f.insert(f.begin() + 9, 3, 0);
      fm.insert(fm.begin() + 9, 3, 0);
      const auto tol = std::is_same<T, double>::value ? 1e-10 : 1e-5;
      EXPECT_NEAR(padded_energy, energy, tol);
      ASSERT_EQ(pf.size(), f.size());
      ASSERT_EQ(pm.size(), fm.size());
      ASSERT_EQ(pv.size(), v.size());
      for (std::size_t i = 0; i < pf.size(); ++i) {
        EXPECT_NEAR(pf[i], f[i], tol);
        EXPECT_NEAR(pm[i], fm[i], tol);
      }
      for (std::size_t i = 9; i < 12; ++i) {
        EXPECT_EQ(pf[i], 0);
        EXPECT_EQ(pm[i], 0);
      }
      for (std::size_t i = 0; i < pv.size(); ++i) {
        EXPECT_NEAR(pv[i], v[i], tol);
      }
    }
  }
  {
    SCOPED_TRACE("external list atomic");
    double energy;
    std::vector<T> f, fm, v, e, av;
    dp.compute(energy, f, fm, v, e, av, coord, spin, types, box, 0, list, 0);
    check(energy, f, fm, v);
    compare(e, sites);
    compare(av, tensors);
    if (!zbl) {
      check_filtered_spin_rows(dp, coord, spin, types, list, f, fm, e, av);
    }
  }
  if (native) {
    return;
  }

  // An unshifted self candidate must not duplicate the real-virtual
  // partner pair, even when padding precedes the physical neighbors.
  for (std::size_t i = 0; i < rows.size(); ++i) {
    rows[i].push_back(static_cast<int>(i));
  }
  std::vector<std::vector<int>> padded;
  _pad_shuffle_nlist(padded, rows, 50);
  convert_nlist(list, padded);
  double energy;
  std::vector<T> f, fm, v;
  dp.compute(energy, f, fm, v, coord, spin, types, box, 0, list, 0);
  check(energy, f, fm, v);

  // Truncating before sorting must have a measurable effect on this fixture.
  for (auto& row : padded) {
    row.resize(1);
  }
  convert_nlist(list, padded);
  dp.compute(energy, f, fm, v, coord, spin, types, box, 0, list, 0);
  bool differs = std::abs(energy - total) > 1e-3;
  for (std::size_t i = 0; i < forces.size(); ++i) {
    differs |= std::abs(f.at(i) - forces[i]) > 1e-3;
    differs |= std::abs(fm.at(i) - magnetic[i]) > 1e-3;
  }
  for (std::size_t i = 0; i < virial.size(); ++i) {
    differs |= std::abs(v.at(i) - virial[i]) > 1e-3;
  }
  EXPECT_TRUE(differs);
}

void check_archive(const std::string& stem, SpinModel model) {
  const std::string path = "../../tests/infer/" + stem;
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
  for (bool periodic : {true, false}) {
    check_spin<double>(dp, file, model, periodic);
    check_spin<float>(dp, file, model, periodic);
  }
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
    deepmd::DeepSpin dp(messages ? "../../tests/infer/deeppot_dpa3_spin.pt2"
                                 : "../../tests/infer/deeppot_dpa_spin.pt2");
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
    }
  }
}

TEST(TestInferDeepSpinDpa4Graph, Inference) {
  check_archive("deeppot_dpa4_spin_graph", SpinModel::Native);
}

TEST(TestInferDeepSpinDpa4Zbl, Inference) {
  check_archive("deeppot_dpa4_spin_zbl_graph", SpinModel::NativeZbl);
}
}  // namespace
