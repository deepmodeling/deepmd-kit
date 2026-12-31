// SPDX-License-Identifier: LGPL-3.0-or-later
// gen_dpa4c_long_range.py provides latent-charge models for finite clusters
// and periodic systems. The graph program reads the pair list or cell mesh.
// The compressed canonical program reads coordinates and the cell.
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "DeepPot.h"
#include "graph/long_range.h"
#include "long_range_fixture.h"
#include "model_test_utils.h"

namespace {
using namespace deepmd_test;
using namespace deepmd_test::long_range;
using universal::read_reference;

// An isolated cluster has no ghost rows. Keep the radius test separate
// from the complete adjacency used by the spin fixtures.
template <typename T, typename... Condition>
void check_external(deepmd::DeepPot& model,
                    const DeepPotRef& ref,
                    double tol,
                    const Condition&... condition) {
  const universal::Frame<T> frame;
  NeighborRows rows(nopbc_nlist(frame.coord, model.cutoff()));
  auto list = rows.view();
  double energy;
  std::vector<T> force, virial;
  model.compute(energy, force, virial, frame.coord, frame.types, {}, 0, list, 0,
                condition...);
  universal::expect_reference(energy, force, virial, ref, tol);
}

template <typename T>
void check_explicit(deepmd::DeepPot& model, const DeepPotRef& ref) {
  universal::Frame<T> frame;
  frame.box.clear();
  const std::vector<double> state{1., 2.};
  frame.check(model, ref, tolerance<T>, false, state);
  const std::vector<T> empty;
  check_external<T>(model, ref, tolerance<T>, empty, empty, state);
}

template <typename T>
void check_cluster_model(deepmd::DeepPot& model, const ExpectedRef& file) {
  check_cluster<T>(model, read_reference(file, "default"));
  check_explicit<T>(model, read_reference(file, "explicit"));
  const universal::Frame<T> frame;
  double energy;
  std::vector<T> force, virial;
  EXPECT_THROW(
      model.compute(energy, force, virial, frame.coord, frame.types, frame.box),
      deepmd::deepmd_exception);
}

TEST(TestInferDeepPotDpa4cLongRange, isolated_cluster) {
  deepmd::DeepPot model(kModelPath);
  ASSERT_TRUE(model.has_long_range());
  EXPECT_EQ(model.dim_chg_spin(), 2);
  ExpectedRef file;
  file.load(kRefPath);
  check_cluster_model<double>(model, file);
  check_cluster_model<float>(model, file);
  const universal::Frame<double> frame;
  const int atoms = static_cast<int>(frame.types.size());
  const auto rows = nopbc_nlist(frame.coord, model.cutoff());
  std::vector<int> sources, destinations;
  for (int center = 0; center < atoms; ++center) {
    sources.insert(sources.end(), rows[center].begin(), rows[center].end());
    destinations.insert(destinations.end(), rows[center].size(), center);
  }
  const bool gpu = model.supports_device_edge_inference();
  const auto device = gpu ? torch::kCUDA : torch::kCPU;
  const auto coord =
      torch::tensor(frame.coord, torch::kDouble).view({atoms, 3}).to(device);
  const auto types = torch::tensor(frame.types, torch::kInt).to(device);
  const auto edges = torch::stack({torch::tensor(sources, torch::kInt),
                                   torch::tensor(destinations, torch::kInt)})
                         .to(device);
  const auto vectors =
      coord.index_select(0, edges[0]) - coord.index_select(0, edges[1]);
  auto energy = torch::empty({atoms}, coord.options());
  auto force = torch::empty_like(coord);
  const auto run = [&](const double* positions) {
    model.compute_edges_gpu(energy.data_ptr<double>(), force.data_ptr<double>(),
                            nullptr, positions, types.data_ptr<int>(),
                            edges.data_ptr<int>(), vectors.data_ptr<double>(),
                            atoms, edges.size(1));
  };
  expect_error([&] { run(nullptr); }, "d_coord");
  if (!gpu) {
    expect_error([&] { run(coord.data_ptr<double>()); }, "CUDA device");
    return;
  }
  run(coord.data_ptr<double>());
  const auto ref = read_reference(file, "default");
  EXPECT_TRUE(torch::allclose(energy.cpu(),
                              torch::tensor(ref.atomic_energy, torch::kDouble),
                              0., tolerance<double>));
  EXPECT_TRUE(torch::allclose(force.cpu().flatten(),
                              torch::tensor(ref.force, torch::kDouble), 0.,
                              tolerance<double>));
}

// The finite DPA4 graph exercises message passing without a mesh archive.
TEST(TestInferDeepPotDpa4cLongRange, dpa4_graph_lower) {
  deepmd::DeepPot model(DP_TEST_MODELS "/deeppot_dpa4_long_range.pt2");
  ASSERT_TRUE(model.has_long_range());
  ASSERT_FALSE(model.uses_canonical_graph_inference());
  ExpectedRef file;
  file.load(DP_TEST_MODELS "/deeppot_dpa4_long_range.expected");
  const auto ref = read_reference(file, "explicit");
  check_explicit<double>(model, ref);
  check_explicit<float>(model, ref);
}

TEST(TestInferDeepPotDpa4cLongRangeCompressed,
     set_charge_spin_follows_the_state) {
#ifndef DEEPMD_TORCH_HAS_CUDA
  GTEST_SKIP() << "Compressed DPA4C requires CUDA operators";
#endif
  deepmd::DeepPot model(kCompressedModelPath);
  ASSERT_TRUE(model.has_long_range());
  ExpectedRef file;
  file.load(kCompressedRefPath);
  // The compressed program stores the state in its descriptor tables and
  // charge constraint. Both must follow the round trip.
  const auto check = [&](const char* section) {
    SCOPED_TRACE(section);
    const auto ref = read_reference(file, section);
    check_external<double>(model, ref, 1e-4);
    check_external<float>(model, ref, 1e-4);
  };
  check("default");
  model.set_charge_spin({1., 2.});
  check("explicit");
  model.set_charge_spin({0., 1.});
  check("default");
}

// Compare periodic predictions with and without an external neighbor list.
// Without a cell the same model must recover the isolated cluster.
template <typename T>
void check_periodic_model(deepmd::DeepPot& model,
                          const ExpectedRef& file,
                          double tol) {
  universal::Frame<T> frame;
  frame.box = universal::cast_values<T>(kBox);
  const auto periodic = read_reference(file, "periodic");
  frame.check(model, periodic, tol, false);
  PeriodicNeighbors<T> input(frame.coord, frame.types, frame.box,
                             model.cutoff());
  ASSERT_GT(input.nall, input.nloc);
  NeighborRows rows(std::move(input.neighbors));
  auto list = rows.view(input.mapping.data());
  double energy;
  std::vector<T> extended, force, virial;
  model.compute(energy, extended, virial, input.coord, input.types, frame.box,
                input.nall - input.nloc, list, 0);
  deepmd_test::fold_back(force, extended, input.mapping, input.nloc, input.nall,
                         3);
  universal::expect_reference(energy, force, virial, periodic, tol);
  frame.box.clear();
  frame.check(model, read_reference(file, "cluster"), tol, false);
}

template <typename T>
void reject_degenerate_cell(deepmd::DeepPot& model) {
  const universal::Frame<T> frame;
  double energy;
  std::vector<T> force, virial;
  EXPECT_THROW(model.compute(energy, force, virial, frame.coord, frame.types,
                             std::vector<T>(9, 0.)),
               deepmd::deepmd_exception);
}

TEST(TestInferDeepPotDpa4cLongRangePeriodic, graph_lower) {
  deepmd::DeepPot model(kPeriodicModelPath);
  ASSERT_TRUE(model.has_long_range());
  ExpectedRef file;
  file.load(kPeriodicRefPath);
  check_periodic_model<double>(model, file, tolerance<double>);
  check_periodic_model<float>(model, file, tolerance<float>);
  reject_degenerate_cell<double>(model);
  reject_degenerate_cell<float>(model);
}

TEST(TestInferDeepPotDpa4cLongRangePeriodic, dpa4_graph_lower) {
  deepmd::DeepPot model(DP_TEST_MODELS "/deeppot_dpa4_long_range_periodic.pt2");
  ASSERT_TRUE(model.has_long_range());
  ASSERT_FALSE(model.uses_canonical_graph_inference());
  ExpectedRef file;
  file.load(DP_TEST_MODELS "/deeppot_dpa4_long_range_periodic.expected");
  check_periodic_model<double>(model, file, tolerance<double>);
  check_periodic_model<float>(model, file, tolerance<float>);
}

TEST(TestInferDeepPotDpa4cLongRangePeriodic, compact_lower) {
#ifndef DEEPMD_TORCH_HAS_CUDA
  GTEST_SKIP() << "Compressed DPA4C requires CUDA operators";
#endif
  deepmd::DeepPot model(kPeriodicCompressedModelPath);
  ASSERT_TRUE(model.has_long_range());
  ExpectedRef file;
  file.load(kPeriodicCompressedRefPath);
  check_periodic_model<double>(model, file, 1e-4);
  check_periodic_model<float>(model, file, 1e-4);
}

// The mesh reference contains every topology field and needs no archive.
TEST(TestInferDeepPotDpa4cLongRangeMesh, matches_python_builder) {
  deepmd_test::ExpectedRef ref;
  ref.load(kPeriodicMeshRefPath);
  // The fields in the order of the topology inputs of the graph lower.
  const std::vector<std::string> names = {"box",  "volume", "coord",  "strain",
                                          "mask", "mode_1", "mode_2", "mode_3"};
  std::vector<double> coord = ref.get("periodic", "coord");
  const auto coord_tensor =
      torch::from_blob(coord.data(),
                       {static_cast<std::int64_t>(coord.size() / 3), 3},
                       torch::kFloat64)
          .clone();
  const double spacing = ref.get("periodic", "spacing")[0];
  for (const std::string section : {"periodic", "cluster"}) {
    const std::vector<double> box =
        section == "periodic" ? ref.get(section, "box") : std::vector<double>{};
    const auto fields = deepmd::runtime::build_mesh_topology(
        coord_tensor, box, spacing, torch::kFloat64);
    ASSERT_EQ(fields.size(), names.size());
    for (std::size_t k = 0; k < names.size(); ++k) {
      const auto actual = fields[k].to(torch::kFloat64).contiguous().view(-1);
      const std::vector<double> expected = ref.get(section, names[k]);
      ASSERT_EQ(actual.numel(), static_cast<std::int64_t>(expected.size()))
          << section << " " << names[k];
      const double* value = actual.data_ptr<double>();
      for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(value[i], expected[i],
                    1e-12 * std::max(1.0, std::abs(expected[i])))
            << section << " " << names[k] << "[" << i << "]";
      }
    }
  }
}

}  // namespace
