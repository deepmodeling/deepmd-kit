// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/Sleep.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "DeepPot.h"
#include "canonical_graph_fixture.h"
#include "long_range_fixture.h"

namespace {
using namespace deepmd_test;
using namespace deepmd_test::long_range;

// The long-range program reads node positions and a cell in addition to
// the compact graph. Each stream writes to its own set of output tensors.
class TestInferDeepPotDpa4cLongRangeDevice : public ::testing::Test {
 protected:
  deepmd::DeepPot dp;
  ExpectedRef ref;
  const int nloc = deeppot_atype().size();

  struct Graph {
    deepmd::runtime::CanonicalGraphTensorPack tensors;
    torch::Tensor coord;
    std::vector<int> owner;

    int nodes() const { return tensors.atype.size(0); }
  };

  struct Outputs {
    torch::Tensor atom_energy, force, virial, atom_virial;

    Outputs snapshot() const {
      return {atom_energy.clone(), force.clone(), virial.clone(),
              atom_virial.clone()};
    }
  };

  struct Results {
    std::vector<double> atom_energy, force, virial, atom_virial;
  };

  enum class Stage { Eager, Capture, Replay };

  void SetUp() override {
    if (!torch::cuda::is_available()) {
      GTEST_SKIP() << "Compact canonical inference requires CUDA";
    }
  }

  void load(bool periodic) {
    dp.init(periodic ? kPeriodicCompressedModelPath : kCompressedModelPath);
    ASSERT_TRUE(dp.uses_canonical_graph_inference());
    ASSERT_TRUE(dp.has_long_range());
    ASSERT_FALSE(dp.canonical_graph_requires_source_csr());
    ref.load(periodic ? kPeriodicCompressedRefPath : kCompressedRefPath);
  }

  Graph build_graph(bool periodic, bool fold = true) const {
    const auto& coord = deeppot_coord();
    const auto& types = deeppot_atype();
    PeriodicNeighbors<double> input(
        coord, types, periodic ? kBox : std::vector<double>{}, dp.cutoff());
    if (!periodic) {
      input.neighbors = nopbc_nlist(coord, dp.cutoff());
    }
    const torch::Device device(torch::kCUDA, 0);
    Graph graph;
    graph.tensors =
        canonical_graph(input.neighbors, input.coord, input.types,
                        input.mapping, nloc, dp.cutoff(), fold, device);
    input.coord.resize(3 * graph.nodes());
    graph.coord = torch::tensor(input.coord, torch::kFloat64)
                      .view({graph.nodes(), 3})
                      .to(device);
    graph.owner = std::move(input.mapping);
    graph.owner.resize(graph.nodes());
    return graph;
  }

  Outputs allocate(const Graph& graph) const {
    const auto options = graph.coord.options();
    return {torch::empty({nloc}, options),
            torch::empty({graph.nodes(), 3}, options),
            torch::empty({9}, options),
            torch::empty({graph.nodes(), 9}, options)};
  }

  static std::vector<double> scaled_box(double factor) {
    auto cell = kBox;
    for (double& entry : cell) {
      entry *= factor;
    }
    return cell;
  }

  static std::int64_t device_allocations(int device) {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    return stats
        .allocation[static_cast<std::size_t>(
            c10::CachingAllocator::StatType::AGGREGATE)]
        .allocated;
  }

  void enqueue(const Graph& graph,
               Outputs& out,
               const double* cell,
               void* stream,
               bool source_csr = true) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    out.atom_energy.fill_(nan);
    out.force.fill_(nan);
    out.virial.fill_(nan);
    if (source_csr) {
      out.atom_virial.fill_(nan);
    }
    const auto& compact = graph.tensors;
    dp.compute_canonical_graph_gpu(
        out.atom_energy.data_ptr<double>(), out.force.data_ptr<double>(),
        out.virial.data_ptr<double>(),
        source_csr ? out.atom_virial.data_ptr<double>() : nullptr,
        compact.atype.data_ptr<std::int64_t>(), compact.source.data_ptr(),
        deepmd::canonical_index_width(graph.nodes()),
        compact.edge_vec.data_ptr<float>(),
        compact.destination_row_ptr.data_ptr<std::int64_t>(),
        source_csr ? compact.source_row_ptr.data_ptr<std::int64_t>() : nullptr,
        source_csr ? compact.source_order.data_ptr<std::int64_t>() : nullptr,
        graph.coord.data_ptr<double>(), nullptr, nullptr, cell, nloc,
        graph.nodes(), compact.source.size(0), stream);
  }

  Results collect(const Graph& graph,
                  const Outputs& out,
                  bool source_csr = true) const {
    Results results;
    results.atom_energy = host_vector(out.atom_energy);
    results.virial = host_vector(out.virial);
    deepmd_test::fold_back(results.force, host_vector(out.force), graph.owner,
                           nloc, graph.nodes(), 3);
    if (source_csr) {
      deepmd_test::fold_back(results.atom_virial, host_vector(out.atom_virial),
                             graph.owner, nloc, graph.nodes(), 9);
    }
    return results;
  }

  Results evaluate(const Graph& graph,
                   Outputs& out,
                   const double* cell,
                   Stage stage,
                   bool source_csr = true) {
    const int device = graph.coord.get_device();
    const auto before = device_allocations(device);
    const auto events =
        observe_graph([&] { enqueue(graph, out, cell, nullptr, source_csr); });
    const auto allocations = device_allocations(device) - before;
    EXPECT_EQ(events.replays, stage == Stage::Eager ? 0 : 1);
    if (stage == Stage::Replay) {
      EXPECT_EQ(allocations, 0);
    }
    return collect(graph, out, source_csr);
  }

  void expect_reference(const Results& results, const char* section) const {
    const auto& sites = results.atom_energy;
    const double energy = std::accumulate(sites.begin(), sites.end(), 0.);
    universal::expect_atomic_reference(
        energy, results.force, results.virial, sites, results.atom_virial,
        universal::read_reference(ref, section), 1e-4);
  }

  static void expect_equal(const Results& actual, const Results& expected) {
    EXPECT_EQ(actual.atom_energy, expected.atom_energy);
    EXPECT_EQ(actual.force, expected.force);
    EXPECT_EQ(actual.virial, expected.virial);
    EXPECT_EQ(actual.atom_virial, expected.atom_virial);
  }

  void check_optional_source(bool periodic) {
    ASSERT_NO_FATAL_FAILURE(load(periodic));
    const auto graph = build_graph(periodic);
    auto out = allocate(graph);
    const double* cell = periodic ? kBox.data() : nullptr;
    const auto with_csr = evaluate(graph, out, cell, Stage::Eager);
    expect_reference(with_csr, periodic ? "periodic" : "default");
    for (Stage stage : {Stage::Eager, Stage::Capture, Stage::Replay}) {
      const auto without = evaluate(graph, out, cell, stage, false);
      EXPECT_EQ(without.atom_energy, with_csr.atom_energy);
      EXPECT_EQ(without.force, with_csr.force);
      EXPECT_EQ(without.virial, with_csr.virial);
    }
  }
};

TEST_F(TestInferDeepPotDpa4cLongRangeDevice, cluster_is_replayed) {
  ASSERT_NO_FATAL_FAILURE(load(false));
  auto graph = build_graph(false);
  ASSERT_EQ(graph.nodes(), nloc);
  auto out = allocate(graph);
  const auto eager = evaluate(graph, out, nullptr, Stage::Eager);
  expect_reference(eager, "default");
  for (Stage stage : {Stage::Capture, Stage::Replay, Stage::Replay}) {
    expect_equal(evaluate(graph, out, nullptr, stage), eager);
  }
  // The position address is part of the replay key.
  graph.coord = graph.coord.clone();
  expect_equal(evaluate(graph, out, nullptr, Stage::Eager), eager);
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice, periodic_cell) {
  ASSERT_NO_FATAL_FAILURE(load(true));
  const auto graph = build_graph(true);
  ASSERT_EQ(graph.nodes(), nloc);
  auto out = allocate(graph);

  // A one-percent strain preserves the 40 x 40 x 40 mesh. Capturing the
  // original cell must still allow each replay to read a different cell.
  const auto strained = scaled_box(1.01);
  const auto strained_eager =
      evaluate(graph, out, strained.data(), Stage::Eager);

  // A second model fills the plan cache with 16 other meshes between
  // warmup and capture. The first model still owns its prepared transforms.
  deepmd::DeepPot other(kPeriodicCompressedModelPath);
  double energy;
  std::vector<double> force, virial;
  for (int i = 0; i < 16; ++i) {
    auto cell = kBox;
    cell[0] += 2 * (1 + i % 4);
    cell[4] += 2 * (1 + i / 4);
    other.compute(energy, force, virial, deeppot_coord(), deeppot_atype(),
                  cell);
  }

  const auto first = evaluate(graph, out, kBox.data(), Stage::Capture);
  expect_reference(first, "periodic");
  EXPECT_NE(first.atom_energy, strained_eager.atom_energy);
  expect_equal(evaluate(graph, out, kBox.data(), Stage::Replay), first);
  expect_equal(evaluate(graph, out, strained.data(), Stage::Replay),
               strained_eager);
  expect_equal(evaluate(graph, out, kBox.data(), Stage::Replay), first);

  // A ten-percent strain changes the mesh to 42 x 42 x 48. After 64
  // stable calls the next one warms the graph and call 66 captures it.
  const auto stretched = scaled_box(1.1);
  const auto stretched_eager =
      evaluate(graph, out, stretched.data(), Stage::Eager);
  EXPECT_NE(stretched_eager.atom_energy, first.atom_energy);
  for (int call = 2; call <= 67; ++call) {
    SCOPED_TRACE(call);
    const auto stage = call <= 65
                           ? Stage::Eager
                           : (call == 66 ? Stage::Capture : Stage::Replay);
    expect_equal(evaluate(graph, out, stretched.data(), stage),
                 stretched_eager);
  }

  // The unfolded long-range graph retains separate image contributions.
  const auto unfolded = build_graph(true, false);
  ASSERT_GT(unfolded.nodes(), nloc);
  auto extended = allocate(unfolded);
  const auto images = evaluate(unfolded, extended, kBox.data(), Stage::Eager);
  expect_reference(images, "periodic");
  for (int call = 1; call < 3; ++call) {
    expect_equal(evaluate(unfolded, extended, kBox.data(), Stage::Eager),
                 images);
  }
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       a_new_cell_waits_for_the_evaluations) {
  ASSERT_NO_FATAL_FAILURE(load(true));
  const auto graph = build_graph(true);
  const auto strained = scaled_box(1.01);
  // Distinct output addresses prevent a capture from synchronizing the
  // streams. All submissions share the same input addresses.
  auto held_out = allocate(graph);
  auto same_out = allocate(graph);
  auto strained_out = allocate(graph);
  const auto held_stream = c10::cuda::getStreamFromPool(false, 0);
  const auto other = c10::cuda::getStreamFromPool(false, 0);
  ASSERT_NE(held_stream.stream(), other.stream());
  torch::cuda::synchronize();
  const auto run_on = [&](Outputs& out, const std::vector<double>& cell,
                          const c10::cuda::CUDAStream& stream) {
    const c10::cuda::CUDAStreamGuard guard(stream);
    const auto events = observe_graph(
        [&] { enqueue(graph, out, cell.data(), stream.stream()); });
    EXPECT_EQ(events.replays, 0);
    return out.snapshot();
  };
  struct Snapshots {
    Outputs held, same, strained;
  };
  const auto run = [&](bool hold) {
    auto held = run_on(held_out, kBox, held_stream);
    // Switching streams waits for held. Delay the read on the same stream
    // as the subsequent cell change to isolate the shared cell's lifetime.
    if (hold) {
      const c10::cuda::CUDAStreamGuard guard(other);
      at::cuda::sleep(kHoldCycles);
    }
    Snapshots snapshots{std::move(held), run_on(same_out, kBox, other),
                        run_on(strained_out, strained, other)};
    torch::cuda::synchronize();
    return snapshots;
  };
  // Warm both streams before delaying the second evaluation. The cell may
  // change only after the earlier submissions have finished reading it.
  run(false);
  const auto snapshots = run(true);
  const auto first = evaluate(graph, held_out, kBox.data(), Stage::Eager);
  expect_reference(first, "periodic");
  const auto changed =
      evaluate(graph, held_out, strained.data(), Stage::Capture);
  EXPECT_NE(changed.atom_energy, first.atom_energy);
  expect_equal(collect(graph, snapshots.held), first);
  expect_equal(collect(graph, snapshots.same), first);
  expect_equal(collect(graph, snapshots.strained), changed);
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       the_source_csr_is_optional_in_a_cluster) {
  check_optional_source(false);
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       the_source_csr_is_optional_in_a_cell) {
  check_optional_source(true);
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       set_charge_spin_orders_nondefault_stream) {
  ASSERT_NO_FATAL_FAILURE(load(false));
  const auto graph = build_graph(false);
  auto out = allocate(graph);
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  ASSERT_NE(stream, c10::cuda::getDefaultCUDAStream(0));
  torch::cuda::synchronize();
  {
    const c10::cuda::CUDAStreamGuard guard(stream);
    dp.set_charge_spin({1., 2.});
    EXPECT_EQ(c10::cuda::getCurrentCUDAStream(0), stream);
    enqueue(graph, out, nullptr, stream.stream());
    stream.synchronize();
  }
  expect_reference(collect(graph, out), "explicit");
  {
    const c10::cuda::CUDAStreamGuard guard(stream);
    dp.set_charge_spin({0., 1.});
    EXPECT_EQ(c10::cuda::getCurrentCUDAStream(0), stream);
    enqueue(graph, out, nullptr, stream.stream());
    stream.synchronize();
  }
  expect_reference(collect(graph, out), "default");
  if (torch::cuda::device_count() >= 2) {
    const c10::cuda::CUDAGuard other(1);
    dp.set_charge_spin({1., 2.});
    EXPECT_EQ(c10::cuda::current_device(), 1);
    double energy = 0.0;
    std::vector<double> force, virial;
    dp.compute(energy, force, virial, deeppot_coord(), deeppot_atype(), {});
    EXPECT_EQ(c10::cuda::current_device(), 1);
    universal::expect_reference(energy, force, virial,
                                universal::read_reference(ref, "explicit"),
                                1e-4);
  }
}

}  // namespace
#endif
