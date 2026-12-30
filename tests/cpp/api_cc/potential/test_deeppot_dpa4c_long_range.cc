// SPDX-License-Identifier: LGPL-3.0-or-later
// gen_dpa4c_long_range.py provides latent-charge models for finite clusters
// and periodic systems. The graph program reads the pair list or cell mesh.
// The compressed canonical program reads coordinates and the cell.
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "DeepPot.h"
#include "canonical_graph_fixture.h"
#include "expected_ref.h"
#include "graph/long_range.h"
#include "neighbor_list.h"
#include "test_utils.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/Sleep.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace {
constexpr const char* kModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range.pt2";
constexpr const char* kRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range.expected";
constexpr const char* kCompressedModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_compressed.pt2";
constexpr const char* kCompressedRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_compressed.expected";
constexpr const char* kPeriodicModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic.pt2";
constexpr const char* kPeriodicRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic.expected";
constexpr const char* kPeriodicCompressedModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic_compressed.pt2";
constexpr const char* kPeriodicCompressedRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic_compressed.expected";
constexpr const char* kPeriodicMeshRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic_mesh.expected";

// The full neighbor list of a non-periodic system within ``rc``: every atom
// is local, so the list holds no ghost.
template <typename VALUETYPE>
std::vector<std::vector<int>> nopbc_nlist(const std::vector<VALUETYPE>& coord,
                                          const double rc) {
  const int natoms = static_cast<int>(coord.size() / 3);
  std::vector<std::vector<int>> nlist(natoms);
  for (int ii = 0; ii < natoms; ++ii) {
    for (int jj = 0; jj < natoms; ++jj) {
      double r2 = 0.;
      for (int dd = 0; dd < 3; ++dd) {
        const double diff = coord[ii * 3 + dd] - coord[jj * 3 + dd];
        r2 += diff * diff;
      }
      if (jj != ii && r2 < rc * rc) {
        nlist[ii].push_back(jj);
      }
    }
  }
  return nlist;
}
}  // namespace

// One reference case of an archive: per-atom energies, forces and virials,
// with the totals the interface returns.
template <class VALUETYPE>
struct LongRangeRef {
  std::vector<VALUETYPE> expected_f;
  double expected_tot_e = 0.;
  std::vector<VALUETYPE> expected_tot_v = std::vector<VALUETYPE>(9, 0.);

  void load(const deepmd_test::ExpectedRef& ref, const char* section) {
    const std::vector<VALUETYPE> atom_e =
        ref.template get<VALUETYPE>(section, "expected_e");
    const std::vector<VALUETYPE> atom_v =
        ref.template get<VALUETYPE>(section, "expected_v");
    expected_f = ref.template get<VALUETYPE>(section, "expected_f");
    for (std::size_t ii = 0; ii < atom_e.size(); ++ii) {
      expected_tot_e += atom_e[ii];
      for (int dd = 0; dd < 9; ++dd) {
        expected_tot_v[dd] += atom_v[ii * 9 + dd];
      }
    }
  }

  void check(double ener,
             const std::vector<VALUETYPE>& force,
             const std::vector<VALUETYPE>& virial,
             double epsilon) const {
    ASSERT_EQ(force.size(), expected_f.size());
    ASSERT_EQ(virial.size(), 9u);
    EXPECT_LT(fabs(ener - expected_tot_e), epsilon);
    for (std::size_t ii = 0; ii < force.size(); ++ii) {
      EXPECT_LT(fabs(force[ii] - expected_f[ii]), epsilon);
    }
    for (int ii = 0; ii < 9; ++ii) {
      EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), epsilon);
    }
  }
};

template <class VALUETYPE>
class TestInferDeepPotDpa4cLongRange : public ::testing::Test {
 protected:
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  0.25,  3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<double> charge_spin_explicit = {1.0, 2.0};
  LongRangeRef<VALUETYPE> ref_default;
  LongRangeRef<VALUETYPE> ref_explicit;

  static deepmd::DeepPot dp;

  static void SetUpTestSuite() { dp.init(kModelPath); }

  void SetUp() override {
    deepmd_test::ExpectedRef ref;
    ref.load(kRefPath);
    ref_default.load(ref, "default");
    ref_explicit.load(ref, "explicit");
  }

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }

  // Computes through the LAMMPS-style entry point, with the full neighbor
  // list of the system and no ghost atom.
  void compute_lmp(deepmd::DeepPot& model,
                   double& ener,
                   std::vector<VALUETYPE>& force,
                   std::vector<VALUETYPE>& virial,
                   const std::vector<double>& charge_spin) {
    std::vector<std::vector<int>> nlist_data =
        nopbc_nlist(coord, model.cutoff());
    const int nloc = static_cast<int>(atype.size());
    std::vector<int> ilist(nloc), numneigh(nloc);
    std::vector<int*> firstneigh(nloc);
    deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
    convert_nlist(inlist, nlist_data);
    model.compute(ener, force, virial, coord, atype, std::vector<VALUETYPE>(),
                  0, inlist, 0, {}, {}, charge_spin);
  }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDeepPotDpa4cLongRange<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestInferDeepPotDpa4cLongRange, ValueTypes);

TYPED_TEST(TestInferDeepPotDpa4cLongRange, has_long_range) {
  EXPECT_TRUE(this->dp.has_long_range());
  EXPECT_EQ(this->dp.dim_chg_spin(), 2);
}

TYPED_TEST(TestInferDeepPotDpa4cLongRange, standalone_default) {
  using VALUETYPE = TypeParam;
  const double epsilon = std::is_same<VALUETYPE, double>::value ? 1e-8 : 1e-4;
  double ener;
  std::vector<VALUETYPE> force, virial;
  this->dp.compute(ener, force, virial, this->coord, this->atype,
                   std::vector<VALUETYPE>());
  this->ref_default.check(ener, force, virial, epsilon);
}

TYPED_TEST(TestInferDeepPotDpa4cLongRange, standalone_explicit) {
  using VALUETYPE = TypeParam;
  const double epsilon = std::is_same<VALUETYPE, double>::value ? 1e-8 : 1e-4;
  double ener;
  std::vector<VALUETYPE> force, virial;
  this->dp.compute(ener, force, virial, this->coord, this->atype,
                   std::vector<VALUETYPE>(), {}, {},
                   this->charge_spin_explicit);
  this->ref_explicit.check(ener, force, virial, epsilon);
}

TYPED_TEST(TestInferDeepPotDpa4cLongRange, lmp_nlist_explicit) {
  using VALUETYPE = TypeParam;
  const double epsilon = std::is_same<VALUETYPE, double>::value ? 1e-8 : 1e-4;
  double ener;
  std::vector<VALUETYPE> force, virial;
  this->compute_lmp(this->dp, ener, force, virial, this->charge_spin_explicit);
  this->ref_explicit.check(ener, force, virial, epsilon);
}

// Unlike the mesh archive, this fixture is generated on every supported
// Torch version, so the message-passing graph reader is exercised in CI.
TYPED_TEST(TestInferDeepPotDpa4cLongRange, dpa4_graph_lower) {
  using VALUETYPE = TypeParam;
  const double epsilon = std::is_same<VALUETYPE, double>::value ? 1e-8 : 1e-4;
  deepmd::DeepPot model(DP_TEST_MODELS "/deeppot_dpa4_long_range.pt2");
  ASSERT_TRUE(model.has_long_range());
  ASSERT_FALSE(model.uses_canonical_graph_inference());
  deepmd_test::ExpectedRef ref;
  ref.load(DP_TEST_MODELS "/deeppot_dpa4_long_range.expected");
  LongRangeRef<VALUETYPE> expected;
  expected.load(ref, "explicit");
  double ener;
  std::vector<VALUETYPE> force, virial;
  model.compute(ener, force, virial, this->coord, this->atype,
                std::vector<VALUETYPE>(), {}, {}, this->charge_spin_explicit);
  expected.check(ener, force, virial, epsilon);
  this->compute_lmp(model, ener, force, virial, this->charge_spin_explicit);
  expected.check(ener, force, virial, epsilon);
}

// A module that serves no periodic system rejects a cell.
TYPED_TEST(TestInferDeepPotDpa4cLongRange, periodic_box_is_rejected) {
  using VALUETYPE = TypeParam;
  const std::vector<VALUETYPE> box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
  double ener;
  std::vector<VALUETYPE> force, virial;
  EXPECT_THROW(
      this->dp.compute(ener, force, virial, this->coord, this->atype, box),
      deepmd::deepmd_exception);
}

// The compressed archive folds the charge state into constants, which
// set_charge_spin rewrites: the tables of the descriptor and the total charge
// of the constraint together.
template <class VALUETYPE>
class TestInferDeepPotDpa4cLongRangeCompressed : public ::testing::Test {
 protected:
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  0.25,  3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  LongRangeRef<VALUETYPE> ref_default;
  LongRangeRef<VALUETYPE> ref_explicit;
  deepmd::DeepPot dp;

  void SetUp() override {
#ifndef DEEPMD_TORCH_HAS_CUDA
    GTEST_SKIP() << "Compressed DPA4C requires CUDA operators";
#endif
    dp.init(kCompressedModelPath);
    deepmd_test::ExpectedRef ref;
    ref.load(kCompressedRefPath);
    ref_default.load(ref, "default");
    ref_explicit.load(ref, "explicit");
  }

  void compute_lmp(double& ener,
                   std::vector<VALUETYPE>& force,
                   std::vector<VALUETYPE>& virial) {
    std::vector<std::vector<int>> nlist_data = nopbc_nlist(coord, dp.cutoff());
    const int nloc = static_cast<int>(atype.size());
    std::vector<int> ilist(nloc), numneigh(nloc);
    std::vector<int*> firstneigh(nloc);
    deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
    convert_nlist(inlist, nlist_data);
    dp.compute(ener, force, virial, coord, atype, std::vector<VALUETYPE>(), 0,
               inlist, 0);
  }
};

TYPED_TEST_SUITE(TestInferDeepPotDpa4cLongRangeCompressed, ValueTypes);

TYPED_TEST(TestInferDeepPotDpa4cLongRangeCompressed,
           set_charge_spin_follows_the_state) {
  using VALUETYPE = TypeParam;
  constexpr double epsilon = 1e-4;
  EXPECT_TRUE(this->dp.has_long_range());
  double ener;
  std::vector<VALUETYPE> force, virial;
  this->compute_lmp(ener, force, virial);
  this->ref_default.check(ener, force, virial, epsilon);
  this->dp.set_charge_spin({1.0, 2.0});
  this->compute_lmp(ener, force, virial);
  this->ref_explicit.check(ener, force, virial, epsilon);
  this->dp.set_charge_spin({0.0, 1.0});
  this->compute_lmp(ener, force, virial);
  this->ref_default.check(ener, force, virial, epsilon);
}

// A module that serves periodic systems evaluates a periodic system over the
// images of its cell, through the coordinates and the cell or through the
// neighbor list of a LAMMPS-style call, whose ghost atoms are images, and
// keeps the direct sum of a system without a cell. ``Archive`` selects the
// uncompressed archive on the graph lower or, on a CUDA device, the
// compressed one on the compact canonical lower.
template <class VALUETYPE>
class TestInferDeepPotDpa4cLongRangePeriodic : public ::testing::Test {
 protected:
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  0.25,  3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<VALUETYPE> box = {13.0, 0.0,  0.0, 0.6, 12.5,
                                0.0,  -0.4, 0.8, 13.5};
  LongRangeRef<VALUETYPE> ref_periodic;
  LongRangeRef<VALUETYPE> ref_cluster;
  deepmd::DeepPot dp;

  void load(const char* model_path, const char* ref_path) {
    dp.init(model_path);
    deepmd_test::ExpectedRef ref;
    ref.load(ref_path);
    ref_periodic.load(ref, "periodic");
    ref_cluster.load(ref, "cluster");
  }

  // Computes the periodic system through the LAMMPS-style entry point, with
  // the ghost atoms of the cell, and folds their forces back onto their
  // owners.
  void compute_lmp_periodic(double& ener,
                            std::vector<VALUETYPE>& force,
                            std::vector<VALUETYPE>& virial) {
    std::vector<VALUETYPE> coord_cpy;
    std::vector<int> atype_cpy, mapping;
    std::vector<std::vector<int>> nlist_data;
    _build_nlist<VALUETYPE>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                            atype, box, static_cast<float>(dp.cutoff()));
    const int nloc = static_cast<int>(atype.size());
    const int nall = static_cast<int>(atype_cpy.size());
    ASSERT_GT(nall, nloc)
        << "The periodic fixture must exercise ghost folding.";
    std::vector<int> ilist(nloc), numneigh(nloc);
    std::vector<int*> firstneigh(nloc);
    deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
    convert_nlist(inlist, nlist_data);
    inlist.mapping = mapping.data();
    std::vector<VALUETYPE> force_all;
    dp.compute(ener, force_all, virial, coord_cpy, atype_cpy, box, nall - nloc,
               inlist, 0);
    _fold_back<VALUETYPE>(force, force_all, mapping, nloc, nall, 3);
  }

  void check_all(const double epsilon) {
    EXPECT_TRUE(dp.has_long_range());
    double ener;
    std::vector<VALUETYPE> force, virial;
    dp.compute(ener, force, virial, coord, atype, box);
    ref_periodic.check(ener, force, virial, epsilon);
    compute_lmp_periodic(ener, force, virial);
    ref_periodic.check(ener, force, virial, epsilon);
    dp.compute(ener, force, virial, coord, atype, std::vector<VALUETYPE>());
    ref_cluster.check(ener, force, virial, epsilon);
  }
};

TYPED_TEST_SUITE(TestInferDeepPotDpa4cLongRangePeriodic, ValueTypes);

TYPED_TEST(TestInferDeepPotDpa4cLongRangePeriodic, graph_lower) {
  using VALUETYPE = TypeParam;
#ifndef DP_TEST_MESH
  GTEST_SKIP() << "Periodic graph models require PyTorch 2.12 or later";
#endif
  this->load(kPeriodicModelPath, kPeriodicRefPath);
  this->check_all(std::is_same<VALUETYPE, double>::value ? 1e-8 : 1e-4);
}

TYPED_TEST(TestInferDeepPotDpa4cLongRangePeriodic, dpa4_graph_lower) {
  using VALUETYPE = TypeParam;
#ifndef DP_TEST_MESH
  GTEST_SKIP() << "Periodic graph models require PyTorch 2.12 or later";
#endif
  this->load(DP_TEST_MODELS "/deeppot_dpa4_long_range_periodic.pt2",
             DP_TEST_MODELS "/deeppot_dpa4_long_range_periodic.expected");
  ASSERT_FALSE(this->dp.uses_canonical_graph_inference());
  this->check_all(std::is_same<VALUETYPE, double>::value ? 1e-8 : 1e-4);
}

TYPED_TEST(TestInferDeepPotDpa4cLongRangePeriodic, compact_lower) {
#ifndef DEEPMD_TORCH_HAS_CUDA
  GTEST_SKIP() << "Compressed DPA4C requires CUDA operators";
#endif
  this->load(kPeriodicCompressedModelPath, kPeriodicCompressedRefPath);
  this->check_all(1e-4);
}

// A cell without volume marks no system: it is rejected rather than taken as
// a non-periodic one.
TYPED_TEST(TestInferDeepPotDpa4cLongRangePeriodic,
           degenerate_cell_is_rejected) {
  using VALUETYPE = TypeParam;
#ifndef DP_TEST_MESH
  GTEST_SKIP() << "Periodic graph models require PyTorch 2.12 or later";
#endif
  this->load(kPeriodicModelPath, kPeriodicRefPath);
  double ener;
  std::vector<VALUETYPE> force, virial;
  EXPECT_THROW(this->dp.compute(ener, force, virial, this->coord, this->atype,
                                std::vector<VALUETYPE>(9, 0.)),
               deepmd::deepmd_exception);
}

// The mesh topology that the C++ interface builds for the graph lower of a
// periodic model matches the mesh of the Python builder field by field, in
// the cell and without a cell. The reference needs no archive, so the test
// runs whatever PyTorch release generated the fixtures.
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
    const auto fields = deepmd::runtime::buildMeshTopology(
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

#ifdef DEEPMD_TORCH_HAS_CUDA
// The device-resident entry point of the compressed archives, which reads the
// positions of the nodes and the cell of a periodic system besides the compact
// canonical graph. A graph without halo nodes is evaluated eagerly, captured
// into a CUDA graph and replayed: that of a non-periodic system that one rank
// holds whole, and that of a periodic system on the local atoms with the ghost
// atoms folded onto their owners, as one rank builds it, whose replay evaluates
// the cell of its call while the mesh of the cell keeps its size. A periodic
// graph with a node for every ghost atom, an image of its owner, is evaluated
// eagerly. Every evaluation writes into outputs reset to NaN, so an unwritten
// output fails the comparison, and a replay allocates no device memory, which
// tells it from an eager evaluation or a capture.
class TestInferDeepPotDpa4cLongRangeDevice : public ::testing::Test {
 protected:
  // A replay whose capture fails evaluates eagerly instead, with the same
  // results; only this warning tells the two apart.
  static constexpr const char* kCaptureWarning =
      "could not capture the evaluation";
  // Clock cycles for which at::cuda::sleep holds a stream back: tens of
  // milliseconds, far longer than enqueueing an evaluation takes.
  static constexpr std::int64_t kHoldCycles = std::int64_t{1} << 27;

  std::vector<double> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                               0.25,  3.32, 1.68, 3.36,  3.00, 1.81,
                               3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<double> box = {13.0, 0.0, 0.0, 0.6, 12.5, 0.0, -0.4, 0.8, 13.5};
  deepmd::DeepPot dp;
  deepmd_test::ExpectedRef ref;
  bool capturing_stderr = false;

  // A compact canonical graph on the device with the positions of its nodes,
  // the atom that owns every node, and outputs reused by its evaluations,
  // whose addresses the replay of repeated evaluations keys on.
  struct Graph {
    deepmd::CanonicalGraphTensorPack tensors;
    torch::Tensor coord;
    std::vector<int> owner;
    int nodes = 0;
    torch::Tensor atom_energy;
    torch::Tensor force;
    torch::Tensor virial;
    torch::Tensor atom_virial;
  };

  // The outputs of an evaluation on the host, the forces folded onto the
  // owners of the nodes, and the number of blocks that the caching allocator
  // handed out on the device during the evaluation.
  struct Results {
    std::vector<double> atom_energy;
    std::vector<double> force;
    std::vector<double> virial;
    std::int64_t allocations = 0;
  };

  static std::int64_t device_allocations() {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    return stats
        .allocation[static_cast<std::size_t>(
            c10::CachingAllocator::StatType::AGGREGATE)]
        .allocated;
  }

  void load(const char* model_path, const char* ref_path) {
    if (!torch::cuda::is_available()) {
      GTEST_SKIP() << "Skip because the compact canonical path needs a CUDA "
                      "device.";
    }
    dp.init(model_path);
    ASSERT_TRUE(dp.uses_canonical_graph_inference());
    ASSERT_TRUE(dp.has_long_range());
    // The fused long-range operator serves the charge network of one channel
    // and reads the source CSR for the per-atom virial alone.
    ASSERT_FALSE(dp.canonical_graph_requires_source_csr());
    ref.load(ref_path);
    testing::internal::CaptureStderr();
    capturing_stderr = true;
  }

  void TearDown() override {
    if (!capturing_stderr) {
      return;
    }
    const std::string log = testing::internal::GetCapturedStderr();
    std::cerr << log;
    EXPECT_EQ(log.find(kCaptureWarning), std::string::npos)
        << "an evaluation fell back from the replay to eager evaluation";
  }

  // The graph of the neighbor list ``nlist`` of the extended atoms
  // ``coord_ext``, of which the first ``nloc`` are local: folded onto the
  // local atoms, or with a node for every extended atom.
  Graph build_graph(const std::vector<std::vector<int>>& nlist,
                    const std::vector<double>& coord_ext,
                    const std::vector<int>& atype_ext,
                    const std::vector<int>& mapping,
                    const int nloc,
                    const bool fold) const {
    const torch::Device device(torch::kCUDA, 0);
    Graph graph;
    graph.tensors = deepmd_test::canonical_graph(
        nlist, coord_ext, atype_ext, mapping, nloc, dp.cutoff(), fold, device);
    graph.nodes = static_cast<int>(graph.tensors.atype.size(0));
    // The nodes are the leading extended atoms, in their order.
    std::vector<double> positions(
        coord_ext.begin(), coord_ext.begin() + 3 * std::size_t(graph.nodes));
    const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
    graph.coord = torch::from_blob(positions.data(), {graph.nodes, 3}, f64)
                      .to(device)
                      .contiguous();
    graph.owner = mapping;
    graph.owner.resize(graph.nodes);
    const auto f64_device = f64.device(device);
    graph.atom_energy = torch::empty({nloc}, f64_device);
    graph.force = torch::empty({graph.nodes, 3}, f64_device);
    graph.virial = torch::empty({9}, f64_device);
    graph.atom_virial = torch::empty({graph.nodes, 9}, f64_device);
    return graph;
  }

  // ``graph`` with outputs of its own.
  static Graph with_own_outputs(const Graph& graph) {
    Graph copy = graph;
    copy.atom_energy = torch::empty_like(graph.atom_energy);
    copy.force = torch::empty_like(graph.force);
    copy.virial = torch::empty_like(graph.virial);
    copy.atom_virial = torch::empty_like(graph.atom_virial);
    return copy;
  }

  // The cell scaled by ``factor``.
  std::vector<double> scaled_box(const double factor) const {
    std::vector<double> cell = box;
    for (double& entry : cell) {
      entry *= factor;
    }
    return cell;
  }

  // Enqueues on the current stream an evaluation of ``graph`` through
  // compute_canonical_graph_gpu, in the cell ``cell`` (null for a
  // non-periodic system), into outputs reset to NaN; ``stream`` is that
  // stream, or null, with which the call waits for it before returning.
  // Without ``source_csr`` the call passes neither the source CSR nor the
  // per-atom virial.
  void enqueue(Graph& graph,
               const int nloc,
               const double* cell,
               void* stream,
               const bool source_csr = true) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    graph.atom_energy.fill_(nan);
    graph.force.fill_(nan);
    graph.virial.fill_(nan);
    graph.atom_virial.fill_(nan);
    const deepmd::CanonicalGraphTensorPack& compact = graph.tensors;
    dp.compute_canonical_graph_gpu(
        graph.atom_energy.data_ptr<double>(), graph.force.data_ptr<double>(),
        graph.virial.data_ptr<double>(),
        source_csr ? graph.atom_virial.data_ptr<double>() : nullptr,
        compact.atype.data_ptr<std::int64_t>(), compact.source.data_ptr(),
        deepmd::canonical_index_width(graph.nodes),
        compact.edge_vec.data_ptr<float>(),
        compact.destination_row_ptr.data_ptr<std::int64_t>(),
        source_csr ? compact.source_row_ptr.data_ptr<std::int64_t>() : nullptr,
        source_csr ? compact.source_order.data_ptr<std::int64_t>() : nullptr,
        graph.coord.data_ptr<double>(), /*world=*/nullptr, /*halo=*/nullptr,
        cell, nloc, graph.nodes, compact.source.size(0), stream);
  }

  // The atomic energies, forces and virial of an evaluation of ``graph`` on
  // the host, the forces folded onto the owners of the nodes.
  static Results collect(const Graph& graph,
                         const int nloc,
                         const torch::Tensor& atom_energy,
                         const torch::Tensor& force,
                         const torch::Tensor& virial) {
    const auto host_vector = [](const torch::Tensor& tensor) {
      const torch::Tensor values = tensor.cpu().contiguous();
      return std::vector<double>(values.data_ptr<double>(),
                                 values.data_ptr<double>() + values.numel());
    };
    Results results;
    results.atom_energy = host_vector(atom_energy);
    results.virial = host_vector(virial);
    const std::vector<double> node_force = host_vector(force);
    results.force.assign(3 * std::size_t(nloc), 0.0);
    for (int node = 0; node < graph.nodes; ++node) {
      for (int dd = 0; dd < 3; ++dd) {
        results.force[3 * graph.owner[node] + dd] += node_force[3 * node + dd];
      }
    }
    return results;
  }

  // Evaluates ``graph`` on the current stream, in the cell ``cell`` (null for
  // a non-periodic system), with or without the source CSR.
  Results evaluate(Graph& graph,
                   const int nloc,
                   const double* cell,
                   const bool source_csr = true) {
    const std::int64_t allocations = device_allocations();
    enqueue(graph, nloc, cell, /*stream=*/nullptr, source_csr);
    const std::int64_t allocated = device_allocations() - allocations;
    Results results =
        collect(graph, nloc, graph.atom_energy, graph.force, graph.virial);
    results.allocations = allocated;
    return results;
  }

  // Agreement of an evaluation with the reference of a section.
  void expect_reference(const Results& results, const char* section) const {
    LongRangeRef<double> expected;
    expected.load(ref, section);
    double energy = 0.0;
    for (const double value : results.atom_energy) {
      energy += value;
    }
    expected.check(energy, results.force, results.virial, 1e-4);
  }

  // Evaluates the folded graph of the system, periodic in its cell or not,
  // with the source CSR and then without it, which declines the per-atom
  // virial alone: the energies, forces and virial agree bit for bit, and the
  // evaluations without it are captured and replayed.
  void expect_the_source_csr_optional(const bool periodic) {
    const int nloc = static_cast<int>(atype.size());
    std::vector<std::vector<int>> nlist;
    std::vector<double> coord_ext = coord;
    std::vector<int> atype_ext = atype;
    std::vector<int> mapping(nloc);
    for (int ii = 0; ii < nloc; ++ii) {
      mapping[ii] = ii;
    }
    if (periodic) {
      _build_nlist<double>(nlist, coord_ext, atype_ext, mapping, coord, atype,
                           box, static_cast<float>(dp.cutoff()));
    } else {
      nlist = nopbc_nlist(coord, dp.cutoff());
    }
    Graph graph =
        build_graph(nlist, coord_ext, atype_ext, mapping, nloc, /*fold=*/true);
    const double* cell = periodic ? box.data() : nullptr;
    const Results with_csr = evaluate(graph, nloc, cell);
    expect_reference(with_csr, periodic ? "periodic" : "default");
    for (int call = 0; call < 3; ++call) {
      const Results without = evaluate(graph, nloc, cell, /*source_csr=*/false);
      const std::string what =
          "call " + std::to_string(call) + " without the source CSR";
      EXPECT_EQ(without.atom_energy, with_csr.atom_energy) << what;
      EXPECT_EQ(without.force, with_csr.force) << what;
      EXPECT_EQ(without.virial, with_csr.virial) << what;
      EXPECT_EQ(without.allocations == 0, call == 2)
          << what << ": " << without.allocations << " device allocations";
    }
  }
};

TEST_F(TestInferDeepPotDpa4cLongRangeDevice, cluster_is_replayed) {
  ASSERT_NO_FATAL_FAILURE(load(kCompressedModelPath, kCompressedRefPath));
  if (IsSkipped()) {
    return;
  }
  const int nloc = static_cast<int>(atype.size());
  std::vector<int> mapping(nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    mapping[ii] = ii;
  }
  Graph graph = build_graph(nopbc_nlist(coord, dp.cutoff()), coord, atype,
                            mapping, nloc, /*fold=*/true);
  ASSERT_EQ(graph.nodes, nloc);
  // Eager, captured, and replayed from the third call on.
  const Results eager = evaluate(graph, nloc, nullptr);
  expect_reference(eager, "default");
  EXPECT_GT(eager.allocations, 0);
  for (int call = 1; call < 4; ++call) {
    const Results again = evaluate(graph, nloc, nullptr);
    EXPECT_EQ(again.atom_energy, eager.atom_energy) << "call " << call;
    EXPECT_EQ(again.force, eager.force) << "call " << call;
    EXPECT_EQ(again.virial, eager.virial) << "call " << call;
    EXPECT_EQ(again.allocations == 0, call > 1)
        << "call " << call << ": " << again.allocations
        << " device allocations";
  }
  // The positions are part of the key of the replay: the same values at
  // another address are evaluated anew.
  graph.coord = graph.coord.clone();
  const Results moved = evaluate(graph, nloc, nullptr);
  EXPECT_EQ(moved.atom_energy, eager.atom_energy);
  EXPECT_EQ(moved.force, eager.force);
  EXPECT_GT(moved.allocations, 0);
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice, periodic_cell) {
  ASSERT_NO_FATAL_FAILURE(
      load(kPeriodicCompressedModelPath, kPeriodicCompressedRefPath));
  if (IsSkipped()) {
    return;
  }
  std::vector<std::vector<int>> nlist;
  std::vector<double> coord_ext;
  std::vector<int> atype_ext, mapping;
  _build_nlist<double>(nlist, coord_ext, atype_ext, mapping, coord, atype, box,
                       static_cast<float>(dp.cutoff()));
  const int nloc = static_cast<int>(atype.size());
  // At the mesh spacing of the model, the mesh of the cell has 40 points
  // along every lattice vector, as it has for the cell strained by 1%, while
  // the cell stretched by 10% has a mesh of 42, 42 and 48 points.
  const std::vector<double> strained = scaled_box(1.01);
  const std::vector<double> stretched = scaled_box(1.1);
  const auto expect_equal = [](const Results& actual, const Results& expected,
                               const bool replayed, const std::string& what) {
    EXPECT_EQ(actual.atom_energy, expected.atom_energy) << what;
    EXPECT_EQ(actual.force, expected.force) << what;
    EXPECT_EQ(actual.virial, expected.virial) << what;
    EXPECT_EQ(actual.allocations == 0, replayed)
        << what << ": " << actual.allocations << " device allocations";
  };

  // The folded graph: the strained cell is evaluated eagerly, and the first
  // cell, under the same key, is captured and replayed. The strained cell is
  // then replayed at once, since its mesh keeps the size of the capture.
  Graph graph = build_graph(nlist, coord_ext, atype_ext, mapping, nloc, true);
  ASSERT_EQ(graph.nodes, nloc);
  const Results strained_eager = evaluate(graph, nloc, strained.data());
  EXPECT_GT(strained_eager.allocations, 0);
  const Results first = evaluate(graph, nloc, box.data());
  expect_reference(first, "periodic");
  EXPECT_GT(first.allocations, 0);
  EXPECT_NE(first.atom_energy, strained_eager.atom_energy);
  expect_equal(evaluate(graph, nloc, box.data()), first, true, "replay");
  expect_equal(evaluate(graph, nloc, strained.data()), strained_eager, true,
               "replay in the strained cell");
  expect_equal(evaluate(graph, nloc, box.data()), first, true,
               "replay back in the first cell");

  // A mesh of another size is evaluated eagerly until it has held for 64
  // calls, then once more under its new key, captured at the 66th call and
  // replayed from the 67th on.
  const Results stretched_eager = evaluate(graph, nloc, stretched.data());
  EXPECT_GT(stretched_eager.allocations, 0);
  EXPECT_NE(stretched_eager.atom_energy, first.atom_energy);
  for (int call = 2; call <= 67; ++call) {
    expect_equal(evaluate(graph, nloc, stretched.data()), stretched_eager,
                 call == 67,
                 "call " + std::to_string(call) + " in the stretched cell");
  }

  // The unfolded graph has halo nodes and is evaluated eagerly.
  Graph unfolded =
      build_graph(nlist, coord_ext, atype_ext, mapping, nloc, false);
  ASSERT_EQ(unfolded.nodes, static_cast<int>(atype_ext.size()));
  const Results unfolded_first = evaluate(unfolded, nloc, box.data());
  expect_reference(unfolded_first, "periodic");
  for (int call = 1; call < 3; ++call) {
    expect_equal(evaluate(unfolded, nloc, box.data()), unfolded_first, false,
                 "call " + std::to_string(call) + " of the unfolded graph");
  }
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       a_new_cell_waits_for_the_evaluations) {
  ASSERT_NO_FATAL_FAILURE(
      load(kPeriodicCompressedModelPath, kPeriodicCompressedRefPath));
  if (IsSkipped()) {
    return;
  }
  std::vector<std::vector<int>> nlist;
  std::vector<double> coord_ext;
  std::vector<int> atype_ext, mapping;
  _build_nlist<double>(nlist, coord_ext, atype_ext, mapping, coord, atype, box,
                       static_cast<float>(dp.cutoff()));
  const int nloc = static_cast<int>(atype.size());
  // The strained cell keeps the mesh of the cell.
  const std::vector<double> strained = scaled_box(1.01);
  // Three graphs over the same inputs with outputs of their own: every call
  // changes the key of the replay, so that every evaluation runs eagerly and
  // no capture or release of a graph waits for the device.
  Graph held_graph =
      build_graph(nlist, coord_ext, atype_ext, mapping, nloc, /*fold=*/true);
  Graph same_graph = with_own_outputs(held_graph);
  Graph strained_graph = with_own_outputs(held_graph);
  const c10::cuda::CUDAStream held =
      c10::cuda::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
  const c10::cuda::CUDAStream other =
      c10::cuda::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
  ASSERT_NE(held.stream(), other.stream());
  // The cell on a held stream, the same cell on another stream, then the
  // strained cell on that stream, each evaluation followed by copies of its
  // outputs on its stream.
  const auto run = [&](const bool hold) {
    std::vector<torch::Tensor> copies;
    const auto run_on = [&](Graph& graph, const std::vector<double>& cell,
                            const c10::cuda::CUDAStream& stream) {
      const c10::cuda::CUDAStreamGuard guard(stream);
      enqueue(graph, nloc, cell.data(), stream.stream());
      for (const torch::Tensor& output :
           {graph.atom_energy, graph.force, graph.virial}) {
        copies.push_back(output.clone());
      }
    };
    if (hold) {
      const c10::cuda::CUDAStreamGuard guard(held);
      at::cuda::sleep(kHoldCycles);
    }
    run_on(held_graph, box, held);
    run_on(same_graph, box, other);
    run_on(strained_graph, strained, other);
    torch::cuda::synchronize();
    return copies;
  };
  // The first round runs the one-time work of the program. In the second,
  // the held stream runs its evaluation after the strained cell has been
  // handed over, and that call writes the cell only once the evaluations
  // before it, the held one included, have read it.
  run(/*hold=*/false);
  const std::vector<torch::Tensor> copies = run(/*hold=*/true);
  const Results first = evaluate(held_graph, nloc, box.data());
  expect_reference(first, "periodic");
  const Results first_strained = evaluate(held_graph, nloc, strained.data());
  const auto expect_equal = [&](const Graph& graph, const std::size_t at,
                                const Results& expected,
                                const std::string& what) {
    const Results actual =
        collect(graph, nloc, copies[at], copies[at + 1], copies[at + 2]);
    EXPECT_EQ(actual.atom_energy, expected.atom_energy) << what;
    EXPECT_EQ(actual.force, expected.force) << what;
    EXPECT_EQ(actual.virial, expected.virial) << what;
  };
  expect_equal(held_graph, 0, first, "the cell on the held stream");
  expect_equal(same_graph, 3, first, "the cell on the other stream");
  expect_equal(strained_graph, 6, first_strained,
               "the strained cell on the other stream");
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       the_source_csr_is_optional_in_a_cluster) {
  ASSERT_NO_FATAL_FAILURE(load(kCompressedModelPath, kCompressedRefPath));
  if (IsSkipped()) {
    return;
  }
  expect_the_source_csr_optional(/*periodic=*/false);
}

TEST_F(TestInferDeepPotDpa4cLongRangeDevice,
       the_source_csr_is_optional_in_a_cell) {
  ASSERT_NO_FATAL_FAILURE(
      load(kPeriodicCompressedModelPath, kPeriodicCompressedRefPath));
  if (IsSkipped()) {
    return;
  }
  expect_the_source_csr_optional(/*periodic=*/true);
}
#endif
