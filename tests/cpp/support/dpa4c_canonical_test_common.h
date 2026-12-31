// SPDX-License-Identifier: LGPL-3.0-or-later
// Compare device-resident DPA4 and DPA4C graphs with host inference
// through the C++ and C wrapper APIs.
#pragma once

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "canonical_graph_fixture.h"
#include "expected_ref.h"
#include "test_utils.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/Sleep.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <condition_variable>
#include <mutex>
#include <thread>
#endif

namespace deepmd_test {
namespace dpa4c_canonical {

// The alternate state differs from the stored charge and multiplicity.
const std::vector<double> kOtherChargeSpin = {1.0, 2.0};

// Tolerance relative to the largest magnitude of an output. The fixtures are
// fp32 inside; the references come from the Python inference of the same
// archives on graphs of another edge order.
constexpr double kReferenceTolerance = 1e-5;

// Uniform strain of the system between two evaluations of one graph. Every
// atom keeps its fractional coordinates, and so its cell of the neighbor
// search, and every distance changes by far less than its margin to the
// cutoff, so the graph keeps its edges and their order while every edge
// vector changes.
constexpr double kStrain = 1e-4;

/// The energy model, evaluated through the DeepPot interface ``DP``. The
/// fused DPA4C operators read the source CSR for the per-atom virial alone
/// and reproduce an evaluation bitwise.
template <class DP, class ErrorType>
struct Potential {
  using Evaluator = DP;
  using Error = ErrorType;
  static constexpr bool kSpin = false;
  static constexpr bool kSourceCsrOptional = true;
  static constexpr bool kReproducible = true;
  static constexpr const char* kName = "Potential";
  static constexpr const char* kModelPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical.pt2";
  static constexpr const char* kRefPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical.expected";
};

/// The native-spin model, evaluated through the DeepSpin interface ``DS``.
template <class DS, class ErrorType>
struct Spin {
  using Evaluator = DS;
  using Error = ErrorType;
  static constexpr bool kSpin = true;
  static constexpr bool kSourceCsrOptional = true;
  static constexpr bool kReproducible = true;
  static constexpr const char* kName = "Spin";
  static constexpr const char* kModelPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical_spin.pt2";
  static constexpr const char* kRefPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical_spin.expected";
};

/// Two-block counterparts whose intermediate features require halo exchange.
template <class DP, class ErrorType>
struct MultiblockPotential : Potential<DP, ErrorType> {
  static constexpr const char* kModelPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical_multiblock.pt2";
  static constexpr const char* kRefPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical_multiblock.expected";
};

template <class DS, class ErrorType>
struct MultiblockSpin : Spin<DS, ErrorType> {
  static constexpr const char* kModelPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical_spin_multiblock.pt2";
  static constexpr const char* kRefPath =
      DP_TEST_MODELS "/deeppot_dpa4c_canonical_spin_multiblock.expected";
};

/// DPA4 counterparts of two blocks, whose graph forward evaluates the compact
/// canonical graph: it reads the charge/spin condition as an input, the
/// features of halo nodes through the border plan, and the source CSR for
/// every force. Its scatter additions accumulate in an order that varies
/// between evaluations, so two evaluations of one graph agree up to rounding.
template <class DP, class ErrorType>
struct Dpa4Potential : Potential<DP, ErrorType> {
  static constexpr bool kSourceCsrOptional = false;
  static constexpr bool kReproducible = false;
  static constexpr const char* kName = "Dpa4Potential";
  static constexpr const char* kModelPath =
      DP_TEST_MODELS "/deeppot_dpa4_canonical.pt2";
  static constexpr const char* kRefPath =
      DP_TEST_MODELS "/deeppot_dpa4_canonical.expected";
};

template <class DS, class ErrorType>
struct Dpa4Spin : Spin<DS, ErrorType> {
  static constexpr bool kSourceCsrOptional = false;
  static constexpr bool kReproducible = false;
  static constexpr const char* kName = "Dpa4Spin";
  static constexpr const char* kModelPath =
      DP_TEST_MODELS "/deeppot_dpa4_canonical_spin.pt2";
  static constexpr const char* kRefPath =
      DP_TEST_MODELS "/deeppot_dpa4_canonical_spin.expected";
};

/// Names the instantiations of the cases by their model.
struct CaseNames {
  template <class Case>
  static std::string GetName(int) {
    return Case::kName;
  }
};

/// A configuration of the system: coordinates, magnetic moments (empty for
/// the energy model), atom types and cell.
struct Configuration {
  std::vector<double> coord;
  std::vector<double> spin;
  std::vector<int> atype;
  std::vector<double> box;
};

/// Results of one evaluation, on the host. An output the evaluation was not
/// asked for, or that the model does not produce, is empty.
struct Results {
  std::vector<double> atom_energy;
  std::vector<double> force;
  std::vector<double> force_mag;
  std::vector<double> virial;
  std::vector<double> atom_virial;
};

/// Largest absolute difference of two equally long arrays, NaN when an entry
/// of either is NaN.
inline double max_difference(const std::vector<double>& actual,
                             const std::vector<double>& expected) {
  EXPECT_EQ(actual.size(), expected.size());
  double difference = 0.0;
  for (std::size_t ii = 0; ii < std::min(actual.size(), expected.size());
       ++ii) {
    const double entry = std::abs(actual[ii] - expected[ii]);
    if (std::isnan(entry)) {
      return entry;
    }
    difference = std::max(difference, entry);
  }
  return difference;
}

/// Largest magnitude of an array.
inline double largest(const std::vector<double>& values) {
  double magnitude = 0.0;
  for (const double value : values) {
    magnitude = std::max(magnitude, std::abs(value));
  }
  return magnitude;
}

#ifdef DEEPMD_TORCH_HAS_CUDA
/// A CUDA graph capture that another thread holds open on a stream of its own
/// from construction until ``close``.
class CaptureElsewhere {
 public:
  CaptureElsewhere() : thread_([this] { hold(); }) {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return open_; });
  }
  ~CaptureElsewhere() { close(); }

  /// End the capture and return the status with which it ended:
  /// ``cudaSuccess`` unless something invalidated it while it was open.
  cudaError_t close() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      closing_ = true;
    }
    changed_.notify_all();
    if (thread_.joinable()) {
      thread_.join();
    }
    return status_;
  }

 private:
  void hold() {
    const c10::cuda::CUDAStream stream =
        c10::cuda::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
    const cudaError_t begun = cudaStreamBeginCapture(
        stream.stream(), cudaStreamCaptureModeThreadLocal);
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      open_ = true;
    }
    changed_.notify_all();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      changed_.wait(lock, [this] { return closing_; });
    }
    cudaGraph_t graph = nullptr;
    status_ = begun == cudaSuccess
                  ? cudaStreamEndCapture(stream.stream(), &graph)
                  : begun;
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
    // A failed capture leaves its error for the next query of this thread.
    cudaGetLastError();
  }

  std::mutex mutex_;
  std::condition_variable changed_;
  bool open_ = false;
  bool closing_ = false;
  cudaError_t status_ = cudaSuccess;
  // Declared last, so that the thread starts after the members it uses.
  std::thread thread_;
};
#endif

/// A compact canonical graph on the device, with the owner of each node
/// and, for the spin model, the moment of each node.
struct Graph {
  deepmd::runtime::CanonicalGraphTensorPack tensors;
  torch::Tensor spin;
  std::vector<int> owner;
};

// The source CSR describes graph connectivity independently of which
// virials the caller stores.
struct Virials {
  bool total = true;
  bool atomic = true;
};

struct Outputs {
  torch::Tensor atom_energy, force, force_mag, virial, atom_virial;
};

/// The device-resident entry point of the model of ``Case``.
template <class Case>
class TestInferDpa4cCanonical : public ::testing::Test {
 protected:
  using Evaluator = typename Case::Evaluator;

  Configuration system;
  int natoms = 0;
  Evaluator dp;
  ExpectedRef ref;
  Results host;

  Graph graph;
  Outputs out;

  int nodes() const { return graph.tensors.atype.size(0); }

  void SetUp() override {
    if (!torch::cuda::is_available()) {
      GTEST_SKIP() << "Compact canonical inference requires a CUDA device";
    }
#ifndef DEEPMD_TORCH_HAS_CUDA
    GTEST_SKIP() << "Compact canonical inference requires CUDA operators";
#endif
    dp.init(Case::kModelPath);
    ASSERT_TRUE(dp.uses_canonical_graph_inference());
    if constexpr (!Case::kSpin) {
      ASSERT_FALSE(dp.has_long_range());
    }
    ref.load(Case::kRefPath);
    system.coord = ref.get<double>("system", "coord");
    system.box = ref.get<double>("system", "box");
    if constexpr (Case::kSpin) {
      system.spin = ref.get<double>("system", "spin");
    }
    system.atype = ref.get<int>("system", "atype");
    natoms = static_cast<int>(system.atype.size());
    host = compute_host(dp, system);

    use_graph(build_graph(system, /*fold=*/true));
    // One rank folds the ghost atoms onto their owners: no halo node.
    ASSERT_EQ(nodes(), natoms);
    // Some cases evaluate on a caller's stream, which is ordered after none
    // of the work that built the graph.
    torch::cuda::synchronize();
  }

  /// Results of the host entry points of ``model`` for a configuration.
  static Results compute_host(Evaluator& model, const Configuration& config) {
    Results results;
    double energy = 0.0;
    if constexpr (Case::kSpin) {
      model.compute(energy, results.force, results.force_mag, results.virial,
                    results.atom_energy, results.atom_virial, config.coord,
                    config.spin, config.atype, config.box);
    } else {
      model.compute(energy, results.force, results.virial, results.atom_energy,
                    results.atom_virial, config.coord, config.atype,
                    config.box);
    }
    const auto& sites = results.atom_energy;
    EXPECT_NEAR(energy, std::accumulate(sites.begin(), sites.end(), 0.0),
                kReferenceTolerance * largest(sites));
    return results;
  }

  /// Agreement of the host entry points with the references of a section.
  void expect_reference(const Results& results, const std::string& section) {
    const auto expect_close = [&](const std::vector<double>& actual,
                                  const char* key) {
      const std::vector<double> expected = ref.get<double>(section, key);
      EXPECT_LE(max_difference(actual, expected),
                kReferenceTolerance * largest(expected))
          << section << ": " << key;
    };
    expect_close(results.atom_energy, "expected_e");
    expect_close(results.force, "expected_f");
    expect_close(results.virial, "expected_tot_v");
    expect_close(results.atom_virial, "expected_atom_v");
    if constexpr (Case::kSpin) {
      expect_close(results.force_mag, "expected_fm");
    }
  }

  static double tolerance(const std::vector<double>& expected) {
    return Case::kReproducible ? 0.0 : kReferenceTolerance * largest(expected);
  }

  /// Agreement of an evaluation with the host entry points over the outputs
  /// it was asked for: exact for an archive that reproduces its evaluations,
  /// and up to the rounding of the summation order otherwise. NaN, the value
  /// of an unwritten output, never agrees.
  static void expect_agreement(const Results& actual,
                               const Results& expected,
                               const std::string& what) {
    const auto expect_close = [&](const std::vector<double>& actual_values,
                                  const std::vector<double>& expected_values,
                                  const char* output) {
      EXPECT_LE(max_difference(actual_values, expected_values),
                tolerance(expected_values))
          << what << ": " << output;
    };
    expect_close(actual.atom_energy, expected.atom_energy, "atom energy");
    expect_close(actual.force, expected.force, "force");
    expect_close(actual.force_mag, expected.force_mag, "magnetic force");
    if (!actual.virial.empty()) {
      expect_close(actual.virial, expected.virial, "virial");
    }
    if (!actual.atom_virial.empty()) {
      expect_close(actual.atom_virial, expected.atom_virial, "atom virial");
    }
  }

  /// Compare an extended graph after folding ghost forces onto their owners.
  void expect_folded(const Results& actual) {
    const auto check_nodes = [&](const std::vector<double>& values,
                                 const std::vector<double>& expected,
                                 int width) {
      std::vector<double> folded;
      ASSERT_NO_FATAL_FAILURE(
          fold_back(folded, values, graph.owner, natoms, nodes(), width));
      EXPECT_LE(max_difference(folded, expected),
                kReferenceTolerance * largest(expected));
    };
    EXPECT_LE(max_difference(actual.atom_energy, host.atom_energy),
              kReferenceTolerance * largest(host.atom_energy));
    check_nodes(actual.force, host.force, 3);
    check_nodes(actual.atom_virial, host.atom_virial, 9);
    EXPECT_LE(max_difference(actual.virial, host.virial),
              kReferenceTolerance * largest(host.virial));
    if constexpr (Case::kSpin) {
      check_nodes(actual.force_mag, host.force_mag, 3);
    }
  }

  /// The compact canonical graph that the host entry points build for a
  /// configuration, on the device. A folded graph holds the local atoms
  /// alone, as one rank builds it; an unfolded one gives every ghost atom a
  /// node of its own, as domain decomposition does, which carries the moment
  /// of its owner.
  Graph build_graph(const Configuration& config,
                    const bool fold,
                    double skin = 0) const {
    PeriodicNeighbors<double> input(config.coord, config.atype, config.box,
                                    static_cast<float>(dp.cutoff() + skin));
    const torch::Device device(torch::kCUDA, 0);
    Graph result;
    result.tensors =
        canonical_graph(input.neighbors, input.coord, input.types,
                        input.mapping, natoms, dp.cutoff(), fold, device);
    const auto& compact = result.tensors;
    result.owner = std::move(input.mapping);
    result.owner.resize(compact.atype.size(0));
    if constexpr (Case::kSpin) {
      std::vector<float> moments(3 * result.owner.size());
      for (std::size_t node = 0; node < result.owner.size(); ++node) {
        for (int dd = 0; dd < 3; ++dd) {
          moments[3 * node + dd] =
              static_cast<float>(config.spin[3 * result.owner[node] + dd]);
        }
      }
      result.spin =
          torch::from_blob(moments.data(),
                           {static_cast<std::int64_t>(result.owner.size()), 3},
                           torch::TensorOptions().dtype(torch::kFloat32))
              .to(device);
    }
    return result;
  }

  void use_graph(Graph next) {
    graph = std::move(next);
    allocate_outputs();
  }

  /// Allocate outputs for the graph in use, at new addresses while the
  /// previous ones are held elsewhere.
  void allocate_outputs() {
    const auto f64 = graph.tensors.atype.options().dtype(torch::kFloat64);
    out.atom_energy = torch::empty({natoms}, f64);
    out.force = torch::empty({nodes(), 3}, f64);
    if constexpr (Case::kSpin) {
      out.force_mag = torch::empty({nodes(), 3}, f64);
    }
    out.virial = torch::empty({9}, f64);
    out.atom_virial = torch::empty({nodes(), 9}, f64);
  }

  /// Rewrite the inputs of the graph in place with those of another
  /// configuration, whose graph has the same edges in the same order.
  void rewrite_in_place(const Configuration& config) {
    const Graph other = build_graph(config, /*fold=*/true);
    // The unsigned indices are compared as int64, which every comparison
    // kernel supports.
    const auto same = [](const torch::Tensor& left,
                         const torch::Tensor& right) {
      return torch::equal(left.to(torch::kInt64), right.to(torch::kInt64));
    };
    ASSERT_TRUE(same(other.tensors.source, graph.tensors.source));
    ASSERT_TRUE(same(other.tensors.destination_row_ptr,
                     graph.tensors.destination_row_ptr));
    ASSERT_TRUE(
        same(other.tensors.source_row_ptr, graph.tensors.source_row_ptr));
    ASSERT_TRUE(same(other.tensors.source_order, graph.tensors.source_order));
    graph.tensors.edge_vec.copy_(other.tensors.edge_vec);
    graph.tensors.atype.copy_(other.tensors.atype);
    if constexpr (Case::kSpin) {
      graph.spin.copy_(other.spin);
    }
  }

  /// Reset every output to NaN on the current stream, so that an evaluation
  /// that leaves an output unwritten fails the comparison.
  void reset_outputs() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    out.atom_energy.fill_(nan);
    out.force.fill_(nan);
    if constexpr (Case::kSpin) {
      out.force_mag.fill_(nan);
    }
    out.virial.fill_(nan);
    out.atom_virial.fill_(nan);
  }

  /// Enqueue an evaluation of the graph on ``stream``, or on the current
  /// stream when it is null.
  void run_device_entry(Evaluator& model,
                        int local,
                        void* stream,
                        bool source_csr = true,
                        Virials virials = {},
                        const DP_HaloExchange* halo = nullptr) {
    const auto& compact = graph.tensors;
    const int total = nodes();
    const auto edges = compact.source.size(0);
    double* const atom_energy = out.atom_energy.data_ptr<double>();
    double* const force = out.force.data_ptr<double>();
    double* const total_virial =
        virials.total ? out.virial.data_ptr<double>() : nullptr;
    double* const atom_virial =
        virials.atomic ? out.atom_virial.data_ptr<double>() : nullptr;
    const auto* const atype = compact.atype.data_ptr<std::int64_t>();
    const auto* const source = compact.source.data_ptr();
    const float* const edge_vec = compact.edge_vec.data_ptr<float>();
    const auto* const destination_row_ptr =
        compact.destination_row_ptr.data_ptr<std::int64_t>();
    const std::int64_t* const source_row_ptr =
        source_csr ? compact.source_row_ptr.data_ptr<std::int64_t>() : nullptr;
    const std::int64_t* const source_order =
        source_csr ? compact.source_order.data_ptr<std::int64_t>() : nullptr;
    if constexpr (Case::kSpin) {
      model.compute_canonical_graph_gpu(
          atom_energy, force, out.force_mag.data_ptr<double>(), total_virial,
          atom_virial, atype, source, deepmd::canonical_index_width(total),
          edge_vec, destination_row_ptr, source_row_ptr, source_order,
          graph.spin.data_ptr<float>(), /*world=*/nullptr, halo, local, total,
          edges, stream);
    } else {
      model.compute_canonical_graph_gpu(
          atom_energy, force, total_virial, atom_virial, atype, source,
          deepmd::canonical_index_width(total), edge_vec, destination_row_ptr,
          source_row_ptr, source_order,
          /*d_coord=*/nullptr, /*world=*/nullptr, halo,
          /*box=*/nullptr, local, total, edges, stream);
    }
  }

  /// The outputs an evaluation was asked for, copied to the host on the
  /// current stream.
  Results read_back(Virials virials = {}) const {
    Results results;
    results.atom_energy = host_vector(out.atom_energy);
    results.force = host_vector(out.force);
    if constexpr (Case::kSpin) {
      results.force_mag = host_vector(out.force_mag);
    }
    if (virials.total) {
      results.virial = host_vector(out.virial);
    }
    if (virials.atomic) {
      results.atom_virial = host_vector(out.atom_virial);
    }
    return results;
  }

  /// Evaluate the graph on the current stream, with the halo exchange
  /// ``halo`` of a graph with halo nodes.
  Results evaluate(const bool source_csr = true,
                   Virials virials = {},
                   const DP_HaloExchange* halo = nullptr) {
    reset_outputs();
    run_device_entry(dp, natoms, nullptr, source_csr, virials, halo);
    return read_back(virials);
  }

  void check_replay(const std::string& label,
                    int calls,
                    bool source_csr = true,
                    Virials virials = {}) {
    for (int call = 0; call < calls; ++call) {
      SCOPED_TRACE(label + " call " + std::to_string(call));
      Results actual;
      const auto events =
          observe_graph([&] { actual = evaluate(source_csr, virials); });
      EXPECT_EQ(events.replays, call == 0 ? 0 : 1);
      expect_agreement(actual, host, label);
    }
  }

  /// The halo exchange of an unfolded graph within this rank: one swap that
  /// fills every halo node, after the owned ones, from the node of its owner.
  /// ``plan`` points into the instance, which must outlive its use.
  struct SelfExchange {
    int rank = 0;
    int halo_nodes = 0;
    int first = 0;
    torch::Tensor send_list;

    DP_HaloExchange plan() const {
      return {1,
              &rank,
              &rank,
              &halo_nodes,
              &halo_nodes,
              &first,
              send_list.data_ptr<int>()};
    }
  };

  /// The self exchange of the halo nodes of ``graph``, the graph in use.
  SelfExchange self_exchange() const {
    SelfExchange exchange;
    exchange.halo_nodes = nodes() - natoms;
    exchange.first = natoms;
    const std::vector<int> owners(graph.owner.begin() + natoms,
                                  graph.owner.end());
    exchange.send_list =
        torch::tensor(owners, torch::TensorOptions().dtype(torch::kInt32))
            .to(graph.tensors.atype.device());
    return exchange;
  }

  void check_halo(const SelfExchange& exchange, int calls) {
    const auto plan = exchange.plan();
    const bool exchanges = dp.canonical_graph_requires_halo();
    for (int call = 0; call < calls; ++call) {
      SCOPED_TRACE(call);
      expect_folded(evaluate(true, {}, exchanges ? &plan : nullptr));
    }
    // Rejection leaves a diagnostic on the C handle.
    EXPECT_THROW(run_device_entry(dp, natoms, nullptr, true, {},
                                  exchanges ? nullptr : &plan),
                 typename Case::Error);
  }
};

TYPED_TEST_SUITE_P(TestInferDpa4cCanonical);

TYPED_TEST_P(TestInferDpa4cCanonical, output_layouts_and_replay) {
  this->expect_reference(this->host, "default_state");
  this->check_replay("initial outputs", 3);

  // Changing output addresses invalidates the captured graph. Keep the
  // original buffers alive and return to them after the replacement.
  const auto first = this->out;
  this->allocate_outputs();
  ASSERT_NE(this->out.force.data_ptr(), first.force.data_ptr());
  this->check_replay("replacement outputs", 3);
  this->out = first;
  this->check_replay("original outputs", 3);
  this->check_replay("atomic virial only", 3, true, {false, true});

  // A rejected call leaves an error on the C handle.
  ASSERT_EQ(this->dp.canonical_graph_requires_source_csr(),
            !TypeParam::kSourceCsrOptional);
  constexpr bool source_csr = !TypeParam::kSourceCsrOptional;
  this->check_replay("total virial only", 3, source_csr, {true, false});
  if constexpr (TypeParam::kSourceCsrOptional && !TypeParam::kSpin) {
    this->check_replay("forces without virials", 3, false, {false, false});
  }
  // A missing source view is invalid for an atomic virial request even
  // when the model can compute forces without it.
  EXPECT_THROW(this->evaluate(false, {true, TypeParam::kSourceCsrOptional}),
               typename TypeParam::Error);
}

TYPED_TEST_P(TestInferDpa4cCanonical, a_caller_stream_orders_the_evaluation) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  // The outputs are reset and read back on the caller's stream alone, after
  // the stream is held back, while the current stream of the thread stays
  // another one. A replay enqueued anywhere but on the caller's stream
  // finishes before the reset and reads back as NaN.
  const c10::cuda::CUDAStream stream =
      c10::cuda::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
  for (int call = 0; call < 3; ++call) {
    {
      const c10::cuda::CUDAStreamGuard guard(stream);
      at::cuda::sleep(kHoldCycles);
      this->reset_outputs();
    }
    const auto events = observe_graph([&] {
      this->run_device_entry(this->dp, this->natoms, stream.stream());
    });
    EXPECT_EQ(events.replays, call == 0 ? 0 : 1);
    const c10::cuda::CUDAStreamGuard guard(stream);
    this->expect_agreement(
        this->read_back(), this->host,
        "call " + std::to_string(call) + " on a caller stream");
  }
#else
  GTEST_SKIP() << "This case requires the PyTorch CUDA stream API";
#endif
}

TYPED_TEST_P(TestInferDpa4cCanonical, a_replay_reads_the_inputs_in_place) {
  // The system is strained, as a barostat rescales it between two neighbor
  // list rebuilds of an MD run, then the types of the atoms change, and for
  // the spin model then the moments. Each configuration is rewritten into the
  // graph in place, so that its evaluations replay the graph captured for
  // the first one.
  std::vector<Configuration> steps(1, this->system);
  for (double& value : steps[0].coord) {
    value *= 1.0 + kStrain;
  }
  for (double& value : steps[0].box) {
    value *= 1.0 + kStrain;
  }
  steps.push_back(steps[0]);
  for (int& type : steps[1].atype) {
    type = 1 - type;
  }
  if constexpr (TypeParam::kSpin) {
    steps.push_back(steps[1]);
    for (double& moment : steps[2].spin) {
      moment = -0.5 * moment;
    }
  }

  this->check_replay("warmup and capture", 2);
  Results previous = this->host;
  for (std::size_t step = 0; step < steps.size(); ++step) {
    const Results expected = this->compute_host(this->dp, steps[step]);
    // Each change must alter the results, or a replay that read the inputs
    // of the capture would still match.
    const auto changed = [&](const auto& before, const auto& after) {
      return max_difference(before, after) > this->tolerance(after);
    };
    ASSERT_TRUE(changed(previous.atom_energy, expected.atom_energy) ||
                changed(previous.force, expected.force) ||
                changed(previous.force_mag, expected.force_mag))
        << "step " << step;
    ASSERT_NO_FATAL_FAILURE(this->rewrite_in_place(steps[step]));
    for (int call = 0; call < 2; ++call) {
      Results actual;
      const auto events = observe_graph([&] { actual = this->evaluate(); });
      EXPECT_EQ(events.replays, 1);
      this->expect_agreement(actual, expected,
                             "replay " + std::to_string(call) + " after step " +
                                 std::to_string(step));
    }
    previous = expected;
  }
}

TYPED_TEST_P(TestInferDpa4cCanonical,
             a_graph_with_halo_nodes_matches_the_host_entry) {
  // Single-block graphs keep a wide halo but filter physical edges at
  // the model cutoff. Multi-block models refresh intermediate features.
  const double skin =
      this->dp.canonical_graph_requires_halo() ? 0. : this->dp.cutoff();
  this->use_graph(this->build_graph(this->system, false, skin));
  ASSERT_GT(this->nodes(), this->natoms);
  const auto exchange = this->self_exchange();
  this->check_halo(exchange, 3);
}

TYPED_TEST_P(TestInferDpa4cCanonical, a_capture_elsewhere_stays_valid) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  // Another thread holds a capture of its own open while this thread replays
  // the graph of one rank and evaluates a graph with halo nodes eagerly, both
  // without a caller's stream. Neither waits for the whole device, which is
  // invalid while a capture is under way and would invalidate that capture.
  this->check_replay("warmup and capture", 2);
  auto halo = this->build_graph(this->system, /*fold=*/false);
  torch::cuda::synchronize();
  CaptureElsewhere capture;
  Results actual;
  const auto events = observe_graph([&] { actual = this->evaluate(); });
  EXPECT_EQ(events.replays, 1);
  this->expect_agreement(actual, this->host, "replay during another capture");
  this->use_graph(std::move(halo));
  const auto exchange = this->self_exchange();
  const DP_HaloExchange plan = exchange.plan();
  const Results eager = this->evaluate(
      true, {}, this->dp.canonical_graph_requires_halo() ? &plan : nullptr);
  EXPECT_EQ(capture.close(), cudaSuccess)
      << "an evaluation invalidated the capture of another thread";
  this->expect_folded(eager);
#else
  GTEST_SKIP() << "This case requires the PyTorch CUDA stream API";
#endif
}

TYPED_TEST_P(TestInferDpa4cCanonical, a_charge_state_reaches_the_replay) {
  // A fresh instance evaluated through the host entry points is the
  // reference under the other state.
  typename TypeParam::Evaluator other;
  other.init(TypeParam::kModelPath);
  other.set_charge_spin(kOtherChargeSpin);
  const Results other_host = this->compute_host(other, this->system);
  ASSERT_GT(max_difference(other_host.atom_energy, this->host.atom_energy),
            this->tolerance(other_host.atom_energy))
      << "the two charge states must differ, or a replay that kept the "
         "constants of the first state would still match";
  this->expect_reference(other_host, "other_state");

  this->check_replay("default state", 3);
#ifdef DEEPMD_TORCH_HAS_CUDA
  // Warm the caller's allocations without capturing a graph. Alternating
  // tally requests changes the replay key but keeps the workspace live,
  // so the pending call is eager and graph retirement cannot mask a missing
  // wait for its completion.
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  this->run_device_entry(other, this->natoms, stream.stream());
  this->run_device_entry(other, this->natoms, stream.stream(), true,
                         {true, false});
  stream.synchronize();
  {
    const c10::cuda::CUDAStreamGuard guard(stream);
    at::cuda::sleep(kHoldCycles);
    this->reset_outputs();
  }
  const auto events = observe_graph(
      [&] { this->run_device_entry(other, this->natoms, stream.stream()); });
  EXPECT_EQ(events.replays, 0);
  EXPECT_FALSE(stream.query());
  other.set_charge_spin({0., 1.});
  EXPECT_TRUE(stream.query());
  this->expect_agreement(this->read_back(), other_host, "pending evaluation");
  this->reset_outputs();
  this->run_device_entry(other, this->natoms, nullptr);
  this->expect_agreement(this->read_back(), this->host, "restored state");

  // Updating the model may wait for its own evaluation. Device-wide
  // synchronization would invalidate a capture on an unrelated stream.
  CaptureElsewhere capture;
#endif
  this->dp.set_charge_spin(kOtherChargeSpin);
#ifdef DEEPMD_TORCH_HAS_CUDA
  EXPECT_EQ(capture.close(), cudaSuccess);
#endif
  this->host = other_host;
  this->check_replay("changed state", 3);
}

REGISTER_TYPED_TEST_SUITE_P(TestInferDpa4cCanonical,
                            output_layouts_and_replay,
                            a_caller_stream_orders_the_evaluation,
                            a_replay_reads_the_inputs_in_place,
                            a_graph_with_halo_nodes_matches_the_host_entry,
                            a_capture_elsewhere_stays_valid,
                            a_charge_state_reaches_the_replay);

template <class Case>
class TestInferDpa4cCanonicalHalo : public TestInferDpa4cCanonical<Case> {};

TYPED_TEST_SUITE_P(TestInferDpa4cCanonicalHalo);

TYPED_TEST_P(TestInferDpa4cCanonicalHalo,
             self_exchange_matches_complete_graph) {
  ASSERT_TRUE(this->dp.canonical_graph_requires_halo());
  this->expect_reference(this->host, "default_state");
  this->use_graph(this->build_graph(this->system, false));
  ASSERT_GT(this->nodes(), this->natoms);
  const auto exchange = this->self_exchange();
  // Generation zero disables caching. A collective plan still requires a
  // communicator, including when all swaps are local.
  auto collective = exchange.plan();
  collective.collective = 1;
  EXPECT_THROW(this->evaluate(true, {}, &collective),
               typename TypeParam::Error);
  this->check_halo(exchange, 2);
}

REGISTER_TYPED_TEST_SUITE_P(TestInferDpa4cCanonicalHalo,
                            self_exchange_matches_complete_graph);

// A single DPA4C block can replay a local row bucket without a transport.
template <class Case>
class TestInferDpa4cCanonicalRows : public TestInferDpa4cCanonical<Case> {};

TYPED_TEST_SUITE_P(TestInferDpa4cCanonicalRows);

TYPED_TEST_P(TestInferDpa4cCanonicalRows, owned_rows_change_within_a_bucket) {
  ASSERT_FALSE(this->dp.canonical_graph_requires_halo());
  this->use_graph(this->build_graph(this->system, false, this->dp.cutoff()));
  const int full = this->natoms;
  deepmd::CanonicalNodeBucket bucket;
  const auto owned_rows = bucket.update(full, this->nodes());
  ASSERT_LT(owned_rows, this->nodes());
  const auto eager = [&](int count) {
    typename TypeParam::Evaluator fresh;
    fresh.init(TypeParam::kModelPath);
    this->reset_outputs();
    this->run_device_entry(fresh, count, nullptr);
    auto result = this->read_back();
    result.atom_energy.resize(count);
    return result;
  };
  const auto large = eager(full);
  const auto small = eager(full - 1);
  const auto empty = eager(0);
  ASSERT_FALSE(empty.atom_virial.empty());
  for (double value : empty.atom_virial) {
    EXPECT_DOUBLE_EQ(value, 0.0);
  }
  ASSERT_GT(max_difference(small.force, large.force), 1e-8);

  for (int call = 0; call < 2; ++call) {
    const auto events =
        observe_graph([&] { this->run_device_entry(this->dp, full, nullptr); });
    EXPECT_EQ(events.launch_rows, owned_rows);
    EXPECT_EQ(events.replays, call);
  }
  for (const int count : {full - 1, full}) {
    this->reset_outputs();
    this->out.atom_energy.fill_(123456.0);
    const auto events = observe_graph(
        [&] { this->run_device_entry(this->dp, count, nullptr); });
    EXPECT_EQ(events.replays, 1);
    auto actual = this->read_back();
    if (count < full) {
      EXPECT_DOUBLE_EQ(actual.atom_energy.at(count), 123456.0);
    }
    actual.atom_energy.resize(count);
    this->expect_agreement(actual, count == full ? large : small,
                           "owned count");
  }
}

REGISTER_TYPED_TEST_SUITE_P(TestInferDpa4cCanonicalRows,
                            owned_rows_change_within_a_bucket);

}  // namespace dpa4c_canonical
}  // namespace deepmd_test
