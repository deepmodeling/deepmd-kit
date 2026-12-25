// SPDX-License-Identifier: LGPL-3.0-or-later
// Shared utilities for pt_expt (.pt2 / AOTInductor) backend classes.
// Provides: the caller-stream scope and the CUDA graph replay of
// device-resident evaluations, JSON parser, ZIP archive reader, type-sorted
// nlist builder, and helpers for the with-comm dual-artifact layout.
#pragma once

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "canonical_graph.h"
#include "common.h"  // for remap_comm_sendlist
#include "errors.h"
#include "neighbor_list.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <optional>
#endif

namespace deepmd {
namespace ptexpt {

/// The ``lower_input_kind`` of an archive whose program reads the compact
/// canonical graph. Its ``canonical_evaluator`` names what evaluates the
/// model: the fused operators of compressed DPA1 (``dpa1``) or compressed
/// DPA4C (``dpa4c``), or the graph forward of the model (``graph``).
constexpr char kCanonicalLowerKind[] = "dpa_canonical";

/** Validate source width before wrapping caller buffers or replaying a graph.
 */
inline void check_canonical_index(const void* source,
                                  DP_CanonicalIndexWidth width,
                                  std::int64_t node_count) {
  if (width != DP_CANONICAL_INDEX32 && width != DP_CANONICAL_INDEX64) {
    throw deepmd_exception("canonical index width must be four or eight bytes");
  }
  if (width == DP_CANONICAL_INDEX32 &&
      canonical_index_width(node_count) != width) {
    throw deepmd_exception("canonical node count requires 64-bit indices");
  }
  if (reinterpret_cast<std::uintptr_t>(source) % width != 0) {
    throw deepmd_exception(
        "canonical source must be aligned to its word width");
  }
}

/// One directed edge: local endpoints and the extended neighbor's coordinates.
struct ReciprocalEdge {
  int center;
  int source;
  int neighbor;
};

/** Match equal-size image lists of opposite directions for one node pair.
 * Displacements are recomputed in double precision from the original
 * coordinates, avoiding edge-sized geometry storage. Their tolerance includes
 * the input rounding of all four coordinates: epsilon(Value) times their
 * absolute values bounds cancellation in two independently rounded images.
 */
template <typename Value>
inline bool reciprocal_images_match(const ReciprocalEdge* forward,
                                    const ReciprocalEdge* reverse,
                                    size_t count,
                                    const std::vector<Value>& coord) {
  const auto opposite = [&](const ReciprocalEdge& a, const ReciprocalEdge& b) {
    for (size_t axis = 0; axis < 3; ++axis) {
      const double ac = coord[3 * static_cast<size_t>(a.center) + axis];
      const double an = coord[3 * static_cast<size_t>(a.neighbor) + axis];
      const double bc = coord[3 * static_cast<size_t>(b.center) + axis];
      const double bn = coord[3 * static_cast<size_t>(b.neighbor) + axis];
      const double av = an - ac, bv = bn - bc;
      if (!std::isfinite(av) || !std::isfinite(bv)) {
        throw deepmd_exception(
            "multi-block DPA4C requires finite edge displacements");
      }
      const double eps = std::numeric_limits<Value>::epsilon();
      const double rounding = eps * std::abs(ac) + eps * std::abs(an) +
                              eps * std::abs(bc) + eps * std::abs(bn);
      if (std::abs(av + bv) >
          2e-6 * (1.0 + std::max(std::abs(av), std::abs(bv))) + rounding) {
        return false;
      }
    }
    return true;
  };
  if (std::equal(forward, forward + count, reverse, opposite)) {
    return true;
  }
  // Tolerance is not a strict ordering. Augmenting paths match images
  // one-to-one even when several candidates fit, preserving multiplicities.
  std::vector<std::vector<size_t>> adjacent(count);
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < count; ++j) {
      if (opposite(forward[i], reverse[j])) {
        adjacent[i].push_back(j);
      }
    }
  }
  std::vector<size_t> owner(count, count);
  std::function<bool(size_t, std::vector<bool>&)> augment =
      [&](size_t node, std::vector<bool>& seen) {
        for (const size_t target : adjacent[node]) {
          if (seen[target]) {
            continue;
          }
          seen[target] = true;
          if (owner[target] == count || augment(owner[target], seen)) {
            owner[target] = node;
            return true;
          }
        }
        return false;
      };
  for (size_t node = 0; node < count; ++node) {
    std::vector<bool> seen(count, false);
    if (!augment(node, seen)) {
      return false;
    }
  }
  return true;
}

/** Check the global reverse-edge contract at a single-domain list rebuild.
 * Each edge stores only three node indices. One sort groups unordered local
 * node pairs and separates their two directions. Equal direction counts and
 * a one-to-one displacement match establish reciprocity, including duplicate
 * periodic images. Self-image edges match against their own negated group.
 * The topology builder validates the local-owner mapping before this check.
 * Domain-decomposed lists are checked by their producer across ranks instead.
 */
template <typename Value>
inline void check_reciprocal_nlist(const std::vector<std::vector<int>>& nlist,
                                   const std::vector<int>& centers,
                                   const std::vector<std::int64_t>& mapping,
                                   const std::vector<Value>& coord,
                                   int nloc,
                                   int nall) {
  size_t capacity = 0;
  for (size_t row = 0; row < nlist.size() && row < centers.size(); ++row) {
    if (centers[row] >= 0 && centers[row] < nloc) {
      capacity += std::count_if(
          nlist[row].begin(), nlist[row].end(),
          [nall](int neighbor) { return neighbor >= 0 && neighbor < nall; });
    }
  }
  std::vector<ReciprocalEdge> edges;
  edges.reserve(capacity);
  for (size_t row = 0; row < nlist.size() && row < centers.size(); ++row) {
    const int center = centers[row];
    if (center < 0 || center >= nloc) {
      continue;
    }
    for (const int neighbor : nlist[row]) {
      if (neighbor >= 0 && neighbor < nall) {
        edges.push_back(
            {center, static_cast<int>(mapping[neighbor]), neighbor});
      }
    }
  }
  const auto pair_key = [](const ReciprocalEdge& edge) {
    const auto endpoints = std::minmax(edge.center, edge.source);
    return std::make_tuple(endpoints.first, endpoints.second, edge.center);
  };
  std::sort(edges.begin(), edges.end(), [&](const auto& a, const auto& b) {
    return pair_key(a) < pair_key(b);
  });
  for (size_t begin = 0; begin < edges.size();) {
    const auto endpoints =
        std::minmax(edges[begin].center, edges[begin].source);
    size_t end = begin + 1;
    while (end < edges.size() &&
           std::minmax(edges[end].center, edges[end].source) == endpoints) {
      ++end;
    }
    size_t split = begin;
    size_t count = end - begin;
    if (endpoints.first != endpoints.second) {
      while (split < end && edges[split].center == endpoints.first) {
        ++split;
      }
      count = split - begin;
    }
    if (count != end - split ||
        !reciprocal_images_match(edges.data() + begin, edges.data() + split,
                                 count, coord)) {
      throw deepmd_exception(
          "multi-block DPA4C requires a globally bidirectional graph: "
          "each edge must have a reverse edge with opposite displacement");
    }
    begin = end;
  }
}

/**
 * @brief Make a caller's accelerator stream current for one scope.
 *
 * Device-resident entry points take the stream on which the caller produced
 * their inputs and will consume their outputs. While the scope lives, every
 * kernel the model launches is enqueued on that stream, so the evaluation is
 * ordered after the inputs and before the outputs' consumers without a host
 * synchronization. A null stream leaves the current stream in place.
 */
class CallerStreamScope {
 public:
  CallerStreamScope(void* stream, int device) {
    if (stream == nullptr) {
      return;
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    // c10::cuda::getStreamFromExternal stores the handle verbatim as a stream
    // id and c10::cuda::CUDAStream::stream() treats an even, non-zero id as an
    // external stream, but decodes an odd id as a native one: the caller then
    // fails on its first PyTorch operation with "Unrecognized stream ...
    // PRIORITY ...". A CUDA stream handle is aligned, so an odd value means the
    // caller passed something else, which a caller built against another C API
    // version does when its shifted arguments put, for example, an edge count
    // in the stream slot. Name the fault here instead of inside PyTorch.
    if ((reinterpret_cast<std::uintptr_t>(stream) & 1U) != 0U) {
      throw deepmd::deepmd_exception(
          "the caller stream is not a CUDA stream handle (its low bit is set); "
          "the caller was probably built against another DeePMD-kit C API "
          "version, so its arguments do not line up with this library");
    }
    guard_.emplace(c10::cuda::getStreamFromExternal(
        static_cast<cudaStream_t>(stream),
        static_cast<c10::DeviceIndex>(device)));
#else
    (void)device;
    throw deepmd::deepmd_exception(
        "a caller stream requires deepmd-kit built with USE_CUDA_TOOLKIT "
        "against a CUDA-enabled PyTorch.");
#endif
  }

 private:
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStreamGuard> guard_;
#endif
};

// A capture evaluates the model against a private pool that cannot grow while
// the capture is under way, so a model whose eager working set is a large part
// of the card fails inside the capture and takes the eager fallback down with
// it: the partially captured pool stays reserved and the next eager call runs
// out of memory.  Above this footprint the model evaluates eagerly only.
constexpr std::size_t kMaxCapturedFootprint = std::size_t(6) << 30;

/**
 * @brief Whether the AOTInductor package of ``model`` runs on a CUDA device.
 *
 * The package records the device it was compiled for. A package compiled for
 * the CPU runs on the CPU whether or not a CUDA device is visible, and one
 * compiled for a CUDA device needs one.
 *
 * @throws deepmd::deepmd_exception If the package was compiled for a CUDA
 * device and none is available.
 */
inline bool package_runs_on_cuda(const std::string& model) {
  const auto metadata =
      torch::inductor::AOTIModelPackageLoader::load_metadata_from_package(
          model, "model");
  const auto device = metadata.find("AOTI_DEVICE_KEY");
  const bool cuda = device != metadata.end() && device->second == "cuda";
  if (cuda && !torch::cuda::is_available()) {
    throw deepmd::deepmd_exception(
        "The model " + model +
        " was compiled for a CUDA device, and no CUDA device is available; "
        "freeze it on the CPU to run it there.");
  }
  return cuda;
}

/**
 * @brief Lock of the operations of the backend that capture a CUDA graph or
 * wait for a whole device.
 *
 * A wait for a whole device is invalid while any stream of the device
 * captures, and it invalidates the capture. Every such operation of the
 * backend holds this lock, so models in different threads of one process
 * capture, release their graphs and replace their constants in turn. The
 * lock outlives every model, including one destroyed with the static objects
 * of the process.
 */
inline std::mutex& device_wide_mutex() {
  static auto* const mutex = new std::mutex;
  return *mutex;
}

/**
 * @brief Wait for the work in flight on every stream of ``device``.
 *
 * An evaluation on a caller's stream may still read the constants of a model
 * while the caller replaces them, so whoever replaces them waits for it first.
 * A build without caller streams leaves no such work.
 */
inline void synchronize_device(const int device) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  c10::cuda::device_synchronize();
#else
  (void)device;
#endif
}

/// Address of a buffer as an entry of a GraphReplay key.
inline std::int64_t address_key(const void* pointer) {
  return static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

/**
 * @brief Copy the results of an evaluation of ``nodes`` nodes into the
 * caller's outputs, ``results[k]`` into ``targets[k]``; both lists hold the
 * same number of tensors, at least one.
 *
 * Up to 8,192 nodes the results take one multi-tensor copy, which copies a
 * list of results of one dtype in a single kernel. That copy serves every
 * chunk of 65,536 elements with one block, so on the force of a larger graph
 * it leaves most of the device idle; a larger graph therefore copies each
 * tensor on its own, and each copy spreads over the whole device. Inside a
 * graph replay on compute capability 12.0, the outputs of a DPA4C energy
 * model take 10 us in one kernel and 6 us in separate copies at 16,384 nodes,
 * and 18 and 8 us at 100,800.
 */
inline void copy_results(const std::vector<torch::Tensor>& targets,
                         const std::vector<torch::Tensor>& results,
                         const std::int64_t nodes) {
  constexpr std::int64_t kMultiTensorNodes = 8192;
  if (nodes <= kMultiTensorNodes) {
    at::_foreach_copy_(targets, results);
    return;
  }
  for (std::size_t k = 0; k < targets.size(); ++k) {
    targets[k].copy_(results[k]);
  }
}

/**
 * @brief Replay repeated device-resident evaluations as one CUDA graph.
 *
 * Launching kernels dominates an evaluation of a small system. Two
 * evaluations over the same buffers, extents and host values launch the same
 * kernels with the same arguments, so the evaluation is captured into a CUDA
 * graph on the second consecutive call with the same key -- every buffer
 * address, extent and host value that shapes its launches -- and relaunched
 * as a whole while the key stays the same. A call with another key releases
 * the graph and evaluates eagerly.
 *
 * The evaluation must be free of host synchronization, and every device
 * tensor it uses beyond the caller's buffers must either be allocated inside
 * it, so that the graph owns them, or persist at an address that the key
 * covers; a replay repeats the launches of the capture without the host code
 * that made them, so every host value that shapes them belongs to the key.
 * The constants of the model are read where they reside at capture, so
 * whoever replaces them calls ``invalidate`` first. An evaluation that cannot
 * be captured runs eagerly instead (see ``capture``).
 *
 * A capture, like the release of a graph, waits for the whole device, and
 * both hold ``device_wide_mutex``, so the replays of different models capture
 * in turn and the evaluations and replays of other threads proceed
 * meanwhile. CUDA work outside the backend that waits for the whole device
 * while a capture is under way invalidates that capture, and the replay then
 * evaluates eagerly if the stream cannot finish capture.
 */
class GraphReplay {
 public:
  using Key = std::vector<std::int64_t>;

  /**
   * @brief Evaluate under ``key`` on the current stream of ``device``.
   *
   * @param key Every buffer address, extent and host value that shapes the
   * launches of ``evaluate``.
   * @param device Index of the CUDA device.
   * @param evaluate The evaluation, enqueued on the current stream.
   */
  template <class Evaluate>
  void run(const Key& key, const int device, Evaluate&& evaluate) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (graph_ && key == key_) {
      RECORD_USER_SCOPE("deepmd::canonical_graph_replay");
      graph_->replay();
      return;
    }
    if (key != key_) {
      // The key is recorded once the evaluation has completed, so that a
      // capture always follows an eager evaluation under the same key, which
      // has run every one-time step of the program (such as the folding of
      // its constants) outside the graph.
      release();
      key_.clear();
      failed_key_ = false;
      std::size_t free_before = 0, free_after = 0, total_b = 0;
      cudaMemGetInfo(&free_before, &total_b);
      evaluate();
      cudaMemGetInfo(&free_after, &total_b);
      if (free_before > free_after) {
        eager_footprint_ = free_before - free_after;
      } else {
        eager_footprint_ = 0;
      }
      key_ = key;
      return;
    }
    if (!failed_key_ && !abandoned_ && capture(device, evaluate)) {
      graph_->replay();
    } else {
      failed_key_ = true;
      evaluate();
    }
#else
    (void)key;
    (void)device;
    evaluate();
#endif
  }

  /**
   * @brief Release the graph, so that the next call evaluates eagerly.
   *
   * Called before the constants that a captured evaluation reads change.
   */
  void invalidate() {
#ifdef DEEPMD_TORCH_HAS_CUDA
    release();
    key_.clear();
#endif
  }

 private:
#ifdef DEEPMD_TORCH_HAS_CUDA
  void release() {
    if (graph_) {
      // Replays still in flight run in the private pool of the graph, on the
      // device it was captured on.
      const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
      const c10::cuda::CUDAGuard device_guard(
          static_cast<c10::DeviceIndex>(device_));
      c10::cuda::device_synchronize();
      graph_.reset();
    }
  }

  /**
   * @brief Capture ``evaluate`` into a graph, which becomes the graph of the
   * current key only once its capture has ended.
   *
   * If the evaluation fails but the stream finishes capture, the partial
   * graph can release its private pool before the eager retry. Another key
   * can capture after its eager warmup. If CUDA cannot finish capture, the
   * allocator may still refer to its graph, which stays alive for the model.
   *
   * @return Whether the capture succeeded.
   */
  template <class Evaluate>
  bool capture(const int device, Evaluate& evaluate) {
    const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
    // The cached blocks of the eager evaluations are released before the
    // graph allocates its private pool, so the pool takes their place in
    // device memory instead of adding to it.
    c10::cuda::device_synchronize();
    c10::cuda::CUDACachingAllocator::emptyCache();
#ifdef DEEPMD_TORCH_HAS_CUDA
    // The private pool of a capture holds a second copy of the working set.
    // When the model already occupies most of the card the pool cannot be
    // satisfied: the capture fails, the memory of its partial evaluation
    // stays reserved with the abandoned graph, and the eager fallback that
    // follows then runs out of memory as well -- a large message-passing
    // frame fits on the card, evaluates once, and dies on its second call.
    // Skip the capture and stay eager while the headroom is below the live
    // footprint plus a margin.
    {
      // The working set is not visible in cudaMemGetInfo at this point: the
      // buffers of the preceding eager call were just released, so the device
      // looks nearly empty even when the evaluation reserves 20 GiB.  The
      // footprint measured by that eager call is what sizes the private pool
      // a capture has to satisfy, and the pool cannot grow during a capture.
      std::size_t free_bytes = 0, total_bytes = 0;
      cudaMemGetInfo(&free_bytes, &total_bytes);
      if (eager_footprint_ > kMaxCapturedFootprint ||
          free_bytes < static_cast<std::size_t>(eager_footprint_ * 1.2)) {
        if (std::getenv("DP_REPLAY_DEBUG") != nullptr) {
          std::cerr << "[replay] skip capture: free " << free_bytes / 1048576
                    << " MiB, footprint " << eager_footprint_ / 1048576
                    << " MiB" << std::endl;
        }
        return false;
      }
      if (std::getenv("DP_REPLAY_DEBUG") != nullptr) {
        std::cerr << "[replay] capture: free " << free_bytes / 1048576
                  << " MiB, footprint " << eager_footprint_ / 1048576 << " MiB"
                  << std::endl;
      }
    }
#endif
    auto graph = std::make_unique<at::cuda::CUDAGraph>();
    bool partial_graph_ended = false;
    try {
      // A capture needs a stream other than the legacy default one, on which
      // a caller may evaluate; the graph replays on the caller's stream.
      const c10::cuda::CUDAStreamGuard capture_stream(
          c10::cuda::getStreamFromPool(false,
                                       static_cast<c10::DeviceIndex>(device)));
      graph->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
      try {
        evaluate();
      } catch (...) {
        // End the capture the failure interrupted, so that the stream leaves
        // capture mode; the failure of the evaluation is the one reported.
        try {
          graph->capture_end();
          partial_graph_ended = true;
        } catch (const c10::Error&) {
        }
        throw;
      }
      graph->capture_end();
    } catch (const std::exception& error) {
      if (partial_graph_ended) {
        // No replay of this graph was enqueued. Its pool can be released
        // immediately; holding it alongside the eager buffers doubles the
        // live allocation near the capacity limit.
        graph.reset();
        c10::cuda::CUDACachingAllocator::emptyCache();
      } else {
        abandoned_ = std::move(graph);
      }
      const auto* const c10_error = dynamic_cast<const c10::Error*>(&error);
      std::cerr << "WARNING: deepmd-kit could not capture the evaluation into "
                   "a CUDA graph ("
                << (c10_error != nullptr ? c10_error->what_without_backtrace()
                                         : error.what())
                << (partial_graph_ended
                        ? "); evaluating this buffer layout without replay."
                        : "); later evaluations run without graph replay.")
                << std::endl;
      return false;
    }
    graph_ = std::move(graph);
    device_ = device;
    return true;
  }

  Key key_;
  int device_ = 0;
  bool failed_key_ = false;
  // Bytes the last eager evaluation reserved; a capture must hold a second
  // copy of them in its private pool.
  std::size_t eager_footprint_ = 0;
  std::unique_ptr<at::cuda::CUDAGraph> graph_;
  std::unique_ptr<at::cuda::CUDAGraph> abandoned_;
#endif
};

// Per-model state for canonical device calls. Domain captures use a stable
// output buffer and read the current ownership count on every replay.
class CanonicalExecution {
 public:
  void prepare(bool independent,
               std::int64_t local,
               std::int64_t total,
               void* stream,
               const torch::TensorOptions& options) {
    domain_ = independent && local < total;
    rows = domain_ ? bucket_.update(local, total) : local;
    if (domain_) {
      if (!count_.defined() || stream_ != stream || energy_.numel() != rows) {
        domain_graph_.invalidate();
        count_ = torch::empty({1}, options);
        energy_ = torch::empty({rows}, options.dtype(torch::kFloat64));
        stream_ = stream;
      }
      count_.fill_(local);
    }
  }

  torch::Tensor count(std::int64_t local,
                      const torch::TensorOptions& options) const {
    return domain_ ? count_ : torch::full({1}, local, options);
  }

  double* energy(double* output) const {
    return domain_ ? energy_.data_ptr<double>() : output;
  }

  void copy_energy(double* output, std::int64_t local) const {
    if (domain_ && local > 0) {
      torch::from_blob(output, {local}, energy_.options())
          .copy_(energy_.narrow(0, 0, local));
    }
  }

  GraphReplay::Key key(double* atom_energy,
                       const void* force,
                       const void* virial,
                       const void* atom_virial,
                       const void* atype,
                       const void* source,
                       const void* edge_vec,
                       const void* dst_rows,
                       const void* src_rows,
                       const void* src_order) const {
    return {address_key(energy(atom_energy)),
            address_key(force),
            address_key(virial),
            address_key(atom_virial),
            address_key(atype),
            address_key(source),
            address_key(edge_vec),
            address_key(dst_rows),
            address_key(src_rows),
            address_key(src_order)};
  }

  void invalidate() {
    full_graph_.invalidate();
    domain_graph_.invalidate();
  }

  bool domain() const { return domain_; }

  bool can_replay(std::int64_t local,
                  std::int64_t total,
                  const DP_HaloExchange* halo) const {
    return (domain_ || local == total) && halo == nullptr;
  }

  template <class Evaluate>
  void run(GraphReplay::Key key,
           std::int64_t total,
           std::int64_t edges,
           int index_width,
           int device,
           Evaluate&& evaluate) {
    key.insert(key.end(), {rows, total, edges, index_width});
    (domain_ ? domain_graph_ : full_graph_).run(key, device, evaluate);
  }

  std::int64_t rows = 0;

 private:
  bool domain_ = false;
  CanonicalNodeBucket bucket_;
  const void* stream_ = nullptr;
  torch::Tensor count_, energy_;
  GraphReplay full_graph_, domain_graph_;
};

// ============================================================================
// Minimal JSON value parser for reading metadata from .pt2 archives.
// Supports: strings, numbers, booleans, arrays, objects.
// ============================================================================

struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
  enum Type { Null, Bool, Number, String, Array, Object };
  Type type = Null;
  bool bool_val = false;
  double num_val = 0.0;
  std::string str_val;
  JsonArray arr_val;
  JsonObject obj_val;

  std::string as_string() const { return str_val; }
  double as_double() const { return num_val; }
  int as_int() const { return static_cast<int>(num_val); }
  bool as_bool() const { return bool_val; }
  const JsonArray& as_array() const { return arr_val; }
  const JsonObject& as_object() const { return obj_val; }
  const JsonValue& operator[](const std::string& key) const {
    return obj_val.at(key);
  }
  const JsonValue& operator[](size_t idx) const { return arr_val.at(idx); }
  bool has(const std::string& key) const {
    return obj_val.find(key) != obj_val.end();
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s), pos_(0) {}
  JsonValue parse() {
    skip_ws();
    auto val = parse_value();
    return val;
  }

 private:
  const std::string& s_;
  size_t pos_;

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  char get() {
    if (pos_ >= s_.size()) {
      throw std::runtime_error("JSON parse error: unexpected end of input");
    }
    return s_[pos_++];
  }
  void skip_ws() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' ||
                                s_[pos_] == '\n' || s_[pos_] == '\r')) {
      ++pos_;
    }
  }

  JsonValue parse_value() {
    skip_ws();
    char c = peek();
    if (c == '"') {
      return parse_string_val();
    } else if (c == '{') {
      return parse_object();
    } else if (c == '[') {
      return parse_array();
    } else if (c == 't' || c == 'f') {
      return parse_bool();
    } else if (c == 'n') {
      return parse_null();
    } else {
      return parse_number();
    }
  }

  std::string parse_string_raw() {
    get();  // consume '"'
    std::string result;
    while (pos_ < s_.size() && peek() != '"') {
      if (peek() == '\\') {
        get();
        char esc = get();
        switch (esc) {
          case '"':
            result += '"';
            break;
          case '\\':
            result += '\\';
            break;
          case '/':
            result += '/';
            break;
          case 'n':
            result += '\n';
            break;
          case 't':
            result += '\t';
            break;
          case 'r':
            result += '\r';
            break;
          default:
            result += esc;
            break;
        }
      } else {
        result += get();
      }
    }
    get();  // consume closing '"'
    return result;
  }

  JsonValue parse_string_val() {
    JsonValue v;
    v.type = JsonValue::String;
    v.str_val = parse_string_raw();
    return v;
  }

  JsonValue parse_number() {
    size_t start = pos_;
    if (peek() == '-') {
      get();
    }
    while (pos_ < s_.size() &&
           (std::isdigit(s_[pos_]) || s_[pos_] == '.' || s_[pos_] == 'e' ||
            s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
      // handle sign only if after e/E
      if ((s_[pos_] == '+' || s_[pos_] == '-') && pos_ > start &&
          s_[pos_ - 1] != 'e' && s_[pos_ - 1] != 'E') {
        break;
      }
      ++pos_;
    }
    JsonValue v;
    v.type = JsonValue::Number;
    try {
      v.num_val = std::stod(s_.substr(start, pos_ - start));
    } catch (const std::exception& e) {
      throw std::runtime_error("JSON parse error: invalid number at position " +
                               std::to_string(start));
    }
    return v;
  }

  JsonValue parse_bool() {
    JsonValue v;
    v.type = JsonValue::Bool;
    if (s_.substr(pos_, 4) == "true") {
      v.bool_val = true;
      pos_ += 4;
    } else if (s_.substr(pos_, 5) == "false") {
      v.bool_val = false;
      pos_ += 5;
    } else {
      throw std::runtime_error(
          "JSON parse error: expected 'true' or 'false' at position " +
          std::to_string(pos_));
    }
    return v;
  }

  JsonValue parse_null() {
    if (s_.substr(pos_, 4) != "null") {
      throw std::runtime_error(
          "JSON parse error: expected 'null' at position " +
          std::to_string(pos_));
    }
    pos_ += 4;
    return JsonValue();
  }

  JsonValue parse_array() {
    get();  // consume '['
    JsonValue v;
    v.type = JsonValue::Array;
    skip_ws();
    if (peek() == ']') {
      get();
      return v;
    }
    while (true) {
      v.arr_val.push_back(parse_value());
      skip_ws();
      if (peek() == ',') {
        get();
      } else {
        break;
      }
    }
    skip_ws();
    get();  // consume ']'
    return v;
  }

  JsonValue parse_object() {
    get();  // consume '{'
    JsonValue v;
    v.type = JsonValue::Object;
    skip_ws();
    if (peek() == '}') {
      get();
      return v;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string_raw();
      skip_ws();
      get();  // consume ':'
      v.obj_val[key] = parse_value();
      skip_ws();
      if (peek() == ',') {
        get();
      } else {
        break;
      }
    }
    skip_ws();
    get();  // consume '}'
    return v;
  }
};

inline JsonValue parse_json(const std::string& s) {
  JsonParser parser(s);
  return parser.parse();
}

/**
 * @brief Build the charge/spin input of a lower that reads the condition.
 *
 * The artifact consumes the condition in double precision, shaped
 * ``(1, dim_chg_spin)``. A zero width means the forward has no such slot --
 * either because the model carries no condition at all, or because
 * compression moved it into frozen tables -- so the returned tensor is
 * undefined and never marshalled.
 */
inline torch::Tensor make_chg_spin_tensor(
    const std::vector<double>& charge_spin,
    const int dim_chg_spin,
    const torch::Device& device) {
  if (dim_chg_spin == 0) {
    return torch::Tensor();
  }
  if (static_cast<int>(charge_spin.size()) != dim_chg_spin) {
    throw deepmd::deepmd_exception(
        "the charge/spin condition holds " +
        std::to_string(charge_spin.size()) +
        " values but the model expects dim_chg_spin=" +
        std::to_string(dim_chg_spin) + ".");
  }
  return torch::from_blob(const_cast<double*>(charge_spin.data()),
                          {1, dim_chg_spin},
                          torch::TensorOptions().dtype(torch::kFloat64))
      .clone()
      .to(device);
}

inline std::vector<double> read_default_chg_spin(const JsonValue& metadata,
                                                 const int dim_chg_spin) {
  std::vector<double> default_chg_spin;
  if (dim_chg_spin <= 0) {
    return default_chg_spin;
  }
  if (!metadata.obj_val.count("default_chg_spin")) {
    throw deepmd::deepmd_exception(
        "Model requires charge/spin conditions but default_chg_spin is "
        "missing from metadata.");
  }
  for (const auto& v : metadata["default_chg_spin"].as_array()) {
    default_chg_spin.push_back(v.as_double());
  }
  if (static_cast<int>(default_chg_spin.size()) != dim_chg_spin) {
    throw deepmd::deepmd_exception("default_chg_spin length (" +
                                   std::to_string(default_chg_spin.size()) +
                                   ") does not match dim_chg_spin (" +
                                   std::to_string(dim_chg_spin) + ").");
  }
  return default_chg_spin;
}

/**
 * @brief Read the row range each value of a charge state indexes.
 *
 * A charge-conditioned descriptor embeds the condition by gathering one row
 * of each embedding table, so the archive records the half-open range of each
 * table. An archive frozen before the ranges were recorded names none, and
 * the boundary then checks only the width, as it did before.
 *
 * The ranges are indexed by column, so one per value of a charge state is the
 * only count that lines the domain check up with the values it guards. A
 * shorter or longer list would check a value against another value's table.
 *
 * A width of zero means the caller does not yet know how wide a charge state
 * is. A compressed model reports that at load, because its lower carries no
 * conditioning input and the width becomes known only once the charge-state
 * fold names it; the caller then reads the ranges again with that width. This
 * mirrors ``read_default_chg_spin``, which the callers invoke in pair with it.
 *
 * @param[in] metadata Parsed archive metadata.
 * @param[in] dim_chg_spin Width of a charge state the model accepts.
 * @return One ``{low, high}`` pair per value, empty when the width is unknown
 *   or the archive names no ranges.
 **/
inline std::vector<std::pair<double, double>> read_chg_spin_table_ranges(
    const JsonValue& metadata, const int dim_chg_spin) {
  std::vector<std::pair<double, double>> ranges;
  if (dim_chg_spin <= 0) {
    return ranges;
  }
  if (!metadata.obj_val.count("chg_spin_table_ranges") ||
      metadata["chg_spin_table_ranges"].type == JsonValue::Null) {
    return ranges;
  }
  for (const auto& bounds : metadata["chg_spin_table_ranges"].as_array()) {
    const auto& pair = bounds.as_array();
    if (pair.size() != 2) {
      throw deepmd::deepmd_exception(
          "chg_spin_table_ranges must hold a [low, high) pair per value.");
    }
    if (pair[0].as_double() >= pair[1].as_double()) {
      throw deepmd::deepmd_exception(
          "chg_spin_table_ranges names an empty [low, high) range, which no "
          "charge state can address.");
    }
    ranges.emplace_back(pair[0].as_double(), pair[1].as_double());
  }
  if (static_cast<int>(ranges.size()) != dim_chg_spin) {
    throw deepmd::deepmd_exception(
        "chg_spin_table_ranges holds " + std::to_string(ranges.size()) +
        " ranges but the model accepts charge states of width " +
        std::to_string(dim_chg_spin) + ".");
  }
  return ranges;
}

/**
 * @brief Reject a charge state that addresses no row of the model's tables.
 *
 * The gather is not bounds-checked and the index is truncated from a double,
 * so a fractional value would silently land on a neighbouring row and an
 * out-of-range value would read past the table. An archive that names no
 * ranges is left unchecked.
 *
 * @param[in] charge_spin One or more states laid out end to end.
 * @param[in] ranges Half-open row range of each value of one state.
 **/
inline void check_charge_spin_domain(
    const std::vector<double>& charge_spin,
    const std::vector<std::pair<double, double>>& ranges) {
  if (ranges.empty() || charge_spin.empty()) {
    return;
  }
  const std::size_t width = ranges.size();
  static const char* kFields[] = {"charge", "multiplicity"};
  for (std::size_t ii = 0; ii < charge_spin.size(); ++ii) {
    const std::size_t column = ii % width;
    const double value = charge_spin[ii];
    const std::string field =
        column < 2 ? kFields[column]
                   : "charge_spin value " + std::to_string(column);
    if (!std::isfinite(value) || value != std::floor(value)) {
      throw deepmd::deepmd_exception("the " + field +
                                     " indexes an embedding table row and "
                                     "must be an integer, got " +
                                     std::to_string(value));
    }
    if (value < ranges[column].first || value >= ranges[column].second) {
      throw deepmd::deepmd_exception(
          "the " + field + " must lie in [" +
          std::to_string(static_cast<long>(ranges[column].first)) + ", " +
          std::to_string(static_cast<long>(ranges[column].second)) + "), got " +
          std::to_string(static_cast<long>(value)));
    }
  }
}

/**
 * @brief Validate a charge/spin condition supplied with an inference call.
 *
 * The condition holds either one frame's values, broadcast to every frame, or
 * one set per frame. Whether a call may name a condition of its own depends
 * on how the model receives it. A lower that reads the condition as an
 * ordinary input takes a different one on every call. A model whose condition
 * instead lives in the constants of its compiled tables, and a backend that
 * marshals only the condition in force, both serve one state at a time; there
 * a supplied condition can only restate the state in force, and anything else
 * is rejected rather than silently ignored.
 *
 * @param[in] charge_spin The condition supplied by the caller. Empty selects
 *   the state in force and is always accepted.
 * @param[in] nframes Number of frames the call evaluates.
 * @param[in] settable_chg_spin Width of a charge state the model accepts.
 * @param[in] applied_per_call Whether the call marshals the condition into
 *   the forward pass instead of serving the state in force.
 * @param[in] installed The state in force, of width ``settable_chg_spin``.
 * @param[in] ranges Half-open row range of each value, from the archive.
 **/
inline void check_call_charge_spin(
    const std::vector<double>& charge_spin,
    const int nframes,
    const int settable_chg_spin,
    const bool applied_per_call,
    const std::vector<double>& installed,
    const std::vector<std::pair<double, double>>& ranges =
        std::vector<std::pair<double, double>>()) {
  if (charge_spin.empty()) {
    return;
  }
  check_charge_spin_domain(charge_spin, ranges);
  const std::size_t width = static_cast<std::size_t>(settable_chg_spin);
  if (charge_spin.size() != width &&
      charge_spin.size() != width * static_cast<std::size_t>(nframes)) {
    throw deepmd::deepmd_exception(
        "charge_spin has " + std::to_string(charge_spin.size()) +
        " values but the model expects dim_chg_spin=" +
        std::to_string(settable_chg_spin) + " (per frame) or " +
        std::to_string(settable_chg_spin * nframes) + " (for " +
        std::to_string(nframes) + " frames).");
  }
  if (applied_per_call) {
    return;
  }
  if (installed.size() != width) {
    throw deepmd::deepmd_exception(
        "the model serves one charge/spin state at a time but holds none of "
        "the " +
        std::to_string(settable_chg_spin) + " values it accepts.");
  }
  // Charge and multiplicity are integer-valued categorical indices carried as
  // double, so a condition either is the state in force or is not.
  for (std::size_t ii = 0; ii < charge_spin.size(); ++ii) {
    if (charge_spin[ii] != installed[ii % width]) {
      throw deepmd::deepmd_exception(
          "the charge/spin condition supplied with this call differs from "
          "the state the model serves. This model serves one state at a "
          "time, held in the constants of its compiled tables or fixed for "
          "the whole run, so the state must be chosen with set_charge_spin "
          "before inference rather than named per call.");
    }
  }
}

// ============================================================================
// ZIP archive reader — reads a file from a ZIP archive.
// ============================================================================

inline std::string read_zip_entry(const std::string& zip_path,
                                  const std::string& entry_name) {
  std::ifstream ifs(zip_path, std::ios::binary);
  if (!ifs.is_open()) {
    throw deepmd::deepmd_exception("Cannot open file: " + zip_path);
  }

  // Read entire file
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      std::istreambuf_iterator<char>());
  ifs.close();

  // Simple ZIP central directory parser
  // Find End of Central Directory Record (EOCD)
  if (content.size() < 22) {
    throw deepmd::deepmd_exception(
        "File too small to be a valid ZIP archive: " + zip_path);
  }
  size_t eocd_pos = std::string::npos;
  for (int64_t i = static_cast<int64_t>(content.size()) - 22;
       i >= 0 && static_cast<size_t>(i) + 3 < content.size(); --i) {
    if (content[i] == 0x50 && content[i + 1] == 0x4b &&
        content[i + 2] == 0x05 && content[i + 3] == 0x06) {
      eocd_pos = static_cast<size_t>(i);
      break;
    }
  }
  if (eocd_pos == std::string::npos) {
    throw deepmd::deepmd_exception("Invalid ZIP file: " + zip_path);
  }

  auto read_u16 = [&](size_t offset) -> uint16_t {
    return static_cast<uint16_t>(static_cast<unsigned char>(content[offset])) |
           (static_cast<uint16_t>(
                static_cast<unsigned char>(content[offset + 1]))
            << 8);
  };
  auto read_u32 = [&](size_t offset) -> uint32_t {
    return static_cast<uint32_t>(static_cast<unsigned char>(content[offset])) |
           (static_cast<uint32_t>(
                static_cast<unsigned char>(content[offset + 1]))
            << 8) |
           (static_cast<uint32_t>(
                static_cast<unsigned char>(content[offset + 2]))
            << 16) |
           (static_cast<uint32_t>(
                static_cast<unsigned char>(content[offset + 3]))
            << 24);
  };

  uint64_t num_entries = read_u16(eocd_pos + 10);
  uint64_t cd_offset = read_u32(eocd_pos + 16);

  // Handle ZIP64
  if (cd_offset == 0xFFFFFFFF || num_entries == 0xFFFF) {
    if (eocd_pos < 20) {
      throw deepmd::deepmd_exception(
          "Invalid ZIP64 file (truncated EOCD locator): " + zip_path);
    }
    size_t zip64_locator_pos = eocd_pos - 20;
    if (content[zip64_locator_pos] == 0x50 &&
        content[zip64_locator_pos + 1] == 0x4b &&
        content[zip64_locator_pos + 2] == 0x06 &&
        content[zip64_locator_pos + 3] == 0x07) {
      uint64_t zip64_eocd_offset = 0;
      for (int b = 0; b < 8; ++b) {
        zip64_eocd_offset |= static_cast<uint64_t>(static_cast<unsigned char>(
                                 content[zip64_locator_pos + 8 + b]))
                             << (8 * b);
      }
      size_t z64_pos = static_cast<size_t>(zip64_eocd_offset);
      if (z64_pos + 56 > content.size()) {
        throw deepmd::deepmd_exception(
            "Invalid ZIP64 file (truncated EOCD record): " + zip_path);
      }
      num_entries = 0;
      for (int b = 0; b < 8; ++b) {
        num_entries |= static_cast<uint64_t>(static_cast<unsigned char>(
                           content[z64_pos + 32 + b]))
                       << (8 * b);
      }
      cd_offset = 0;
      for (int b = 0; b < 8; ++b) {
        cd_offset |= static_cast<uint64_t>(
                         static_cast<unsigned char>(content[z64_pos + 48 + b]))
                     << (8 * b);
      }
    }
  }

  // Iterate central directory entries
  size_t pos = cd_offset;
  for (uint64_t i = 0; i < num_entries; ++i) {
    if (pos + 46 > content.size()) {
      break;
    }
    uint16_t name_len = read_u16(pos + 28);
    uint16_t extra_len = read_u16(pos + 30);
    uint16_t comment_len = read_u16(pos + 32);
    uint32_t compressed_size_u32 = read_u32(pos + 20);
    uint32_t uncompressed_size_u32 = read_u32(pos + 24);
    uint32_t local_header_offset_u32 = read_u32(pos + 42);

    uint64_t compressed_size = compressed_size_u32;
    uint64_t uncompressed_size = uncompressed_size_u32;
    uint64_t local_header_offset = local_header_offset_u32;

    std::string name = content.substr(pos + 46, name_len);

    // Handle ZIP64 extra field
    if (uncompressed_size_u32 == 0xFFFFFFFF ||
        local_header_offset_u32 == 0xFFFFFFFF) {
      size_t extra_pos = pos + 46 + name_len;
      size_t extra_end = extra_pos + extra_len;
      while (extra_pos + 4 <= extra_end) {
        uint16_t field_id = read_u16(extra_pos);
        uint16_t field_size = read_u16(extra_pos + 2);
        if (field_id == 0x0001) {
          size_t field_data = extra_pos + 4;
          int offset_in_field = 0;
          if (uncompressed_size_u32 == 0xFFFFFFFF) {
            uncompressed_size = 0;
            for (int b = 0; b < 8; ++b) {
              uncompressed_size |=
                  static_cast<uint64_t>(static_cast<unsigned char>(
                      content[field_data + offset_in_field + b]))
                  << (8 * b);
            }
            offset_in_field += 8;
          }
          if (compressed_size_u32 == 0xFFFFFFFF) {
            compressed_size = 0;
            for (int b = 0; b < 8; ++b) {
              compressed_size |=
                  static_cast<uint64_t>(static_cast<unsigned char>(
                      content[field_data + offset_in_field + b]))
                  << (8 * b);
            }
            offset_in_field += 8;
          }
          if (local_header_offset_u32 == 0xFFFFFFFF) {
            local_header_offset = 0;
            for (int b = 0; b < 8; ++b) {
              local_header_offset |=
                  static_cast<uint64_t>(static_cast<unsigned char>(
                      content[field_data + offset_in_field + b]))
                  << (8 * b);
            }
          }
          break;
        }
        extra_pos += 4 + field_size;
      }
    }

    // Match exact name or suffix
    bool match = (name == entry_name);
    if (!match && name.size() > entry_name.size()) {
      size_t suffix_start = name.size() - entry_name.size();
      if (name[suffix_start - 1] == '/' &&
          name.substr(suffix_start) == entry_name) {
        match = true;
      }
    }
    if (match) {
      uint16_t local_name_len = read_u16(local_header_offset + 26);
      uint16_t local_extra_len = read_u16(local_header_offset + 28);
      size_t data_offset =
          local_header_offset + 30 + local_name_len + local_extra_len;
      // PyTorch archives (.pth, .pte, .pt2) always use ZIP STORED (compression
      // method 0) for every entry. PyTorch needs to mmap tensor data directly
      // from the archive without decompression, so its C++ writer
      // (caffe2::serialize::PyTorchStreamWriter) and torch.export.save both
      // write uncompressed entries with 64-byte alignment. No decompression is
      // needed.
      return content.substr(data_offset, uncompressed_size);
    }

    pos += 46 + name_len + extra_len + comment_len;
  }

  throw deepmd::deepmd_exception("Entry not found in ZIP: " + entry_name +
                                 " in " + zip_path);
}

// ============================================================================
// With-comm artifact extraction
//
// GNN .pt2 archives carry a nested ``extra/forward_lower_with_comm.pt2``
// alongside the regular forward_lower artifact.  AOTInductor's
// ``ModelPackageLoader`` reads .pt2 files from disk, so to load the
// nested artifact we extract it to a temp file.
// ============================================================================

/**
 * @brief RAII handle for a temp file on disk.
 *
 * Used to hold the extracted with-comm .pt2 artifact for the lifetime
 * of the loader.  Destructor unlinks the file.
 */
class TempFile {
 public:
  TempFile() = default;
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  TempFile(TempFile&& other) noexcept : path_(std::move(other.path_)) {
    other.path_.clear();
  }
  TempFile& operator=(TempFile&& other) noexcept {
    if (this != &other) {
      cleanup();
      path_ = std::move(other.path_);
      other.path_.clear();
    }
    return *this;
  }
  ~TempFile() { cleanup(); }

  const std::string& path() const { return path_; }
  bool empty() const { return path_.empty(); }

  /**
   * @brief Write the content of an existing .pt2 ZIP entry to a temp
   * file and return a TempFile owning that path.
   *
   * The temp file is created via ``mkstemp(3)`` (atomic, unique,
   * 0600 permissions) under the system tempdir (TMPDIR or /tmp), and is
   * named after the entry it holds so that a file left behind by a crash
   * says which artifact it came from.
   */
  static TempFile from_zip_entry(const std::string& outer_pt2_path,
                                 const std::string& entry_name) {
    std::string content = read_zip_entry(outer_pt2_path, entry_name);
    const char* tmpdir = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmpdir ? tmpdir : "/tmp") + "/dp_pt2_" +
                       entry_stem(entry_name) + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd < 0) {
      throw deepmd::deepmd_exception(
          "Failed to create temp file for nested .pt2 artifact: " + tmpl);
    }
    std::string path(buf.data());
    // Write content to the fd so we don't race with another process
    // opening the same path.
    ssize_t written = 0;
    const char* p = content.data();
    ssize_t remain = static_cast<ssize_t>(content.size());
    while (remain > 0) {
      ssize_t n = ::write(fd, p + written, static_cast<size_t>(remain));
      if (n < 0) {
        ::close(fd);
        ::unlink(path.c_str());
        throw deepmd::deepmd_exception(
            "Failed to write nested .pt2 artifact to temp file: " + path);
      }
      written += n;
      remain -= n;
    }
    ::close(fd);
    TempFile tf;
    tf.path_ = std::move(path);
    return tf;
  }

 private:
  /**
   * @brief The base name of a ZIP entry, without directories or extension
   * and reduced to characters a file name carries safely.
   */
  static std::string entry_stem(const std::string& entry_name) {
    const std::size_t slash = entry_name.find_last_of('/');
    std::string stem =
        slash == std::string::npos ? entry_name : entry_name.substr(slash + 1);
    const std::size_t dot = stem.find_last_of('.');
    if (dot != std::string::npos) {
      stem.erase(dot);
    }
    for (char& c : stem) {
      if (!std::isalnum(static_cast<unsigned char>(c))) {
        c = '_';
      }
    }
    return stem;
  }

  void cleanup() {
    if (!path_.empty()) {
      ::unlink(path_.c_str());
      path_.clear();
    }
  }
  std::string path_;
};

// ============================================================================
// Communication tensor packing for the with-comm artifact
//
// The with-comm AOTInductor artifact accepts comm tensors as 8 additional
// positional inputs (after the regular 4-6 inputs) in this canonical order:
//   send_list (nswap, int64 ptr-array packed as int64 tensor)
//   send_proc (nswap, int32)
//   recv_proc (nswap, int32)
//   send_num  (nswap, int32)
//   recv_num  (nswap, int32)
//   communicator (1, int64 — MPI handle as opaque int)
//   nlocal    (scalar int32)
//   nghost    (scalar int32)
// This mirrors deepmd_export::border_op's argument order in
// deepmd/pt_expt/utils/comm.py.
// ============================================================================

/**
 * @brief Build the 8 comm-tensor positional inputs from LAMMPS data.
 */
inline std::vector<at::Tensor> build_comm_tensors_positional(
    const InputNlist& lmp_list,
    int** sendlist,
    int* sendnum,
    int* recvnum,
    int nlocal,
    int nghost) {
  int nswap = lmp_list.nswap;
  auto int32_option =
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32);
  auto int64_option =
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64);

  // The with-comm AOTInductor artifact is compiled assuming 16-byte-aligned
  // inputs (the freeze-time sample comm tensors are torch-allocated). LAMMPS'
  // raw send/recv arrays and the MPI handle carry only their natural element
  // alignment, so wrapping them with ``from_blob`` would force AOTInductor to
  // copy each input to an aligned buffer on every step (a per-step warning and
  // copy). ``clone`` materialises them in torch-allocated aligned storage; the
  // pointer values inside ``sendlist`` are copied verbatim and still address
  // the live LAMMPS swap buffers. The clones are tiny (``nswap`` elements), so
  // the one-time copy is negligible.
  at::Tensor sendlist_tensor =
      torch::from_blob(static_cast<void*>(sendlist), {nswap}, int64_option)
          .clone();
  at::Tensor sendproc_tensor =
      torch::from_blob(lmp_list.sendproc, {nswap}, int32_option).clone();
  at::Tensor recvproc_tensor =
      torch::from_blob(lmp_list.recvproc, {nswap}, int32_option).clone();
  at::Tensor sendnum_tensor =
      torch::from_blob(sendnum, {nswap}, int32_option).clone();
  at::Tensor recvnum_tensor =
      torch::from_blob(recvnum, {nswap}, int32_option).clone();

  std::int64_t null_communicator = 0;
  at::Tensor communicator_tensor;
  if (lmp_list.world == nullptr) {
    communicator_tensor =
        torch::from_blob(&null_communicator, {1}, int64_option).clone();
  } else {
    communicator_tensor =
        torch::from_blob(const_cast<void*>(lmp_list.world), {1}, int64_option)
            .clone();
  }

  at::Tensor nlocal_tensor = torch::tensor(nlocal, int32_option);
  at::Tensor nghost_tensor = torch::tensor(nghost, int32_option);

  return {sendlist_tensor, sendproc_tensor,     recvproc_tensor, sendnum_tensor,
          recvnum_tensor,  communicator_tensor, nlocal_tensor,   nghost_tensor};
}

/**
 * @brief Build the 8 comm-tensor positional inputs with NULL-type-atom
 * remapping.  When ``select_real_atoms_coord`` filters atoms (atype <
 * 0), ``fwd_map`` translates original sendlist indices into real-atom
 * indices (with ``-1`` for filtered).  Mirrors
 * ``commonPT.h::build_comm_dict_with_virtual_atoms``.  The remapped
 * storage must outlive the returned tensors.
 */
inline std::vector<at::Tensor> build_comm_tensors_positional_with_virtual_atoms(
    const InputNlist& lmp_list,
    const std::vector<int>& fwd_map,
    int nlocal,
    int nghost,
    std::vector<std::vector<int>>& remapped_sendlist,
    std::vector<int*>& remapped_sendlist_ptrs,
    std::vector<int>& remapped_sendnum,
    std::vector<int>& remapped_recvnum) {
  remap_comm_sendlist(remapped_sendlist, remapped_sendnum, remapped_recvnum,
                      lmp_list, fwd_map);
  int nswap = lmp_list.nswap;
  remapped_sendlist_ptrs.resize(nswap);
  for (int s = 0; s < nswap; ++s) {
    remapped_sendlist_ptrs[s] = remapped_sendlist[s].data();
  }
  return build_comm_tensors_positional(lmp_list, remapped_sendlist_ptrs.data(),
                                       remapped_sendnum.data(),
                                       remapped_recvnum.data(), nlocal, nghost);
}

// ============================================================================
// Halo exchange of a compact canonical node set.
// ============================================================================

/**
 * @brief The halo exchange of a node set as the compact canonical lower of a
 * model with further message-passing blocks receives it
 * (source/op/pt/border_exchange.h): the nodes the swaps send, int32 on the
 * model device, and the swap table, an int32 CPU tensor of shape
 * ``(nswap, 5)`` whose columns are the rank a swap sends to, the rank it
 * receives from, the counts of the nodes it sends and receives, and the first
 * halo node it receives into.
 */
struct HaloTensors {
  at::Tensor send_nodes;
  at::Tensor swaps;
};

/**
 * @brief The halo exchange of a node set without halo nodes, on the model
 * device ``device``.
 */
inline HaloTensors empty_halo(const torch::Device& device) {
  const auto int32_option = torch::TensorOptions().dtype(torch::kInt32);
  return {torch::zeros({0}, int32_option.device(device)),
          torch::zeros({0, 5}, int32_option)};
}

/**
 * @brief The swap table of ``nswap`` swaps (HaloTensors::swaps).
 */
inline at::Tensor halo_swap_table(const int nswap,
                                  const int* sendproc,
                                  const int* recvproc,
                                  const int* sendnum,
                                  const int* recvnum,
                                  const int* firstrecv) {
  if (nswap < 0) {
    throw deepmd::deepmd_exception(
        "the halo exchange has a negative number of swaps.");
  }
  if (nswap > 0 &&
      (sendproc == nullptr || recvproc == nullptr || sendnum == nullptr ||
       recvnum == nullptr || firstrecv == nullptr)) {
    throw deepmd::deepmd_exception(
        "a nonempty halo exchange requires all five host swap arrays.");
  }
  auto swaps =
      torch::empty({nswap, 5}, torch::TensorOptions().dtype(torch::kInt32));
  int* const table = swaps.data_ptr<int>();
  for (int s = 0; s < nswap; ++s) {
    table[5 * s + 0] = sendproc[s];
    table[5 * s + 1] = recvproc[s];
    table[5 * s + 2] = sendnum[s];
    table[5 * s + 3] = recvnum[s];
    table[5 * s + 4] = firstrecv[s];
  }
  return swaps;
}

/**
 * @brief The tensors of a halo exchange of the C API, whose send list resides
 * on ``device``; the send list is wrapped, not copied.
 */
inline HaloTensors halo_tensors(const DP_HaloExchange& halo,
                                const torch::Device& device,
                                std::int64_t nloc,
                                std::int64_t nall_nodes) {
  at::Tensor swaps =
      halo_swap_table(halo.nswap, halo.sendproc, halo.recvproc, halo.sendnum,
                      halo.recvnum, halo.firstrecv);
  const std::int64_t owned = halo.nswap == 0 ? nall_nodes : halo.firstrecv[0];
  if (owned != nloc) {
    throw deepmd::deepmd_exception(
        "the halo plan's owned-node count does not match nloc.");
  }
  std::int64_t sent = 0;
  for (int s = 0; s < halo.nswap; ++s) {
    sent += halo.sendnum[s];
  }
  if (sent > 0 && halo.d_sendlist == nullptr) {
    throw deepmd::deepmd_exception(
        "the swaps of the halo exchange send nodes, but its send list is "
        "null.");
  }
  const auto int32_option =
      torch::TensorOptions().dtype(torch::kInt32).device(device);
  at::Tensor send_nodes =
      sent > 0 ? torch::from_blob(const_cast<int*>(halo.d_sendlist), {sent},
                                  int32_option)
               : torch::zeros({0}, int32_option);
  return {send_nodes, swaps};
}

/**
 * @brief The halo exchange of the extended node set of a host neighbor list,
 * whose ``nloc`` owned nodes precede the ghost atoms that ``fwd_map`` keeps,
 * in the order of the atoms. ``fwd_map`` maps an atom to its node, or to -1
 * for an atom of a type the model drops, whose swaps send and receive the
 * nodes that remain. The send list is copied to ``device``.
 */
inline HaloTensors halo_tensors(const InputNlist& lmp_list,
                                const std::vector<int>& fwd_map,
                                const int nloc,
                                const torch::Device& device) {
  std::vector<std::vector<int>> sendlist;
  std::vector<int> sendnum, recvnum;
  remap_comm_sendlist(sendlist, sendnum, recvnum, lmp_list, fwd_map);
  std::vector<int> firstrecv(lmp_list.nswap);
  std::vector<int> nodes;
  int next = nloc;
  for (int s = 0; s < lmp_list.nswap; ++s) {
    firstrecv[s] = next;
    next += recvnum[s];
    nodes.insert(nodes.end(), sendlist[s].begin(), sendlist[s].end());
  }
  at::Tensor send_nodes =
      torch::from_blob(nodes.data(), {static_cast<std::int64_t>(nodes.size())},
                       torch::TensorOptions().dtype(torch::kInt32))
          .to(device, torch::kInt32, /*non_blocking=*/false, /*copy=*/true);
  return {send_nodes,
          halo_swap_table(lmp_list.nswap, lmp_list.sendproc, lmp_list.recvproc,
                          sendnum.data(), recvnum.data(), firstrecv.data())};
}

// ============================================================================
// Charge-state fold — the runtime charge/spin condition of a compressed model.
// ============================================================================

/**
 * @brief The frozen tables through which a compressed descriptor carries its
 * charge/spin condition, as a rebuild that can be re-run at any time.
 *
 * A compressed charge-conditioned descriptor evaluates its frame condition
 * once, when the model is frozen, into a handful of tables. Those tables
 * reach a compiled lower as module constants, so serving a different
 * condition means rebuilding them and writing them over those constants
 * rather than re-evaluating the condition on every step. The archive
 * therefore ships a second compiled artifact that performs the rebuild,
 * together with the name of the constant each of its outputs replaces.
 *
 * Every lower lifts its constants independently, so the names hold only for
 * the lower they were resolved against at freeze time. Only a compressed
 * DPA4C descriptor folds a charge state, and that family never carries
 * message passing across ranks, so an archive with a fold holds exactly one
 * lower and the question of a second set of names does not arise.
 *
 * An archive without the rebuild leaves the fold inactive. That is the
 * ordinary case: an uncompressed model reads its condition as a plain input,
 * so nothing needs rebuilding.
 */
class ChargeStateFold {
 public:
  /**
   * @brief Load the rebuild an archive declares, if it declares one.
   *
   * The constant-name field is the archive's claim that the rebuild ships
   * with it, so an archive that declares the names and cannot supply the
   * rebuild is malformed and fails here rather than degrading silently.
   *
   * @param[in] model_path Path to the .pt2 archive.
   * @param[in] metadata Parsed archive metadata.
   * @param[in] gpu_enabled Whether the lower was loaded on a GPU.
   * @param[in] gpu_id The GPU the lower was loaded on.
   * @return The fold, or ``nullptr`` when the archive declares none.
   **/
  static std::unique_ptr<ChargeStateFold> load(const std::string& model_path,
                                               const JsonValue& metadata,
                                               const bool gpu_enabled,
                                               const int gpu_id) {
    if (!metadata.obj_val.count("charge_state_constants")) {
      return nullptr;
    }
    if (metadata.obj_val.count("has_comm_artifact") &&
        metadata["has_comm_artifact"].as_bool()) {
      throw deepmd::deepmd_exception(
          "the archive ships a charge-state fold beside a with-comm lower; "
          "the fold names the constants of one lower only, so the second "
          "would keep serving the condition it was frozen against");
    }
    std::unique_ptr<ChargeStateFold> fold(new ChargeStateFold());
    fold->constants_ = read_names(metadata, "charge_state_constants");
    fold->tempfile_ = std::make_unique<TempFile>(
        TempFile::from_zip_entry(model_path, "extra/charge_state.pt2"));
    fold->loader_ = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        fold->tempfile_->path(), "model", false, 1,
        gpu_enabled ? static_cast<c10::DeviceIndex>(gpu_id)
                    : static_cast<c10::DeviceIndex>(-1));
    return fold;
  }

  /**
   * @brief Rebuild the tables for a condition and write them over the
   * constants of the lower.
   *
   * @param[in] charge_spin The condition.
   * @param[in] device The device the lower was loaded on.
   * @param[in,out] target The lower whose constants carry the condition.
   **/
  void apply(const std::vector<double>& charge_spin,
             const torch::Device& device,
             torch::inductor::AOTIModelPackageLoader& target) const {
    // The rebuild consumes the condition in the (1, dim) float32 layout the
    // inference lower would receive.
    std::vector<float> state(charge_spin.begin(), charge_spin.end());
    torch::Tensor state_tensor =
        torch::from_blob(state.data(),
                         {1, static_cast<std::int64_t>(state.size())},
                         torch::TensorOptions().dtype(torch::kFloat32))
            .clone()
            .to(device);
    std::vector<torch::Tensor> tables = loader_->run({state_tensor});
    if (tables.size() != constants_.size()) {
      throw deepmd::deepmd_exception(
          "the charge-state rebuild returned " + std::to_string(tables.size()) +
          " tables but the archive names " + std::to_string(constants_.size()) +
          " constants; it cannot serve a runtime charge state");
    }
    // The tables are copied into the active constants in place, which keeps
    // their addresses and marks the constants for folding again at the next
    // run. The caller waits for the device on both sides of the update, so no
    // evaluation reads the constants while they change.
    std::unordered_map<std::string, torch::Tensor> updated;
    for (size_t ii = 0; ii < tables.size(); ++ii) {
      // An unnamed output belongs to a mechanism this model has disabled and
      // has no constant to reach.
      if (!constants_[ii].empty()) {
        updated.emplace(constants_[ii], tables[ii]);
      }
    }
    target.load_constants(updated, /*use_inactive=*/false,
                          /*check_full_update=*/false);
  }

 private:
  ChargeStateFold() = default;

  static std::vector<std::string> read_names(const JsonValue& metadata,
                                             const std::string& key) {
    std::vector<std::string> names;
    for (const auto& v : metadata[key].as_array()) {
      names.push_back(v.as_string());
    }
    return names;
  }

  std::vector<std::string> constants_;
  std::unique_ptr<TempFile> tempfile_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
};

}  // namespace ptexpt
}  // namespace deepmd
