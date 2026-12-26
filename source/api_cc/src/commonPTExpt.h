// SPDX-License-Identifier: LGPL-3.0-or-later
// Shared utilities for pt_expt (.pt2 / AOTInductor) backend classes.
// Provides: the caller-stream scope and the CUDA graph replay of
// device-resident evaluations, JSON parser, ZIP archive reader, type-sorted
// nlist builder, and helpers for the with-comm dual-artifact layout.
#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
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
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include "canonical_graph.h"
#include "canonical_profile.h"
#include "common.h"  // for remap_comm_sendlist
#include "device.h"
#include "errors.h"
#include "graph_replay.h"
#include "local_node_extent.h"
#include "neighbor_list.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace deepmd {
namespace ptexpt {

// A single external neighbor list selects atoms in input order. Forces and
// atomic virials include ghost rows for reverse communication, while atomic
// energy can stop at the owner boundary. Phantom rows precede both layouts.
struct NlistOutputs {
  const std::map<std::string, at::Tensor>& values;
  const std::vector<int>& original;
  std::size_t nall;
  std::int64_t phantoms = 0;

  template <typename T>
  void copy(std::vector<ENERGYTYPE>& energy,
            std::vector<T>& force,
            std::vector<T>& virial,
            std::vector<T>& atom_energy,
            std::vector<T>& atom_virial,
            bool atomic,
            std::vector<T>* magnetic = nullptr) const {
    // Phantom sites have no interactions but can carry a constant energy bias.
    if (phantoms) {
      energy.assign(1, 0);
    } else {
      const auto total = values.at("energy_redu").to(at::kCPU, at::kDouble);
      energy.assign(total.data_ptr<ENERGYTYPE>(),
                    total.data_ptr<ENERGYTYPE>() + total.numel());
    }
    const auto cell = values.at("energy_derv_c_redu")
                          .to(at::kCPU, c10::CppTypeToScalarType<T>::value)
                          .contiguous();
    const T* data = cell.template data_ptr<T>();
    virial.assign(data, data + cell.numel());
    copy_rows<3>(force, values.at("energy_derv_r"));
    if (magnetic) {
      copy_rows<3>(*magnetic, values.at("energy_derv_r_mag"));
    }
    if (atomic) {
      copy_rows<1>(atom_energy, values.at("energy"));
      copy_rows<9>(atom_virial, values.at("energy_derv_c"));
    }
  }

 private:
  template <int Width, typename T>
  void copy_rows(std::vector<T>& out, const at::Tensor& field) const {
    const auto count = field.numel() / Width - phantoms;
    if (field.numel() % Width || count < 0 ||
        static_cast<std::size_t>(count) > original.size()) {
      throw deepmd_exception(
          "Invalid atomic output shape for the neighbor list");
    }
    if (count == 0) {
      out.assign(nall * Width, T{});
      return;
    }
    const auto rows = (phantoms ? field.slice(1, phantoms) : field)
                          .to(at::kCPU, c10::CppTypeToScalarType<T>::value)
                          .contiguous();
    const T* src = rows.template data_ptr<T>();
    if (original.size() == nall) {
      out.assign(src, src + rows.numel());
      out.resize(nall * Width, T{});
      return;
    }
    out.assign(nall * Width, T{});
    for (std::int64_t i = 0; i < count; ++i) {
      const auto dest = static_cast<std::size_t>(original[i]) * Width;
      std::copy_n(src + i * Width, Width, out.data() + dest);
    }
  }
};

/// The ``lower_input_kind`` of an archive whose program reads the compact
/// canonical graph. Its ``canonical_evaluator`` names what evaluates the
/// model: a fused evaluator identifies its descriptor family, while the
/// ordinary graph evaluation reports ``graph``.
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

// A local descriptor has no incoming halo fields. It accepts an exchange
// only when the consumer explicitly requests the folded ownership layout.
inline void check_canonical_halo(const DP_HaloExchange* halo,
                                 bool reads_features,
                                 std::int64_t local,
                                 std::int64_t total,
                                 bool fold_force = false) {
  if (halo && !reads_features && !fold_force) {
    throw deepmd_exception(
        "compute_canonical_graph_gpu: the model neither reads halo features "
        "nor returns forces through the supplied exchange.");
  }
  if (!halo && reads_features && total > local) {
    throw deepmd_exception(
        "compute_canonical_graph_gpu: feature exchange is required for " +
        std::to_string(total - local) + " halo nodes.");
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

// Wait only for the calling stream so unrelated CUDA captures can proceed.
inline void synchronize_current_accelerator_stream(const int device) {
#if defined(DEEPMD_TORCH_HAS_CUDA)
  c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device))
      .synchronize();
#elif defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM)
  (void)device;
  DPErrcheck(gpuDeviceSynchronize());
#else
  (void)device;
  throw deepmd_exception(
      "GPU-resident inference requires a GPU-enabled DeePMD-kit build.");
#endif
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
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (stream) {
      guard_.emplace(c10::cuda::getStreamFromExternal(
          static_cast<cudaStream_t>(stream),
          static_cast<c10::DeviceIndex>(device)));
    }
    drain_.emplace(c10::cuda::getCurrentCUDAStream(device).stream());
#else
    (void)device;
    if (stream) {
      throw deepmd::deepmd_exception(
          "a caller stream requires deepmd-kit built with USE_CUDA_TOOLKIT "
          "against a CUDA-enabled PyTorch.");
    }
#endif
  }

 private:
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStreamGuard> guard_;
  std::optional<DrainOnError> drain_;
#endif
};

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

// A domain evaluation has one global frame. The lower always reads the
// same device slot, including after migration or a change in atom count.
// A zero slot delegates the denominator to the per-frame ownership counts.
class GlobalAtomCount {
 public:
  GlobalAtomCount(const torch::Device& device, bool neutral_requires_count)
      // A blocking copy makes the initial fallback visible even when
      // evaluation starts on a different nonblocking stream.
      : neutral_requires_count_(neutral_requires_count),
        slot_(torch::zeros({1}, torch::kInt64).to(device)) {}

  // Element-specific vacuum references can give a neutral singlet a
  // nonzero isolated-atom energy proportional to the inverse frame size.
  bool required(const std::vector<double>& condition) const {
    return neutral_requires_count_ ||
           (condition.size() == 2 &&
            (condition[0] != 0.0 || condition[1] != 1.0));
  }

  // The caller holds the model's evaluation mutex. A changed count is
  // uncommon and must be visible to replays on any subsequent stream.
  void set(std::int64_t count) {
    count = std::max<std::int64_t>(count, 0);
    if (value_ == count) {
      return;
    }
    if (slot_.is_cuda()) {
      synchronize_device(slot_.get_device());
    }
    slot_.fill_(count);
    if (slot_.is_cuda()) {
      synchronize_device(slot_.get_device());
    }
    value_ = count;
  }

  std::int64_t value() const { return value_; }

  void append(std::vector<torch::Tensor>& inputs,
              const torch::Tensor& local) const {
    inputs.push_back(local.numel() == 1 ? slot_ : local);
  }

 private:
  const bool neutral_requires_count_;
  torch::Tensor slot_;
  std::int64_t value_ = 0;
};

/// Address of a buffer as an entry of a GraphReplay key.
inline std::int64_t address_key(const void* pointer) {
  return static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

// ============================================================================
// Halo exchange of a compact canonical node set.
// ============================================================================

// Only the operator reads the MPI_Comm handle, with the width of its MPI
// library. The host tensor stores its address, zero on a single process.
inline at::Tensor communicator_tensor(const void* world) {
  return torch::full({1}, address_key(world),
                     torch::TensorOptions().dtype(torch::kInt64));
}

/**
 * @brief The halo exchange of a node set as the compact canonical lower of a
 * model with further message-passing blocks receives it
 * (source/op/pt/border_exchange.h): the nodes the swaps send, int32 on the
 * model device, and the swap table, an int32 CPU tensor of shape
 * ``(nswap, 5)`` whose columns are the rank a swap sends to, the rank it
 * receives from, the counts of the nodes it sends and receives, and the first
 * halo node it receives into. A prepared device domain also holds its
 * immutable frame counts and, for a collective plan, the partition handle.
 */
struct HaloTensors {
  at::Tensor send_nodes;
  at::Tensor swaps;
  at::Tensor communicator{};
  at::Tensor n_node{}, n_local{};

  // The reverse traversal follows the same forwarding paths as the model
  // features. Only the owned prefix is complete after the last swap.
  void accumulate(const at::Tensor& values) const {
    using Accumulate = void(const at::Tensor&, const at::Tensor&,
                            const at::Tensor&, const at::Tensor&);
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd::border_accumulate_", "")
            .typed<Accumulate>();
    op.call(values, send_nodes, swaps, communicator);
  }

  void accumulate(const at::Tensor& force, const at::Tensor& magnetic) const {
    using Accumulate =
        void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
             const at::Tensor&, const at::Tensor&);
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd::border_accumulate_", "fields")
            .typed<Accumulate>();
    op.call(force, magnetic, send_nodes, swaps, communicator);
  }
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
 * @brief Cache the immutable swap plan and its scratch storage across model
 * evaluations. A plan may cover several CUDA graphs. Retire those graphs
 * before replacing the plan since they reference its buffers and transport.
 */
class CanonicalHalo {
 public:
  bool matches(const DP_HaloExchange& halo,
               const torch::Device& device,
               std::int64_t local,
               std::int64_t total) const {
    if (generation_ == 0 || generation_ != halo.plan_generation) {
      return false;
    }
    if (local != local_ || total != total_ ||
        tensors_.send_nodes.device() != device) {
      throw deepmd_exception(
          "A changed halo domain requires a new plan generation");
    }
    return true;
  }

  void prepare(const DP_HaloExchange& halo,
               const torch::Device& device,
               const void* world,
               std::int64_t nloc,
               std::int64_t nall_nodes,
               bool allow_nccl) {
    HaloTensors next = halo_tensors(halo, device, nloc, nall_nodes);
    bool can_activate = false;
    if (halo.collective && halo.plan_generation != 0) {
      next.communicator = communicator_tensor(world);
      std::optional<at::Tensor> required;
      if (halo.d_required != nullptr) {
        required = torch::from_blob(const_cast<int*>(halo.d_required),
                                    {nall_nodes}, next.send_nodes.options());
      }
      using Prepare = std::tuple<at::Tensor, bool>(
          const at::Tensor&, const at::Tensor&, const at::Tensor&, std::int64_t,
          const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
          bool);
      static const auto prepare_plan =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("deepmd::prepare_border_exchange", "")
              .typed<Prepare>();
      std::tie(next.swaps, can_activate) =
          prepare_plan.call(next.send_nodes, next.swaps, next.communicator,
                            nall_nodes, required, previous_, allow_nccl);
      // Ranks without nodes skip the model. Keep the transport of the last
      // collective generation until all ranks participate in another one.
      previous_ = next.swaps;
    }
    // The ownership counts do not depend on the instantaneous edge count.
    // Keep both device scalars live through every replay of this plan. The
    // global frame size has a separate, mutable slot in GlobalAtomCount.
    const auto options = next.send_nodes.options().dtype(torch::kInt64);
    next.n_node = torch::full({1}, nall_nodes, options);
    next.n_local = torch::full({1}, nloc, options);
    tensors_ = std::move(next);
    generation_ = halo.plan_generation;
    local_ = nloc;
    total_ = nall_nodes;
    can_activate_ = can_activate;
  }

  bool can_activate() const { return can_activate_; }
  const HaloTensors& tensors() const { return tensors_; }

 private:
  HaloTensors tensors_;
  std::optional<at::Tensor> previous_;
  std::uint64_t generation_ = 0;
  std::int64_t local_ = 0;
  std::int64_t total_ = 0;
  bool can_activate_ = false;
};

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

// A producer writing inputs on its own execution space follows the stream
// selected for capture. Consumers using the current stream need no binding.
inline GraphReplay::Producer replay_producer(const DP_CanonicalStep* step) {
  return step ? GraphReplay::Producer{step->context, step->bind_stream}
              : GraphReplay::Producer{};
}

#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
// Every rank of a prepared plan takes the same transport and execution path.
// Only a collective transition can retire a fixed layout. Other callers vote
// on the full local key before each replay.
class CollectiveReplay {
 public:
  using Key = GraphReplay::Key;

  explicit CollectiveReplay(at::cuda::CUDAEvent& completion)
      : graph_(completion) {}

  void begin(MPI_Comm comm,
             const at::Tensor& swaps,
             std::int64_t owned,
             std::int64_t nodes) {
    // Small changes in the border population leave the calibration useful.
    // A changed partition or a factor-of-two change in a rank's workload
    // starts a fresh measurement on all ranks, including rejoining ranks.
    const bool comparable =
        comm == comm_ && similar(owned_, owned) && similar(nodes_, nodes);
    comm_ = comm;
    if (!agree(comparable)) {
      owned_ = owned;
      nodes_ = nodes;
      calibrated_ = false;
      mean_length_ = 0;
      probe_after_ = kWarmup;
      backoff_ = 0;
      remaining_ = 0;
    } else {
      // Only completed generations predict reuse. A retry is part of its
      // original step and key changes do not start a new neighbor list.
      mean_length_ = mean_length_ ? (mean_length_ + length_) * 0.5 : length_;
      if (remaining_) {
        --remaining_;
      } else if (capture_epoch() && !calibrated_) {
        // A short generation ended during calibration. Avoid paying capture
        // costs repeatedly on generations of the same length.
        probe_after_ = std::min(256, probe_after_ + 1 + samples_);
      }
    }
    length_ = 0;
    const bool short_plan = calibrated_ && mean_length_ <= break_even_;
    retire(swaps, short_plan);
    if (short_plan) {
      phase_ = Phase::Eager;
    }
  }

  // Release borrowed addresses locally before replacing a buffer or folded
  // constant. A peer can still be in the captured phase. Preserve the vote
  // and sampling schedule until all ranks can switch back to MPI together.
  void invalidate() {
    graph_.invalidate();
    previous_.clear();
    if (phase_ == Phase::Captured) {
      phase_ = Phase::Retiring;
      fixed_ = false;
    }
  }

  template <class Evaluate>
  void run(const Key& key,
           int device,
           const DP_CanonicalStep* step,
           const at::Tensor& swaps,
           bool replayable,
           bool fixed,
           CanonicalRetry* retry,
           Evaluate& evaluate) {
    if (!retry || !retry->repeated()) {
      ++length_;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device);
    if (capture_epoch()) {
      const bool ready =
          phase_ == Phase::Captured && previous_ == key && replayable;
      if (can_replay(ready, fixed)) {
        if (calibrated_) {
          // The caller checks the producer event while this work runs.
          graph_.replay();
        } else {
          stream.synchronize();
          if (!retry || !retry->overflow(true)) {
            sample(stream, swaps, evaluate);
          }
        }
        return;
      }
      if (canonical_profiling()) {
        canonical_profile(device)
            << "event=replay scope=halo state=eager reason=layout_change\n";
      }
      retire(swaps);
    }

    // A rank with no packets may skip every MPI transfer. Validate here
    // before the first eager operation, where all ranks still participate.
    const bool probe = phase_ == Phase::Warmup && !remaining_ &&
                       calls_ >= (calibrated_ ? 1 : probe_after_);
    if (probe) {
      stream.synchronize();
    }
    if (retry && retry->overflow(probe)) {
      return;
    }
    if (phase_ == Phase::Eager) {
      evaluate();
      return;
    }
    if (!probe) {
      eager(key, evaluate);
      return;
    }
    int vote[] = {previous_ == key,
                  replayable && graph_.can_capture(step != nullptr), fixed};
    MPI_Allreduce(MPI_IN_PLACE, vote, 3, MPI_INT, MPI_LAND, comm_);
    if (canonical_profiling()) {
      canonical_profile(device)
          << "event=replay scope=halo state=vote same=" << vote[0]
          << " replayable=" << vote[1] << " fixed=" << vote[2]
          << " local_replayable=" << replayable << " warmup=" << calls_ << '\n';
    }
    if (!vote[1]) {
      // A non-capturable policy (for example a host tape) stays eager
      // for this generation, including all of its resident peers.
      select(swaps, false, true);
      phase_ = Phase::Eager;
      evaluate();
      return;
    }
    if (!vote[0]) {
      calls_ = 0;
      eager(key, evaluate);
      return;
    }

    // The MPI warmup establishes the packet layout. Activation determines
    // collectively whether every device connection is already warm.
    const auto activation = activate(swaps);
    if (!activation) {
      postpone(swaps, device, "activation");
      eager(key, evaluate);
      return;
    }
    const bool warm = activation == 2;
    if (!warm) {
      evaluate();
      stream.synchronize();
    }
    const auto start = Clock::now();
    if (!agree(graph_.capture(device, evaluate, replay_producer(step)))) {
      postpone(swaps, device, "capture");
      if (warm) {
        eager(key, evaluate);
      }
      return;
    }
    capture_seconds_ = seconds_since(start);
    if (calibrated_) {
      select(swaps, true, true);
    }
    phase_ = Phase::Captured;
    fixed_ = vote[2];
    // Capture records work without executing it. Each accepted step
    // contributes exactly once, either in the warmup or in this replay.
    if (warm) {
      graph_.replay();
    }
    if (canonical_profiling()) {
      canonical_profile(device)
          << "event=replay scope=halo state=graph fixed=" << fixed_
          << " reused=" << warm << " mean_length=" << mean_length_
          << " break_even=" << break_even_
          << " capture_ms=" << 1000 * capture_seconds_ << '\n';
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  enum class Phase { Warmup, Captured, Retiring, Eager };
  static constexpr int kSamples = 8;
  static constexpr int kWarmup = 2;

  bool capture_epoch() const {
    return phase_ == Phase::Captured || phase_ == Phase::Retiring;
  }

  static bool similar(std::int64_t a, std::int64_t b) {
    return a == b || std::min(a, b) > std::max(a, b) / 2;
  }

  static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }

  void retire(const at::Tensor& swaps, bool settled = false) {
    invalidate();
    select(swaps, false, settled);
    calls_ = 0;
    samples_ = 0;
    phase_ = Phase::Warmup;
  }

  void postpone(const at::Tensor& swaps, int device, const char* reason) {
    retire(swaps, true);
    calibrated_ = false;
    backoff_ = std::clamp(2 * backoff_, 16, 256);
    remaining_ = backoff_;
    if (canonical_profiling()) {
      canonical_profile(device)
          << "event=replay scope=halo state=defer reason=" << reason
          << " rebuilds=" << remaining_ << '\n';
    }
  }

  template <class Evaluate>
  void eager(const Key& key, Evaluate& evaluate) {
    evaluate();
    previous_ = key;
    ++calls_;
    // Long-lived border plans also get a chance to retry.
    if (remaining_ && calls_ >= backoff_ * kSamples) {
      remaining_ = 0;
    }
  }

  bool agree(bool ready) const {
    int vote = ready;
    MPI_Allreduce(MPI_IN_PLACE, &vote, 1, MPI_INT, MPI_LAND, comm_);
    return vote != 0;
  }

  bool can_replay(bool ready, bool fixed) {
    // Entering the fixed state requires unanimity at capture. The first
    // collective transition out of it restores voting for the whole graph.
    if (!fixed_ || !fixed) {
      fixed_ = false;
      return agree(ready);
    }
    if (!ready) {
      throw deepmd_exception(
          "A fixed halo layout changed without a collective transition");
    }
    return true;
  }

  // Registration and peer setup require every rank, including ranks with
  // empty packet buffers. Later transport switches only select a local path.
  static std::int64_t activate(const at::Tensor& swaps) {
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd::activate_border_transport", "")
            .typed<std::int64_t(const at::Tensor&)>();
    return op.call(swaps);
  }

  static void select(const at::Tensor& swaps, bool nccl, bool settled = false) {
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd::select_border_transport", "")
            .typed<void(const at::Tensor&, bool, bool)>();
    op.call(swaps, nccl, settled);
  }

  template <class Evaluate>
  void sample(c10::cuda::CUDAStream stream,
              const at::Tensor& swaps,
              Evaluate& evaluate) {
    // Compare actual captured replays with eager MPI on alternating MD
    // steps. Warm both paths after graph instantiation and time the slowest
    // rank of each step, excluding the drain and transport switch.
    const bool replay = samples_ % 2 == 0;
    select(swaps, replay);
    MPI_Barrier(comm_);
    const auto start = Clock::now();
    if (replay) {
      graph_.replay();
    } else {
      evaluate();
    }
    stream.synchronize();
    times_[samples_++] = seconds_since(start);
    if (samples_ != kSamples) {
      return;
    }
    times_[kSamples] = capture_seconds_;
    MPI_Allreduce(MPI_IN_PLACE, times_, kSamples + 1, MPI_DOUBLE, MPI_MAX,
                  comm_);
    const auto median = [&](int i) {
      double t[] = {times_[i], times_[i + 2], times_[i + 4]};
      std::sort(t, t + 3);
      return t[1];
    };
    const double mpi = median(3);
    const double graph = median(2);
    const double saved = mpi - graph;
    if (canonical_profiling()) {
      canonical_profile(stream.device_index())
          << "event=replay scope=halo state=calibration graph_ms="
          << 1000 * graph << " mpi_ms=" << 1000 * mpi
          << " capture_ms=" << 1000 * times_[kSamples]
          << " selected=" << (saved > 0 ? "graph" : "mpi") << '\n';
    }
    if (saved <= 0) {
      postpone(swaps, stream.device_index(), "calibration");
      return;
    }
    select(swaps, true, true);
    calibrated_ = true;
    backoff_ = 0;
    break_even_ = times_[kSamples] / saved;
  }

  MPI_Comm comm_ = MPI_COMM_NULL;
  std::int64_t owned_ = 0;
  std::int64_t nodes_ = 0;
  Key previous_;
  GraphReplay graph_;
  std::int64_t length_ = 0;
  double mean_length_ = 0;
  double break_even_ = 0;
  int calls_ = 0;
  int probe_after_ = kWarmup;
  int backoff_ = 0;
  int remaining_ = 0;
  int samples_ = 0;
  double times_[kSamples + 1]{};
  double capture_seconds_ = 0;
  bool calibrated_ = false;
  Phase phase_ = Phase::Warmup;
  bool fixed_ = false;
};
#endif

// A collective submission can use a halo exclusively for force return.
// Its bindings belong to the physical exchange, not the model inputs.
struct CanonicalSubmission {
  const bool fold_force;
  CanonicalRetry* const retry;

  CanonicalSubmission(const DP_HaloExchange* halo,
                      const DP_CanonicalStep* step,
                      bool atomic_virial,
                      bool long_range = false)
      : fold_force(halo && CanonicalForceFold::lookup(halo)),
        retry(halo ? CanonicalRetry::Binding::lookup(halo) : nullptr) {
    if (fold_force && (!step || long_range || atomic_virial ||
                       !halo->collective || !halo->plan_generation)) {
      throw deepmd_exception(
          "Force folding requires a collective short-range step without "
          "an atomic virial");
    }
  }
};

// Per-model state for canonical device calls. Domain captures use a stable
// output buffer and read the current ownership count on every replay.
class CanonicalExecution {
 public:
  ~CanonicalExecution() noexcept {
#ifdef DEEPMD_TORCH_HAS_CUDA
    // Replays run on the caller's stream, which can outlive the model.
    // Drain the last recorded use before the executables and their borrowed
    // packet storage retire. The runtime call requires no interpreter hooks.
    if (cache_stream_) {
      cudaEventSynchronize(cache_done_.event());
    }
#endif
  }

  // The model mutex orders host submissions. An event also orders the
  // device work that reads or populates persistent storage. A previous
  // caller may have destroyed its stream since the last evaluation.
  void acquire() {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (cache_stream_ && *cache_stream_ != c10::cuda::getCurrentCUDAStream()) {
      cache_done_.synchronize();
      cache_stream_.reset();
    }
#endif
  }

  // Remapping, including a change between equal-sized species sets,
  // retires every graph before the operator releases the old device tables.
  void prepare_species(const DP_CanonicalStep* step, std::int64_t generation) {
    const auto count = step ? step->mapped_count : 0;
    if (count < 0 || (count && !step->mapped_types)) {
      throw deepmd_exception("Invalid canonical host type mapping");
    }
    if (species.generation == generation &&
        static_cast<std::int64_t>(species.types.size()) == count &&
        (!count || std::equal(species.types.begin(), species.types.end(),
                              step->mapped_types))) {
      return;
    }
    invalidate();
    species.tables.reset();
    workspace = {};
    replica_panel_bytes = 0;
    species.generation = generation;
    species.types.clear();
    if (count) {
      species.types.assign(step->mapped_types, step->mapped_types + count);
    }
  }

  LocalNodeExtent::Species species;
  CanonicalWorkspace workspace;
  std::int64_t replica_panel_bytes = 0;

  // Optional tally outputs change the graph key but share the same
  // scratch layout. Geometry and program changes retire both graph
  // variants before an operator can replace its allocation.
  void prepare_workspace(const void* program,
                         std::int64_t total,
                         std::int64_t edges,
                         int device,
                         bool exchange,
                         const void* destination_rows) {
    // The degree bound is part of the allocation contract. A wider
    // producer invalidates graphs even if its edge bucket stays fixed.
    const auto bound = CanonicalRowBound::lookup(destination_rows);
    const auto owner = std::make_tuple(program, device, exchange);
    const auto shape = std::make_tuple(rows, total, edges);
    if (owner == workspace_owner_ && shape == workspace_shape_ &&
        workspace.row_bound == bound) {
      return;
    }
    if (workspace.storage) {
      invalidate();
      if (owner != workspace_owner_) {
        workspace = {};
      } else {
        workspace.ready = false;
        workspace.panel_bytes = 0;
        workspace.replayable = true;
      }
    }
    workspace.row_bound = bound;
    workspace_owner_ = owner;
    workspace_shape_ = shape;
  }

  const HaloTensors& prepare_halo(const DP_HaloExchange& plan,
                                  const torch::Device& device,
                                  void* world,
                                  std::int64_t local,
                                  std::int64_t total,
                                  bool allow_nccl) {
    const bool collective = plan.collective && plan.plan_generation != 0;
    if (collective && !world) {
      throw deepmd_exception(
          "a collective halo requires a partition communicator");
    }
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    const auto comm =
        collective ? *static_cast<MPI_Comm*>(world) : MPI_COMM_NULL;
    const bool changed = comm != comm_;
#else
    const bool changed = false;
    allow_nccl = false;
#endif
    const bool rebuild = changed || !halo_.matches(plan, device, local, total);
#ifdef DEEPMD_TORCH_HAS_CUDA
    // A rebuild may recycle device and pinned staging buffers.
    if (cache_stream_ && rebuild) {
      cache_done_.synchronize();
    }
#endif
    if (rebuild) {
      invalidate();
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      // A host-backed workspace budgets memory across local participants.
      // A new partition can change that budget even at identical extents.
      if (changed) {
        workspace = {};
      }
      comm_ = comm;
      // The caller's handle may reside on the stack. Keep a stable address
      // for the communicator tensor of the entire prepared generation.
      if (collective) {
        world = &comm_;
      }
#endif
      halo_.prepare(plan, device, world, local, total, allow_nccl);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      if (halo_.can_activate()) {
        epoch_.begin(comm, halo_.tensors().swaps, local, total);
      }
#endif
      generation_ = plan.plan_generation;
      if (canonical_profiling()) {
        canonical_profile(device.index())
            << "event=replay scope=halo state=rebuild generation="
            << generation_ << " owned=" << local << " nodes=" << total
            << " collective=" << collective
            << " graph_capable=" << halo_.can_activate() << '\n';
      }
    }
    return halo_.tensors();
  }

  void prepare(bool independent,
               std::int64_t local,
               std::int64_t total,
               void* stream,
               const torch::TensorOptions& options) {
    domain_ = independent && local < total;
    rows = domain_ ? bucket_.update(local, total) : local;
    if (domain_) {
      // A changed storage extent persists until the next capacity change.
      // Retire it immediately rather than treating it as a temporary tally.
      if (domain_nodes_ != total) {
        domain_graph_.invalidate();
        domain_nodes_ = total;
      }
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

  // A synchronous submission leaves no pending work. For a caller stream,
  // one event covers the graph pool, borrowed storage and final output copies.
  void finish(void* stream, int device) {
    if (!stream) {
      synchronize_current_accelerator_stream(device);
      return;
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    const auto current = c10::cuda::getCurrentCUDAStream(device);
    cache_done_.record(current);
    cache_stream_ = current;
#endif
  }

  void copy_energy(double* output, std::int64_t local) const {
    if (domain_ && local > 0 && output) {
      torch::from_blob(output, {local}, energy_.options())
          .copy_(energy_.narrow(0, 0, local));
    }
  }

  // The output tensors live through the last consumer launch. On replay
  // their storage belongs to the graph pool. An ordinary pointer-output
  // call uses the same conversion rules as the host-facing API.
  void deliver(const DP_CanonicalStep* step,
               const std::map<std::string, torch::Tensor>& output,
               std::int64_t total,
               double* atom_energy,
               double* force,
               double* virial,
               double* atom_virial,
               const HaloTensors* force_exchange,
               double* force_mag = nullptr) const {
    auto values = output.at("force").reshape({total, 3}).contiguous();
    const auto it = output.find("force_mag");
    auto magnetic = it == output.end()
                        ? torch::Tensor()
                        : it->second.reshape({total, 3}).contiguous();
    if (force_exchange) {
      values = values.to(torch::kFloat64);
      if (magnetic.defined()) {
        magnetic = magnetic.to(torch::kFloat64);
        force_exchange->accumulate(values, magnetic);
      } else {
        force_exchange->accumulate(values);
      }
    }
    if (step) {
      DP_DeviceField fields[2] = {};
      fields[0] = {values.data_ptr(), static_cast<int>(values.element_size())};
      if (magnetic.defined()) {
        fields[1] = {magnetic.data_ptr(),
                     static_cast<int>(magnetic.element_size())};
      }
      step->consume(step->context, fields, magnetic.defined() ? 2 : 1);
    }
    const auto options = values.options().dtype(torch::kFloat64);
    std::vector<torch::Tensor> targets, results;
    if (!step) {
      targets.push_back(torch::from_blob(force, {total, 3}, options));
      results.push_back(values);
      if (force_mag) {
        targets.push_back(torch::from_blob(force_mag, {total, 3}, options));
        results.push_back(magnetic);
      }
    }
    if (virial) {
      targets.push_back(torch::from_blob(virial, {9}, options));
      results.push_back(output.at("virial").reshape({9}));
    }
    if (atom_energy && rows > 0) {
      targets.push_back(torch::from_blob(energy(atom_energy), {rows}, options));
      results.push_back(
          output.at("atom_energy").reshape({total}).narrow(0, 0, rows));
    }
    if (targets.size() == 1) {
      targets.front().copy_(results.front());
    } else if (!targets.empty()) {
      copy_results(targets, results, total);
    }
    if (atom_virial) {
      torch::from_blob(atom_virial, {total, 9}, options)
          .copy_(output.at("atom_virial").reshape({total, 9}));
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
    return {address_key(atom_energy ? energy(atom_energy) : nullptr),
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
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    epoch_.invalidate();
#endif
  }

  bool domain() const { return domain_; }

  bool can_replay(std::int64_t local,
                  std::int64_t total,
                  const DP_HaloExchange* halo) const {
    // A prepared transport enters the collective decision on every rank.
    // The workspace vote follows eager initialization inside that decision.
    return halo ? halo_.can_activate()
                : workspace.replayable && (domain_ || local == total);
  }

  template <class Evaluate>
  void run(GraphReplay::Key key,
           std::int64_t total,
           std::int64_t edges,
           int index_width,
           int device,
           Evaluate&& evaluate,
           const DP_CanonicalStep* step = nullptr,
           const DP_HaloExchange* plan = nullptr,
           CanonicalRetry* retry = nullptr) {
    key.insert(key.end(),
               {rows, total, edges, index_width, device, workspace.row_bound});
    if (step) {
      key.push_back(reinterpret_cast<std::intptr_t>(step->bind_stream));
      key.push_back(reinterpret_cast<std::intptr_t>(step->fill));
      key.push_back(reinterpret_cast<std::intptr_t>(step->consume));
      key.insert(key.end(), step->layout, step->layout + step->layout_size);
    }
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    if (plan && halo_.can_activate()) {
      key.insert(key.end(),
                 {static_cast<std::int64_t>(generation_),
                  address_key(halo_.tensors().swaps.data_ptr()),
                  address_key(halo_.tensors().send_nodes.data_ptr())});
      const bool fixed = CanonicalHaloEpoch::lookup(plan) == generation_;
      epoch_.run(key, device, step, halo_.tensors().swaps, workspace.replayable,
                 fixed, retry, evaluate);
      return;
    }
#endif
    (domain_ ? domain_graph_ : full_graph_)
        .run(key, device, evaluate, replay_producer(step));
  }

  std::int64_t rows = 0;

 private:
  std::tuple<const void*, int, bool> workspace_owner_{};
  std::tuple<std::int64_t, std::int64_t, std::int64_t> workspace_shape_{};
  bool domain_ = false;
  std::int64_t domain_nodes_ = 0;
  CanonicalNodeBucket bucket_;
  const void* stream_ = nullptr;
  torch::Tensor count_, energy_;
  // Destruction is in reverse declaration order. Captured launches own
  // references to the prepared swap buffers and transport until retirement.
  CanonicalHalo halo_;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStream> cache_stream_;
  at::cuda::CUDAEvent cache_done_;
#endif
  std::uint64_t generation_ = 0;
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
  MPI_Comm comm_ = MPI_COMM_NULL;
  CollectiveReplay epoch_{cache_done_};
#endif
#ifdef DEEPMD_TORCH_HAS_CUDA
  GraphReplay full_graph_{cache_done_}, domain_graph_{cache_done_};
#else
  GraphReplay full_graph_, domain_graph_;
#endif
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
  std::vector<std::string> as_strings() const {
    std::vector<std::string> values;
    values.reserve(arr_val.size());
    for (const auto& item : arr_val) {
      values.push_back(item.as_string());
    }
    return values;
  }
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

/** Archives without method metadata carry no model-specific keys. */
inline std::vector<std::string> read_citation_keys(const JsonValue& metadata) {
  if (!metadata.has("citation_keys")) {
    return {};
  }
  return metadata["citation_keys"].as_strings();
}

struct CanonicalMetadata {
  bool requires_source_csr = false;
  bool requires_reciprocal = false;
  bool replicated_domain = false;
};

inline bool canonical_evaluator_allows_replicated_domain(
    const JsonValue& metadata) {
  return metadata.has("canonical_evaluator") &&
         metadata["canonical_evaluator"].type == JsonValue::String &&
         metadata["canonical_evaluator"].as_string() == "dpa46";
}

inline CanonicalMetadata read_canonical_metadata(const JsonValue& metadata,
                                                 bool is_canonical,
                                                 bool long_range) {
  CanonicalMetadata out;
  if (!is_canonical) {
    return out;
  }
  out.requires_source_csr = metadata["canonical_requires_source_csr"].as_bool();
  out.requires_reciprocal = metadata["canonical_requires_reciprocal"].as_bool();
  out.replicated_domain =
      out.requires_source_csr && !long_range &&
      canonical_evaluator_allows_replicated_domain(metadata);
  return out;
}

inline std::unique_ptr<GlobalAtomCount> read_global_atom_count(
    const JsonValue& metadata, const torch::Device& device) {
  if (!metadata.has("graph_reads_n_global") ||
      !metadata["graph_reads_n_global"].as_bool()) {
    return nullptr;
  }
  // Without an explicit guarantee only the DPA4C evaluator is known
  // to cancel the entire electronic energy of a neutral singlet.
  const bool neutral_requires_count =
      metadata.has("graph_neutral_requires_n_global")
          ? metadata["graph_neutral_requires_n_global"].as_bool()
          : !(metadata.has("canonical_evaluator") &&
              metadata["canonical_evaluator"].as_string() == "dpa4c");
  return std::make_unique<GlobalAtomCount>(device, neutral_requires_count);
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
    const torch::Device& device,
    torch::ScalarType dtype = torch::kFloat64) {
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
      .to(device, dtype);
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
// GNN .pt2 archives carry a nested ``forward_lower_with_comm.pt2``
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

class CanonicalPlanner {
 public:
  using Loader = torch::inductor::AOTIModelPackageLoader;

  CanonicalPlanner(const std::string& archive, const JsonValue& metadata)
      : plan_([&](const char* key) { return metadata[key].as_double(); }),
        file_(TempFile::from_zip_entry(
            archive, "data/deepmd/forward_lower_checkpointed.pt2")) {}

  bool matches(std::int64_t nodes, std::int64_t edges) const {
    return nodes == nodes_ && edges == edges_;
  }

  Loader& select(Loader& standard,
                 int device,
                 std::int64_t nodes,
                 std::int64_t edges) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (!matches(nodes, edges)) {
      const bool use = plan_.use_checkpoint(device, nodes, edges);
      if (use && !loader_) {
        loader_ =
            std::make_unique<Loader>(file_.path(), "model", true, 1,
                                     static_cast<c10::DeviceIndex>(device));
      }
      checkpointed_ = use;
      nodes_ = nodes;
      edges_ = edges;
    }
#else
    (void)device;
    (void)nodes;
    (void)edges;
#endif
    return checkpointed_ ? *loader_ : standard;
  }

 private:
  const GraphMemoryPlan plan_;
  std::int64_t nodes_ = -1, edges_ = -1;
  bool checkpointed_ = false;
  TempFile file_;
  std::unique_ptr<Loader> loader_;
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
    fold->constants_ = metadata["charge_state_constants"].as_strings();
    fold->tempfile_ = std::make_unique<TempFile>(
        TempFile::from_zip_entry(model_path, "data/deepmd/charge_state.pt2"));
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

  std::vector<std::string> constants_;
  std::unique_ptr<TempFile> tempfile_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
};

}  // namespace ptexpt
}  // namespace deepmd
