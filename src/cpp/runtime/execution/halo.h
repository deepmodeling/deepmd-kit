// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/torch.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "../../ops/torch/comm/border_protocol.h"
#include "canonical_graph.h"
#include "common.h"
#include "errors.h"
#include "neighbor_list.h"

namespace deepmd::runtime {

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
 * @brief Halo exchange for a compact canonical message-passing model.
 *
 * The device holds the int32 indices of nodes sent by each swap. The CPU
 * swap table has dtype int32 and shape ``(nswap, kBorderSwapColumns)``.
 * Each row records the send and receive ranks, row counts and first halo
 * node to receive. A prepared device domain also holds immutable frame
 * counts and, for a collective plan, the partition handle.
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
          torch::zeros({0, kBorderSwapColumns}, int32_option)};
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
  auto swaps = torch::empty({nswap, kBorderSwapColumns},
                            torch::TensorOptions().dtype(torch::kInt32));
  int* const table = swaps.data_ptr<int>();
  for (int s = 0; s < nswap; ++s) {
    auto* row = table + static_cast<std::int64_t>(s) * kBorderSwapColumns;
    row[kBorderSendRank] = sendproc[s];
    row[kBorderReceiveRank] = recvproc[s];
    row[kBorderSendCount] = sendnum[s];
    row[kBorderReceiveCount] = recvnum[s];
    row[kBorderFirstReceive] = firstrecv[s];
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

// Border operators receive the MPI handle by value in an aligned int64
// slot. Compact canonical halos instead carry the address of the handle.
inline at::Tensor border_communicator(const void* world) {
  std::int64_t slot = 0;
#ifdef USE_MPI
  static_assert(sizeof(MPI_Comm) <= sizeof(slot));
  if (world) {
    std::memcpy(&slot, world, sizeof(MPI_Comm));
  }
#endif
  return torch::full(
      {1}, slot,
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64));
}

// No rank may begin an exchange after another rank has rejected its
// local inputs. Use the graph eligibility vote to report preparation errors
// and preserve the original diagnostic on the failing rank.
struct DomainCheck {
  bool finite = true;
  bool reject_empty = false;
};

template <class Prepare>
void prepare_domain(const void* world, Prepare prepare) {
  if (!world) {
    prepare();
    return;
  }
  DomainCheck check;
  std::exception_ptr failure;
  try {
    check = prepare();
  } catch (const std::exception&) {
    failure = std::current_exception();
  }
  static const auto minimum =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("deepmd_export::allreduce_min_int", "")
          .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
  const std::int64_t vote = failure              ? -2
                            : !check.finite      ? -1
                            : check.reject_empty ? 0
                                                 : 1;
  const auto local = torch::full({1}, vote, torch::kInt64);
  const auto agreed =
      minimum.call(local, border_communicator(world)).item<std::int64_t>();
  if (failure) {
    std::rethrow_exception(failure);
  }
  if (agreed == -2) {
    throw deepmd_exception("Domain preparation failed on another rank.");
  }
  if (agreed == -1) {
    throw deepmd_exception("Non-finite atom coordinates on at least one rank.");
  }
  if (!agreed) {
    throw deepmd_exception(
        "Multi-rank message-passing graph inference cannot run with "
        "zero owned+ghost atoms on any rank.");
  }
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
               bool long_range) {
    const bool collective = halo.collective && halo.plan_generation != 0;
    HaloTensors next;
    std::optional<at::Tensor> required;
    prepare_domain(collective ? world : nullptr, [&] {
      next = halo_tensors(halo, device, nloc, nall_nodes);
      const auto options = next.send_nodes.options().dtype(torch::kInt64);
      next.n_node = torch::full({1}, nall_nodes, options);
      next.n_local = torch::full({1}, nloc, options);
      if (collective) {
        next.communicator = communicator_tensor(world);
        if (halo.d_required) {
          required = torch::from_blob(const_cast<int*>(halo.d_required),
                                      {nall_nodes}, next.send_nodes.options());
        }
      }
      return DomainCheck{};
    });
    bool can_activate = false;
    if (collective) {
      using Prepare = std::tuple<at::Tensor, bool>(
          const at::Tensor&, const at::Tensor&, const at::Tensor&, std::int64_t,
          const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
          bool);
      static const auto prepare_plan =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("deepmd::prepare_border_exchange", "")
              .typed<Prepare>();
      // An empty domain uses the eager exchange. The transport vote applies
      // that choice to every rank before a collective replay can begin.
      std::tie(next.swaps, can_activate) =
          prepare_plan.call(next.send_nodes, next.swaps, next.communicator,
                            nall_nodes, required, previous_, nall_nodes > 0);
      if (long_range && device.is_cuda()) {
        using Domains =
            at::Tensor(const at::Tensor&, const at::Tensor&, std::int64_t);
        static const auto prepare_domains =
            c10::Dispatcher::singleton()
                .findSchemaOrThrow("deepmd::prepare_domain_exchange", "")
                .typed<Domains>();
        next.communicator =
            prepare_domains.call(next.communicator, next.swaps, nloc);
      }
      // Ranks without nodes skip the model. Keep the transport of the last
      // collective generation until all ranks participate in another one.
      previous_ = next.swaps;
    }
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

// The receiving prefix grows in swap order. A later send may forward a
// ghost that has already arrived. Dropped atoms need no feature exchange.
inline void check_host_swaps(const InputNlist& list,
                             int owned,
                             int total,
                             int retained_ghosts) {
  if (!list.nswap && !retained_ghosts) {
    return;
  }
  if (list.nswap < 0 ||
      (list.nswap && (!list.sendproc || !list.recvproc || !list.sendnum ||
                      !list.recvnum || !list.firstrecv || !list.sendlist))) {
    throw deepmd_exception(
        "A nonempty communication plan requires all swap arrays.");
  }
  int next = owned;
  for (int s = 0; s < list.nswap; ++s) {
    const int sent = list.sendnum[s], received = list.recvnum[s];
    if (sent < 0 || received < 0) {
      throw deepmd_exception("Communication swap counts must be nonnegative.");
    }
    if (sent && !list.sendlist[s]) {
      throw deepmd_exception(
          "A nonempty communication swap requires a non-null sendlist row.");
    }
    if (received > total - next || (received && list.firstrecv[s] != next)) {
      throw deepmd_exception(
          "Communication must receive consecutive ghost rows.");
    }
    for (int k = 0; k < sent; ++k) {
      const int row = list.sendlist[s][k];
      if (row < 0 || row >= next) {
        throw deepmd_exception(
            "A swap can send only owned or earlier-received rows.");
      }
    }
    next += received;
  }
  if (next != total) {
    throw deepmd_exception("Communication swaps must cover all ghost rows.");
  }
}

// A host plan uses physical atom indices, including ghosts propagated by
// earlier swaps. The two program layouts share selection and ownership.
// The host pointer layout borrows each row through the end of evaluation.
// A main-program halo uses the same rows concatenated on the model device.
class HostExchange {
 public:
  HostExchange() = default;
  HostExchange(const HostExchange&) = delete;
  HostExchange& operator=(const HostExchange&) = delete;

  void prepare(const InputNlist& list,
               int owned,
               int ghosts,
               const torch::Device* halo_device = nullptr,
               const std::vector<int>* selected = nullptr,
               int original_ghosts = 0) {
    const int total =
        selected ? static_cast<int>(selected->size()) : owned + ghosts;
    check_host_swaps(list, selected ? total - original_ghosts : owned, total,
                     ghosts);
    auto** rows = list.sendlist;
    auto* sent = list.sendnum;
    auto* received = list.recvnum;
    std::vector<int> send_counts, receive_counts;
    std::vector<int*> pointers;
    if (selected && total != owned + ghosts) {
      remap_comm_sendlist(rows_, send_counts, receive_counts, list, *selected);
      pointers.reserve(list.nswap);
      for (auto& row : rows_) {
        pointers.push_back(row.data());
      }
      rows = pointers.data();
      sent = send_counts.data();
      received = receive_counts.data();
    }
    if (halo_device) {
      halo_ = upload(list, rows, sent, received, owned, *halo_device);
    } else {
      pack(list, rows, sent, received, owned, ghosts);
    }
  }

  const std::vector<at::Tensor>& inputs() const { return inputs_; }
  const HaloTensors* halo() const { return halo_ ? &*halo_ : nullptr; }

 private:
  static HaloTensors upload(const InputNlist& list,
                            int** rows,
                            const int* sent,
                            const int* received,
                            int owned,
                            const torch::Device& device) {
    std::vector<int> first(list.nswap);
    std::int64_t count = 0;
    for (int s = 0; s < list.nswap; ++s) {
      first[s] = owned;
      owned += received[s];
      count += sent[s];
    }
    auto nodes = torch::empty({count}, torch::kInt32);
    auto* output = nodes.data_ptr<int>();
    for (int s = 0; s < list.nswap; ++s) {
      if (sent[s]) {
        output = std::copy_n(rows[s], sent[s], output);
      }
    }
    return {nodes.to(device),
            halo_swap_table(list.nswap, list.sendproc, list.recvproc, sent,
                            received, first.data())};
  }

  enum Slot : std::size_t {
    kSendRows,
    kSendRanks,
    kReceiveRanks,
    kSendCounts,
    kReceiveCounts,
    kCommunicator,
    kOwned,
    kGhosts,
    kInputCount,
  };

  // The separate communication program reads these inputs after the graph
  // and topology. Counts and indices always refer to physical atoms.
  void pack(const InputNlist& list,
            int** rows,
            int* sent,
            int* received,
            int owned,
            int ghosts) {
    const auto counts =
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32);
    const auto addresses = counts.dtype(torch::kInt64);
    const int swaps = list.nswap;
    // Clone the host arrays into 16-byte-aligned storage for AOTInductor.
    // The pointers still refer to the original or remapped send rows.
    // Those rows must remain alive through the forward pass.
    inputs_.resize(kInputCount);
    inputs_[kSendRows] = torch::from_blob(rows, {swaps}, addresses).clone();
    inputs_[kSendRanks] =
        torch::from_blob(list.sendproc, {swaps}, counts).clone();
    inputs_[kReceiveRanks] =
        torch::from_blob(list.recvproc, {swaps}, counts).clone();
    inputs_[kSendCounts] = torch::from_blob(sent, {swaps}, counts).clone();
    inputs_[kReceiveCounts] =
        torch::from_blob(received, {swaps}, counts).clone();
    inputs_[kCommunicator] = border_communicator(list.world);
    inputs_[kOwned] = torch::tensor(owned, counts);
    inputs_[kGhosts] = torch::tensor(ghosts, counts);
  }

  std::optional<HaloTensors> halo_;
  std::vector<at::Tensor> inputs_;
  std::vector<std::vector<int>> rows_;
};

}  // namespace deepmd::runtime
