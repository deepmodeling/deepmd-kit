// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/torch.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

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
 * swap table has dtype int32 and shape ``(nswap, 5)``. Each row records
 * the send and receive ranks, send and receive counts and the first halo
 * node to receive. A prepared device domain also holds its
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
               bool long_range) {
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
      // An empty domain uses the eager exchange. The transport vote applies
      // that choice to every rank before a collective replay can begin.
      std::tie(next.swaps, can_activate) =
          prepare_plan.call(next.send_nodes, next.swaps, next.communicator,
                            nall_nodes, required, previous_, nall_nodes > 0);
      if (long_range && can_activate) {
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

// The separate communication program reads the swap plan after the graph
// and topology inputs. Counts and indices always refer to physical atoms.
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

  at::Tensor nlocal_tensor = torch::tensor(nlocal, int32_option);
  at::Tensor nghost_tensor = torch::tensor(nghost, int32_option);

  return {sendlist_tensor, sendproc_tensor, recvproc_tensor,
          sendnum_tensor,  recvnum_tensor,  border_communicator(lmp_list.world),
          nlocal_tensor,   nghost_tensor};
}

// The positional tensor stores addresses of send lists. Keep the remapped
// lists alive through the forward pass, including swaps that relay ghosts
// received by a partition without owned atoms.
class Communication {
 public:
  Communication() = default;
  Communication(const Communication&) = delete;
  Communication& operator=(const Communication&) = delete;

  void prepare(const InputNlist& list,
               int owned,
               int ghosts,
               const std::vector<int>* selected = nullptr) {
    if (!selected ||
        selected->size() == static_cast<std::size_t>(owned + ghosts)) {
      tensors = build_comm_tensors_positional(list, list.sendlist, list.sendnum,
                                              list.recvnum, owned, ghosts);
      return;
    }

    std::vector<int> sent, received;
    remap_comm_sendlist(rows_, sent, received, list, *selected);
    std::vector<int*> pointers(list.nswap);
    for (int s = 0; s < list.nswap; ++s) {
      pointers[s] = rows_[s].data();
    }
    tensors = build_comm_tensors_positional(list, pointers.data(), sent.data(),
                                            received.data(), owned, ghosts);
  }

  // Complete-neighborhood programs require a nonempty node axis. Agreement
  // must precede the first exchange, including on ranks with no nodes.
  void check_graph_size(std::int64_t nodes, bool finite = true) const {
    static const auto minimum =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd_export::allreduce_min_int", "")
            .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
    // A negative count reports invalid coordinates in the same reduction.
    const auto local = torch::full({1}, finite ? nodes : -1, torch::kInt64);
    const auto count = minimum.call(local, tensors[5]).item<std::int64_t>();
    if (count < 0) {
      throw deepmd_exception(
          "Non-finite atom coordinates on at least one rank.");
    }
    if (!count) {
      throw deepmd_exception(
          "Multi-rank message-passing graph inference cannot run with "
          "zero owned+ghost atoms on any rank.");
    }
  }

  std::vector<at::Tensor> tensors;

 private:
  std::vector<std::vector<int>> rows_;
};

}  // namespace deepmd::runtime
