// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#ifdef DEEPMD_CANONICAL_BINDING
#include "deepmd/canonical_binding.h"
#endif

#include "brick_neighbor_list.h"
#include "compact_canonical_graph_kokkos.h"
#include "model_common.h"

namespace LAMMPS_NS {

// Model requirements apply to the whole ensemble. Per-atom virials can
// additionally request a source ordering on an individual step.
struct CanonicalRequirements {
  bool reads_halo = false;
  bool source_csr = false;
  bool single_model = true;
  bool long_range = false;

  template <class Model>
  void include(const Model& model) {
    reads_halo |= model.canonical_graph_requires_halo();
    source_csr |= model.canonical_graph_requires_source_csr();
  }

  bool single_short_range() const { return single_model && !long_range; }
};

// The partition selects storage before materializing the edge list. Only
// collective plans with a common stream can consume folded force fields.
struct CanonicalDomain {
  // Each plan spans one border generation. A fixed layout may still have
  // speculative storage until all ranks cover their candidate bounds.
  struct Plan {
    DP_HaloExchange exchange = {};
    bool streams = false;
    bool fixed = false;
    bool covered = false;
  };

  Plan* plan = nullptr;
  bool fixed_storage = false;
  bool fold = false;
  bool retry = false;

  CanonicalEdgeStorage storage_policy(bool independent) const {
    using Storage = CanonicalEdgeStorage;
    if (fixed_storage) {
      return retry ? Storage::CollectiveRetry : Storage::Verlet;
    }
    return independent ? Storage::Retry : Storage::Measured;
  }

  struct Inputs {
    const DP_HaloExchange* halo;
    const std::int64_t* source_row_ptr;
    const std::int64_t* source_order;
  };

  // Storage covers the union of the ensemble. Each submission binds only
  // the inputs of its own model and the requested atomic tally.
  template <class Model, class DeviceType>
  Inputs for_model(const Model& model,
                   const CompactCanonicalGraphKokkos<DeviceType>& graph,
                   bool atomic_virial) const {
    const bool exchange =
        plan && (fold || model.canonical_graph_requires_halo());
    const bool source =
        atomic_virial || model.canonical_graph_requires_source_csr();
    return {exchange ? &plan->exchange : nullptr,
            source ? graph.d_source_row_ptr.data() : nullptr,
            source ? graph.d_source_order.data() : nullptr};
  }
};

// Translate LAMMPS brick swaps into model-node indices for feature exchange
// and reverse force accumulation. Single-block models use only the reverse
// exchange. An identity mapping allows direct device gathers. Otherwise,
// project the swaps onto retained nodes when borders or membership change.
template <class DeviceType>
class CompactCanonicalHalo {
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;

 public:
  // A collective change of model settings ends the fixed layout even if
  // the next evaluation reuses the physical neighbor list.
  void invalidate() { plan_.exchange.plan_generation = 0; }

  // A local model can reuse the brick swaps solely to return force rows.
  // A per-atom virial needs the physical ghost suffix for LAMMPS reverse.
  CanonicalDomain partition(LAMMPS* lmp,
                            const Graph& graph,
                            const NeighListKokkos<DeviceType>& list,
                            const CanonicalRequirements& model,
                            bool stream,
                            bool atomic_virial) {
    const auto& nodes = graph.nodes;
    if (!nodes.extended) {
      return {};
    }
#ifdef DEEPMD_CANONICAL_BINDING
    const bool eligible = model.single_model;
#else
    constexpr bool eligible = false;
#endif
    auto* brick = dynamic_cast<CommKokkos*>(lmp->comm);
    const auto group = plan_communicator(lmp->neighbor, lmp->world);
    if (!model.reads_halo &&
        (!eligible || atomic_virial || group == MPI_COMM_NULL || !brick)) {
      // A skipped step may have replaced the border layout.
      invalidate();
      return {};
    }
    if (!brick) {
      lmp->error->all(
          FLERR,
          "This model needs Kokkos brick communication to exchange ghost "
          "features. Use comm_style brick with Kokkos enabled.");
    }
    if (nodes.refreshed || !plan_.exchange.plan_generation) {
      rebuild(*brick, list, graph, lmp->atom->nlocal, group,
              nodes.unique_sources ? lmp->world : MPI_COMM_NULL, stream);
    }

    CanonicalDomain domain;
    domain.plan = &plan_;
    domain.fixed_storage = stream && (!model.long_range || plan_.streams);
    const bool shared = eligible && plan_.streams;
    domain.fold = shared && !atomic_virial;
    // The edge extent remains stable across intermittent atomic tallies.
    domain.retry = Graph::retry_supported && shared &&
                   (model.source_csr || graph.scheduled_reuse());
    // The plan votes on empty domains and stream availability across ranks.
    // A return-only plan has no consumer when the vote fails.
    return model.reads_halo || domain.fold ? domain : CanonicalDomain{};
  }

  // The explicit graph borrows host swap lists in physical image order.
  // Only lists that exclude NULL atoms require a projection.
  deepmd_compat::InputNlist explicit_neighbors(LAMMPS* lmp,
                                               const Graph& graph,
                                               MPI_Comm* world) {
    const auto& nodes = graph.nodes;
    if (!nodes.has_null_types) {
      return BrickNeighborList::make<deepmd_compat::InputNlist>(
          lmp->comm, lmp->error, world, nullptr);
    }
    auto* brick = dynamic_cast<CommKokkos*>(lmp->comm);
    if (!brick) {
      lmp->error->all(FLERR,
                      "For a projected DeePMD graph, use comm_style brick "
                      "with Kokkos enabled.");
    }
    if (nodes.refreshed) {
      const auto plan = KokkosBrickPlan::read(*brick);
      host_rows.resize(snapshot(plan));
      project(plan, nodes, MPI_COMM_NULL, host_rows.data());
      host_lists.resize(plan.count);
      std::size_t offset = 0;
      for (int s = 0; s < plan.count; ++s) {
        host_lists[s] = sendnum[s] ? host_rows.data() + offset : nullptr;
        offset += sendnum[s];
      }
    }
    return deepmd_compat::InputNlist(
        0, nullptr, nullptr, nullptr, static_cast<int>(host_lists.size()),
        sendnum.data(), recvnum.data(), firstrecv.data(), host_lists.data(),
        sendproc.data(), recvproc.data(), world, brick->nprocs);
  }

  size_t memory_usage() const {
    return compact_view_bytes(d_sendlist) + compact_view_bytes(d_required) +
           sizeof(int*) * host_lists.capacity() +
           sizeof(int) * (sendproc.capacity() + recvproc.capacity() +
                          sendnum.capacity() + recvnum.capacity() +
                          firstrecv.capacity() + host_rows.capacity());
  }

  template <class Lists>
  void gather(Lists& sendlists) {
    sendlists.sync_device();
    auto lists = sendlists.template view<DeviceType>();
    auto gathered = d_sendlist;
    std::int64_t offset = 0;
    for (int iswap = 0; iswap < static_cast<int>(sendnum.size()); ++iswap) {
      Kokkos::parallel_for(
          "compact_canonical:halo_send",
          Kokkos::RangePolicy<DeviceType>(0, sendnum[iswap]),
          KOKKOS_LAMBDA(const int i) {
            gathered(offset + i) = lists(iswap, i);
          });
      offset += sendnum[iswap];
    }
  }

  // The full LAMMPS neighbor list includes the skin and bounds every
  // destination row until the next rebuild, even as atoms and the cell move.
  // The compact graph of just the current step would omit possible sources.
  void mark_candidates(const NeighListKokkos<DeviceType>& list,
                       int nlocal,
                       int owned,
                       int nall,
                       const int* map) {
    if (d_required.extent(0) < static_cast<std::size_t>(nall)) {
      d_required = Kokkos::View<int*, DeviceType>(
          "compact_canonical:halo_required", nall);
    }
    const auto atoms = list.d_ilist;
    const auto counts = list.d_numneigh;
    const auto neighbors = list.d_neighbors;
    const auto required = d_required;
    Kokkos::deep_copy(typename DeviceType::execution_space(), required, 0);
    Kokkos::parallel_for(
        "compact_canonical:halo_candidates",
        Kokkos::RangePolicy<DeviceType>(0, list.inum),
        KOKKOS_LAMBDA(const int center) {
          const int i = atoms(center);
          const int row = map ? map[i] : i;
          if (row < 0) {
            return;
          }
          bool inner = true;
          for (int k = 0; k < counts(i); ++k) {
            const int j = neighbors(i, k) & NEIGHMASK;
            if (j < nlocal) {
              continue;
            }
            const int node = map ? map[j] : j;
            if (node >= owned) {
              Kokkos::atomic_exchange(&required(node), 1);
              inner = false;
            }
          }
          // A periodic image of an owned source is local even when its
          // physical neighbor slot lies beyond the owned atom prefix.
          required(row) = inner ? -1 : 0;
        });
  }

 private:
  // Forced per-step rebuilds never reuse a border plan. Use ordered MPI
  // directly and avoid a collective snapshot and pruning on every step.
  static MPI_Comm plan_communicator(const Neighbor* neighbor, MPI_Comm world) {
    return !neighbor->dist_check && neighbor->every == 1 && neighbor->delay <= 1
               ? MPI_COMM_NULL
               : world;
  }

  std::int64_t snapshot(const KokkosBrickPlan::Swaps& plan) {
    sendproc.assign(plan.sendproc, plan.sendproc + plan.count);
    recvproc.assign(plan.recvproc, plan.recvproc + plan.count);
    sendnum.assign(plan.sendnum, plan.sendnum + plan.count);
    recvnum.assign(plan.recvnum, plan.recvnum + plan.count);
    firstrecv.assign(plan.firstrecv, plan.firstrecv + plan.count);
    return std::accumulate(sendnum.begin(), sendnum.end(), std::int64_t{0});
  }

  void rebuild(CommKokkos& comm,
               const NeighListKokkos<DeviceType>& list,
               const Graph& graph,
               int nlocal,
               MPI_Comm group,
               MPI_Comm images,
               bool has_stream) {
    const auto& nodes = graph.nodes;
    const auto plan = KokkosBrickPlan::read(comm);
    const auto total = snapshot(plan);
    if (static_cast<std::int64_t>(d_sendlist.extent(0)) < total) {
      d_sendlist =
          Kokkos::View<int*, DeviceType>("compact_canonical:halo_send", total);
    }
    const auto* mapping = nodes.halo_mapping();
    if (mapping) {
      auto host = Kokkos::create_mirror_view(d_sendlist);
      const auto count = project(plan, nodes, images, host.data());
      if (count) {
        const auto range = Kokkos::make_pair(std::int64_t{0}, count);
        Kokkos::deep_copy(Kokkos::subview(d_sendlist, range),
                          Kokkos::subview(host, range));
      }
    } else {
      gather(plan.lists);
    }
    // A rank without nodes can skip inference, so the partition uses
    // point-to-point swaps. A ghost-only rank can still forward rows.
    // Skipping SDK preparation also requires every rank to retain its
    // layout, independently of its choice of local fill and storage.
    int collective = 0;
    plan_ = {};
    if (group != MPI_COMM_NULL) {
      int ready[] = {nodes.total > 0, has_stream,
                     graph.supports_fixed_extent(list)};
      MPI_Allreduce(MPI_IN_PLACE, ready, 3, MPI_INT, MPI_MIN, group);
      collective = ready[0];
      plan_.streams = collective && ready[1];
      plan_.fixed = plan_.streams && ready[2];
    }
    if (collective) {
      const int* map = mapping ? nodes.d_loc2model.data() : nullptr;
      mark_candidates(list, nlocal, nodes.owned, nodes.total, map);
    }
    // Replacing a builder must not reuse another plan's generation in
    // a still-live model. Only equality within a rank is significant.
    static std::atomic<std::uint64_t> generation{0};
    plan_.exchange = {plan.count,
                      sendproc.data(),
                      recvproc.data(),
                      sendnum.data(),
                      recvnum.data(),
                      firstrecv.data(),
                      d_sendlist.data(),
                      ++generation,
                      collective ? d_required.data() : nullptr,
                      collective};
  }

  // Every model node occupies its first physical receive position. Only the
  // receiver knows which of the sender's images it already holds. At a list
  // rebuild it returns this selection once, in the original brick order.
  // Later swaps can forward a row received under a different periodic image.
  std::int64_t project(const KokkosBrickPlan::Swaps& plan,
                       const CanonicalNodesKokkos<DeviceType>& nodes,
                       MPI_Comm images,
                       int* rows) {
    plan.sync_host();
    const auto lists = plan.lists.view_host();
    const auto map = nodes.halo_mapping()->view_host();
    int next = nodes.owned;
    std::int64_t offset = 0;
    std::vector<unsigned char> receive, send;
    for (std::size_t s = 0; s < sendnum.size(); ++s) {
      const int first = firstrecv[s];
      firstrecv[s] = next;
      const int count = recvnum[s];
      if (images != MPI_COMM_NULL) {
        receive.resize(count);
        send.resize(sendnum[s]);
      }
      for (int i = 0; i < count; ++i) {
        const bool unique = map(first + i) == next;
        if (images != MPI_COMM_NULL) {
          receive[i] = unique;
        }
        next += unique;
      }
      recvnum[s] = next - firstrecv[s];
      if (images != MPI_COMM_NULL && (count || sendnum[s])) {
        // Each receive slot returns one byte in the sender's brick order.
        MPI_Sendrecv(receive.data(), count, MPI_BYTE,
                     count ? recvproc[s] : MPI_PROC_NULL, 0x4450, send.data(),
                     sendnum[s], MPI_BYTE,
                     sendnum[s] ? sendproc[s] : MPI_PROC_NULL, 0x4450, images,
                     MPI_STATUS_IGNORE);
      }
      const auto begin = offset;
      for (int i = 0; i < sendnum[s]; ++i) {
        const int node = map(lists(s, i));
        if (node >= 0 && (images == MPI_COMM_NULL || send[i])) {
          rows[offset++] = node;
        }
      }
      sendnum[s] = static_cast<int>(offset - begin);
    }
    return offset;
  }

  std::vector<int> sendproc, recvproc, sendnum, recvnum, firstrecv;
  std::vector<int> host_rows;
  std::vector<int*> host_lists;
  Kokkos::View<int*, DeviceType> d_sendlist, d_required;
  CanonicalDomain::Plan plan_;
};

// A submission binds only metadata backed by this exact CSR and halo.
// All ranks close a speculative attempt with the same validation vote.
template <class DeviceType>
class CanonicalHaloBindings {
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;

 public:
  CanonicalHaloBindings(Graph& graph,
                        const CanonicalDomain& domain,
                        MPI_Comm world,
                        std::int64_t row_bound,
                        bool fixed)
#ifdef DEEPMD_CANONICAL_BINDING
      : graph_(graph),
        plan_(domain.plan),
        world_(world),
        validation_(this, vote)
#endif
  {
#ifdef DEEPMD_CANONICAL_BINDING
    if (row_bound) {
      bound_.emplace(graph.d_destination_row_ptr.data(), row_bound);
    }
    if (!plan_) {
      return;
    }
    const auto* halo = &plan_->exchange;
    if (halo->d_required && graph.nodes.owned > 0) {
      interior_.emplace(halo->d_required, graph.nodes.owned);
    }
    if (plan_->fixed && fixed) {
      epoch_.emplace(halo, halo->plan_generation);
    }
    if (domain.fold) {
      fold_.emplace(halo, true);
    }
    if (domain.retry && !plan_->covered) {
      retry_.emplace(halo, &validation_);
    }
#endif
  }

  bool repeat() {
#ifdef DEEPMD_CANONICAL_BINDING
    if (retry_ && validation_.overflow()) {
      epoch_.reset();
      graph_.retry(true);
      plan_->covered = plan_->fixed;
      validation_.repeat();
      return true;
    }
#endif
    return false;
  }

 private:
#ifdef DEEPMD_CANONICAL_BINDING
  static bool vote(void* context, bool complete) {
    auto& self = *static_cast<CanonicalHaloBindings*>(context);
    // Combine the capacity proof with validation. Once every fixed
    // extent covers its candidate bound the remaining steps can omit
    // this vote without changing the captured force layout.
    auto& graph = self.graph_;
    int status[] = {graph.overflow(complete),
                    graph.edge_storage < graph.nodes.candidates.total};
    MPI_Allreduce(MPI_IN_PLACE, status, 2, MPI_INT, MPI_LOR, self.world_);
    self.plan_->covered = self.plan_->fixed && !status[1];
    return status[0] != 0;
  }

  Graph& graph_;
  CanonicalDomain::Plan* plan_;
  MPI_Comm world_;
  deepmd::CanonicalRetry validation_;
  std::optional<deepmd::CanonicalRowBound> bound_;
  std::optional<deepmd::CanonicalInterior> interior_;
  std::optional<deepmd::CanonicalHaloEpoch> epoch_;
  std::optional<deepmd::CanonicalForceFold> fold_;
  std::optional<deepmd::CanonicalRetry::Binding> retry_;
#endif
};

}  // namespace LAMMPS_NS
