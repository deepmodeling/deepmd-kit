// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <type_traits>
#include <vector>

#ifdef DEEPMD_CANONICAL_BINDING
#ifdef LMPPLUGIN
#include "canonical_binding.h"
#include "canonical_profile.h"
#else
#include "deepmd/canonical_binding.h"
#include "deepmd/canonical_profile.h"
#endif
#endif

#include "brick_neighbor_list.h"
#include "compact_canonical_graph_kokkos.h"
#include "model_frame.h"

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
  const DP_HaloExchange* halo = nullptr;
  bool collective = false;
  bool fold = false;
  bool retry = false;

  CanonicalEdgeStorage edge_storage(bool independent) const {
    using Storage = CanonicalEdgeStorage;
    if (collective) {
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
        halo && (fold || model.canonical_graph_requires_halo());
    const bool source =
        atomic_virial || model.canonical_graph_requires_source_csr();
    return {exchange ? halo : nullptr,
            source ? graph.d_source_row_ptr.data() : nullptr,
            source ? graph.d_source_order.data() : nullptr};
  }
};

// Halo exchange of the extended node set of a decomposed system, the forward
// communication of the Kokkos brick communication in model-node space
// (DP_HaloExchange) for feature exchange and reverse force accumulation.
// A single-block model uses only the reverse direction. The exchange
// gathers the send lists directly on the device when the mapping is the
// identity. Otherwise it projects each swap onto the surviving model nodes
// when the borders or membership change.
template <class DeviceType>
class CompactCanonicalHalo {
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;

 public:
  // A collective change of model settings ends the fixed layout even if
  // the next evaluation reuses the physical neighbor list.
  void invalidate() { halo.plan_generation = 0; }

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
      lmp->error->all(FLERR,
                      "A model with further message-passing blocks requires "
                      "Kokkos brick swaps for ghost features. Use comm_style "
                      "brick.");
    }
    if (nodes.refreshed || !halo.plan_generation) {
      rebuild(*brick, list, nodes, lmp->atom->nlocal, group,
              nodes.unique_sources ? lmp->world : MPI_COMM_NULL, stream);
    }

    CanonicalDomain domain;
    domain.halo = &halo;
    domain.collective = stream && (!model.long_range || streams);
    const bool shared = eligible && stream && streams;
    domain.fold = shared && !atomic_virial;
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    // The edge extent remains stable across intermittent atomic tallies.
    domain.retry = shared && (model.source_csr || graph.scheduled_reuse());
#endif
    // The plan votes on empty domains and stream availability across ranks.
    // A return-only plan has no consumer when the vote fails.
    return model.reads_halo || domain.fold ? domain : CanonicalDomain{};
  }

  // The explicit graph program borrows a host pointer for each swap. Its
  // nodes retain the physical image order after NULL atoms are removed.
  deepmd_compat::InputNlist projected_neighbors(Comm& comm,
                                                const Graph& graph,
                                                MPI_Comm* world) {
    auto* brick = dynamic_cast<CommKokkos*>(&comm);
    if (!brick) {
      // A local model needs no swaps. Preserve the partition size so a
      // model requiring an exchange rejects the missing plan on every rank.
      return deepmd_compat::InputNlist(0, nullptr, nullptr, nullptr, 0, nullptr,
                                       nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, comm.nprocs);
    }
    const auto& nodes = graph.nodes;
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
        sendproc.data(), recvproc.data(), world, comm.nprocs);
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
               const CanonicalNodesKokkos<DeviceType>& nodes,
               int nlocal,
               MPI_Comm group,
               MPI_Comm images,
               bool has_stream) {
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
    // Ranks without any nodes skip model evaluation. Every rank still joins
    // border reconstruction, so they agree here to use ordinary point-to-point
    // swaps on such a partition. A ghost-only rank can forward rows as usual.
    int ready[] = {nodes.total > 0, has_stream};
    if (group != MPI_COMM_NULL) {
      MPI_Allreduce(MPI_IN_PLACE, ready, 2, MPI_INT, MPI_MIN, group);
    } else {
      ready[0] = 0;
    }
    const int collective = ready[0];
    streams = collective && ready[1];
    if (collective) {
      const int* map = mapping ? nodes.d_loc2model.data() : nullptr;
      mark_candidates(list, nlocal, nodes.owned, nodes.total, map);
    }
    // Replacing a builder must not reuse another plan's generation in
    // a still-live model. Only equality within a rank is significant.
    static std::atomic<std::uint64_t> generation{0};
    halo = {plan.count,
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
  DP_HaloExchange halo = {};
  bool streams = false;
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
        world_(world),
        validation_(this, vote)
#endif
  {
#ifdef DEEPMD_CANONICAL_BINDING
    if (row_bound) {
      bound_.emplace(graph.d_destination_row_ptr.data(), row_bound);
    }
    const auto* halo = domain.halo;
    if (!halo) {
      return;
    }
    if (halo->d_required && graph.nodes.owned > 0) {
      interior_.emplace(halo->d_required, graph.nodes.owned);
    }
    if (domain.collective && halo->collective && graph.fixed_extent && fixed) {
      epoch_.emplace(halo, halo->plan_generation);
    }
    if (domain.fold) {
      fold_.emplace(halo, true);
    }
    if (domain.retry) {
      retry_.emplace(halo, &validation_);
    }
#endif
  }

  bool repeat() {
#ifdef DEEPMD_CANONICAL_BINDING
    if (retry_ && validation_.overflow()) {
      epoch_.reset();
      graph_.retry(true);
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
    int overflow = self.graph_.overflow(complete);
    MPI_Allreduce(MPI_IN_PLACE, &overflow, 1, MPI_INT, MPI_LOR, self.world_);
    return overflow != 0;
  }

  Graph& graph_;
  MPI_Comm world_;
  deepmd::CanonicalRetry validation_;
  std::optional<deepmd::CanonicalRowBound> bound_;
  std::optional<deepmd::CanonicalInterior> interior_;
  std::optional<deepmd::CanonicalHaloEpoch> epoch_;
  std::optional<deepmd::CanonicalForceFold> fold_;
  std::optional<deepmd::CanonicalRetry::Binding> retry_;
#endif
};

// Reverse communication returns per-atom outputs to physical owners.
// Kokkos brick swaps through MPI without device access stage only the
// packed ghost values in pinned buffers. The disjoint indices within each
// swap and the reverse swap order reproduce the host accumulation order.
// Other communicators and device-aware swaps use LAMMPS reverse_comm.
template <class DeviceType, class Buffer>
class CompactCanonicalGhostFold {
  using Value = std::remove_const_t<typename Buffer::t_dev::value_type>;

 public:
  // Fold ``rows``, ``width`` values for every local and ghost atom in atom
  // order on the host. Afterwards the rows of the local atoms hold their
  // folded values.
  template <class PairKokkos>
  void fold(Comm* comm,
            MPI_Comm world,
            PairKokkos* pair,
            std::vector<double>& rows,
            const int width) {
    reserve_rows(rows.size());
    k_rows.modify_host();
    std::copy(rows.begin(), rows.end(), k_rows.view_host().data());
    k_rows.template sync<DeviceType>();
    fold_rows(comm, world, pair, width);
    k_rows.sync_host();
    std::copy_n(k_rows.view_host().data(), rows.size(), rows.begin());
  }

  // The centroid tally is additive. A folded local domain already has
  // one row per contributing owner. Extended domains map and fold all nine
  // components on the device before staging only the owned rows.
  template <class PairKokkos>
  void tally_centroid(LAMMPS* lmp,
                      PairKokkos* pair,
                      const CanonicalNodesKokkos<DeviceType>& nodes,
                      Kokkos::View<double*, DeviceType> values,
                      double scale,
                      double** tally) {
    if (!nodes.extended) {
      tally_local(nodes, values, scale, tally);
      return;
    }
    const int local = lmp->atom->nlocal;
    const int total = local + lmp->atom->nghost;
    const auto model2loc = nodes.d_model2loc;
    Kokkos::Array<int, 9> components;
    std::copy_n(kModelVirial, 9, components.data());
    reserve_rows(9 * static_cast<std::size_t>(total));
    k_rows.clear_sync_state();
    k_rows.template modify<DeviceType>();
    auto rows = k_rows.template view<DeviceType>();
    Kokkos::deep_copy(typename DeviceType::execution_space(), rows, 0.0);
    Kokkos::parallel_for(
        "compact_canonical:centroid",
        Kokkos::RangePolicy<DeviceType>(0, nodes.total),
        KOKKOS_LAMBDA(const int m) {
          const int atom = model2loc(m);
          for (int k = 0; k < 9; ++k) {
            rows(9 * atom + k) = scale * values(9 * m + components[k]);
          }
        });
    if (!dynamic_cast<CommKokkos*>(lmp->comm)) {
      k_rows.sync_host();
    }
    fold_rows(lmp->comm, lmp->world, pair, 9);
    auto host = k_rows.view_host();
    if (k_rows.need_sync_host()) {
      const auto owned = Kokkos::make_pair(0, 9 * local);
      Kokkos::deep_copy(Kokkos::subview(host, owned),
                        Kokkos::subview(rows, owned));
    }
    k_rows.clear_sync_state();
    for (int i = 0; i < local; ++i) {
      for (int k = 0; k < 9; ++k) {
        tally[i][k] += host(9 * i + k);
      }
    }
  }

  // Whether the fold runs on rows rather than on the outputs of the pair.
  bool folds_rows() const { return row_width > 0; }

  // Pack and unpack the rows: on the host for a communication style other
  // than the Kokkos brick communication, on the device otherwise.
  int pack_rows(const int n, const int first, double* buf) const {
    const auto h_rows = k_rows.view_host();
    std::copy_n(h_rows.data() + static_cast<std::size_t>(first) * row_width,
                static_cast<std::size_t>(n) * row_width, buf);
    return n * row_width;
  }
  void unpack_rows(const int n, const int* list, const double* buf) {
    k_rows.modify_host();
    auto h_rows = k_rows.view_host();
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < row_width; ++k) {
        h_rows(static_cast<std::size_t>(list[i]) * row_width + k) +=
            buf[i * row_width + k];
      }
    }
  }
  int pack_rows(const int n, const int first, Buffer& buf) {
    auto d_buf = buf.template view<DeviceType>();
    auto d_rows = k_rows.template view<DeviceType>();
    const int width = row_width;
    Kokkos::parallel_for(
        "compact_canonical:pack_rows", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          for (int k = 0; k < width; ++k) {
            d_buf(width * i + k) = d_rows(width * (first + i) + k);
          }
        });
    return n * width;
  }
  void unpack_rows(const int n, DAT::tdual_int_1d list, Buffer& buf) {
    k_rows.template modify<DeviceType>();
    auto d_buf = buf.template view<DeviceType>();
    auto d_list = list.template view<DeviceType>();
    auto d_rows = k_rows.template view<DeviceType>();
    const int width = row_width;
    Kokkos::parallel_for(
        "compact_canonical:unpack_rows", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          const int j = d_list(i);
          for (int k = 0; k < width; ++k) {
            d_rows(width * j + k) += d_buf(width * i + k);
          }
        });
  }

  template <class PairKokkos>
  void fold(Comm* comm, MPI_Comm world, PairKokkos* pair, const int size) {
    // The condition under which CommKokkos::reverse_comm(Pair*) takes its
    // host path for a pair whose reverse communication runs on the device;
    // LAMMPS names the flag "classic" before its 10Sep2025 release.
    auto* kokkos_comm = dynamic_cast<CommKokkos*>(comm);
#if LAMMPS_VERSION_NUMBER < 20250910
    const bool host_path =
        kokkos_comm != nullptr && kokkos_comm->reverse_pair_comm_classic;
#else
    const bool host_path =
        kokkos_comm != nullptr && kokkos_comm->reverse_pair_comm_legacy;
#endif
    if (!host_path) {
      comm->reverse_comm(pair, size);
      return;
    }
    const auto [nswap, sendnum, recvnum, sendproc, recvproc, firstrecv,
                sendlists] = KokkosBrickPlan::read(*kokkos_comm);
    int capacity = 0;
    for (int iswap = 0; iswap < nswap; ++iswap) {
      capacity =
          std::max(capacity, size * std::max(sendnum[iswap], recvnum[iswap]));
    }
    reserve(capacity);
    sendlists.sync_device();
    const MPI_Datatype type =
        std::is_same<Value, float>::value ? MPI_FLOAT : MPI_DOUBLE;
    auto d_send = send.template view<DeviceType>();
    auto d_recv = recv.template view<DeviceType>();
    for (int iswap = nswap - 1; iswap >= 0; --iswap) {
      const int nsend = pair->pack_reverse_comm_kokkos(recvnum[iswap],
                                                       firstrecv[iswap], send);
      auto sendlist = Kokkos::subview(sendlists, iswap, Kokkos::ALL);
      if (sendproc[iswap] == comm->me) {
        pair->unpack_reverse_comm_kokkos(sendnum[iswap], sendlist, send);
        continue;
      }
      const int nrecv = size * sendnum[iswap];
      // A copy between views without an execution space waits for the device
      // before and after it, so the packed values are complete when sent and
      // the received ones are on the device before they are added.
      Kokkos::deep_copy(Kokkos::subview(h_send, Kokkos::make_pair(0, nsend)),
                        Kokkos::subview(d_send, Kokkos::make_pair(0, nsend)));
      MPI_Request request;
      if (sendnum[iswap] > 0) {
        MPI_Irecv(h_recv.data(), nrecv, type, sendproc[iswap], 0, world,
                  &request);
      }
      if (recvnum[iswap] > 0) {
        MPI_Send(h_send.data(), nsend, type, recvproc[iswap], 0, world);
      }
      if (sendnum[iswap] > 0) {
        MPI_Wait(&request, MPI_STATUS_IGNORE);
      }
      Kokkos::deep_copy(Kokkos::subview(d_recv, Kokkos::make_pair(0, nrecv)),
                        Kokkos::subview(h_recv, Kokkos::make_pair(0, nrecv)));
      pair->unpack_reverse_comm_kokkos(sendnum[iswap], sendlist, recv);
    }
  }

  size_t memory_usage() const {
    return compact_dual_bytes(send) + compact_dual_bytes(recv) +
           compact_dual_bytes(k_rows) + compact_view_bytes(h_send) +
           compact_view_bytes(h_recv) + compact_view_bytes(h_local_virial);
  }

 private:
  void tally_local(const CanonicalNodesKokkos<DeviceType>& nodes,
                   Kokkos::View<double*, DeviceType> values,
                   double scale,
                   double** tally) {
    if (!nodes.owned) {
      return;
    }
    const auto model2loc = nodes.k_model2loc.view_host();
    const auto count = 9 * static_cast<std::size_t>(nodes.owned);
    if (h_local_virial.extent(0) < count) {
      h_local_virial =
          decltype(h_local_virial)("compact_canonical:local_virial", count);
    }
    const auto rows = Kokkos::make_pair(std::size_t{0}, count);
    auto host = Kokkos::subview(h_local_virial, rows);
    Kokkos::deep_copy(host, Kokkos::subview(values, rows));
    for (int m = 0; m < nodes.owned; ++m) {
      const int i = nodes.has_null_types ? model2loc(m) : m;
      add_model_virial(tally[i], host.data() + 9 * m, scale, 1., 9);
    }
  }

  void reserve_rows(std::size_t count) {
    if (k_rows.extent(0) < count) {
      k_rows = DAT::tdual_double_1d("compact_canonical:fold_rows", count);
    }
  }

  template <class PairKokkos>
  void fold_rows(Comm* comm, MPI_Comm world, PairKokkos* pair, int width) {
    row_width = width;
    fold(comm, world, pair, width);
    row_width = 0;
  }

  void reserve(const int capacity) {
    if (static_cast<int>(send.extent(0)) >= capacity) {
      return;
    }
    send = Buffer("compact_canonical:fold_send", capacity);
    recv = Buffer("compact_canonical:fold_recv", capacity);
    h_send = Kokkos::View<Value*, Kokkos::SharedHostPinnedSpace>(
        "compact_canonical:fold_send_host", capacity);
    h_recv = Kokkos::View<Value*, Kokkos::SharedHostPinnedSpace>(
        "compact_canonical:fold_recv_host", capacity);
  }

  // The pair packs into and unpacks from the device views of the buffers;
  // only the packed values of a swap are staged in the pinned host views.
  Buffer send, recv;
  Kokkos::View<Value*, Kokkos::SharedHostPinnedSpace> h_send, h_recv;
  Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> h_local_virial;
  // A nonzero row width selects the centroid or ensemble pack callbacks.
  DAT::tdual_double_1d k_rows;
  int row_width = 0;
};

}  // namespace LAMMPS_NS
