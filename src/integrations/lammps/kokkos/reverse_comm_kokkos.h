// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>

#include "brick_neighbor_list.h"
#include "canonical_nodes_kokkos.h"
#include "model_common.h"

namespace LAMMPS_NS {

// Reverse communication returns per-atom outputs to physical owners.
// Kokkos brick swaps through MPI without device access stage only the
// packed ghost values in pinned buffers. The disjoint indices within each
// swap and the reverse swap order reproduce the host accumulation order.
// Other communicators and device-aware swaps use LAMMPS reverse_comm.
template <class DeviceType>
class ModelGhostFold {
 public:
  using Buffer = DAT::tdual_double_1d;

  explicit ModelGhostFold(Error* error) : error_(error) {}

  // The reverse exchange addresses physical slots. Rows without model
  // nodes, including NULL atoms and folded images, contribute zero.
  void begin_rows(LAMMPS* lmp,
                  const CanonicalNodesKokkos<DeviceType>& nodes,
                  int columns) {
    const int atoms =
        lmp->atom->nlocal + (nodes.extended ? lmp->atom->nghost : 0);
    const auto count = static_cast<std::size_t>(atoms) * columns;
    if (k_rows.extent(0) < count) {
      k_rows = Buffer("compact_canonical:fold_rows", count);
    }
    k_rows.clear_sync_state();
    k_rows.template modify<DeviceType>();
    if (nodes.total != atoms) {
      const auto range = Kokkos::make_pair(std::size_t{0}, count);
      const auto rows = k_rows.template view<DeviceType>();
      Kokkos::deep_copy(typename DeviceType::execution_space(),
                        Kokkos::subview(rows, range), 0.);
    }
  }

  // Capture the model-unit fields before the next member reuses them.
  void store_columns(const CanonicalNodesKokkos<DeviceType>& nodes,
                     const int columns,
                     const int start,
                     const double* force,
                     const double* magnetic) {
    const auto rows = k_rows.template view<DeviceType>();
    const auto model2loc = nodes.d_model2loc;
    Kokkos::parallel_for(
        "deepmd/kk:deviation", Kokkos::RangePolicy<DeviceType>(0, nodes.total),
        KOKKOS_LAMBDA(const int m) {
          const auto offset =
              static_cast<std::size_t>(model2loc(m)) * columns + start;
          const auto source = 3 * static_cast<std::size_t>(m);
          for (int d = 0; d < 3; ++d) {
            rows(offset + d) = force[source + d];
            if (magnetic) {
              rows(offset + d + 3) = magnetic[source + d];
            }
          }
        });
  }

  // Return ghost contributions to their owners before staging the local
  // prefix. Non-Kokkos communicators read and update the host view.
  template <class PairKokkos>
  void collect_rows(LAMMPS* lmp,
                    PairKokkos* pair,
                    int columns,
                    double* destination) {
    if (lmp->comm->nprocs > 1) {
      if (!dynamic_cast<CommKokkos*>(lmp->comm)) {
        k_rows.sync_host();
      }
      row_width = columns;
      fold(lmp->comm, lmp->world, pair, columns);
      row_width = 0;
    }
    const auto count = static_cast<std::size_t>(lmp->atom->nlocal) * columns;
    if (count && k_rows.need_sync_host()) {
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
          destination, count);
      const auto range = Kokkos::make_pair(std::size_t{0}, count);
      const auto rows = k_rows.template view<DeviceType>();
      const auto space = typename DeviceType::execution_space();
      Kokkos::deep_copy(space, host, Kokkos::subview(rows, range));
      space.fence("deepmd/kk:owned_rows");
    } else if (count && destination != k_rows.view_host().data()) {
      std::copy_n(k_rows.view_host().data(), count, destination);
    }
    k_rows.clear_sync_state();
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
    const auto model2loc = nodes.d_model2loc;
    Kokkos::Array<int, 9> components;
    std::copy_n(kModelVirial, 9, components.data());
    begin_rows(lmp, nodes, 9);
    auto rows = k_rows.template view<DeviceType>();
    Kokkos::parallel_for(
        "compact_canonical:centroid",
        Kokkos::RangePolicy<DeviceType>(0, nodes.total),
        KOKKOS_LAMBDA(const int m) {
          const int atom = model2loc(m);
          for (int k = 0; k < 9; ++k) {
            rows(9 * static_cast<std::size_t>(atom) + k) =
                scale * values(9 * static_cast<std::size_t>(m) + components[k]);
          }
        });
    auto host = k_rows.view_host();
    collect_rows(lmp, pair, 9, host.data());
    for (int i = 0; i < local; ++i) {
      for (int k = 0; k < 9; ++k) {
        tally[i][k] += host(9 * static_cast<std::size_t>(i) + k);
      }
    }
  }

  // Whether the fold runs on rows rather than on the outputs of the pair.
  bool folds_rows() const { return row_width > 0; }

  // Pack and unpack the rows: on the host for a communication style other
  // than the Kokkos brick communication, on the device otherwise.
  int pack_rows(const int n, const int first, double* buf) const {
    const int count = reverse_message_size(error_, n, row_width);
    const auto h_rows = k_rows.view_host();
    std::copy_n(h_rows.data() + static_cast<std::size_t>(first) * row_width,
                count, buf);
    return count;
  }
  void unpack_rows(const int n, const int* list, const double* buf) {
    k_rows.modify_host();
    auto h_rows = k_rows.view_host();
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < row_width; ++k) {
        h_rows(static_cast<std::size_t>(list[i]) * row_width + k) +=
            buf[static_cast<std::size_t>(i) * row_width + k];
      }
    }
  }
  int pack_rows(const int n, const int first, Buffer& buf) {
    auto d_buf = buf.template view<DeviceType>();
    auto d_rows = k_rows.template view<DeviceType>();
    const int width = row_width;
    const int count = reverse_message_size(error_, n, width);
    Kokkos::parallel_for(
        "compact_canonical:pack_rows", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          for (int k = 0; k < width; ++k) {
            d_buf(width * i + k) =
                d_rows(static_cast<std::size_t>(first + i) * width + k);
          }
        });
    return count;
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
            d_rows(static_cast<std::size_t>(j) * width + k) +=
                d_buf(static_cast<std::size_t>(i) * width + k);
          }
        });
  }

  template <class PairKokkos>
  void fold(Comm* comm, MPI_Comm world, PairKokkos* pair, const int size) {
    // Stage packed device rows only when CommKokkos would run the pair
    // exchange on the host.
    auto* kokkos_comm = dynamic_cast<CommKokkos*>(comm);
    if (!kokkos_comm || !kokkos_comm->reverse_pair_comm_legacy) {
      comm->reverse_comm(pair, size);
      return;
    }
    const auto [nswap, sendnum, recvnum, sendproc, recvproc, firstrecv,
                sendlists] = KokkosBrickPlan::read(*kokkos_comm);
    int capacity = 0;
    for (int iswap = 0; iswap < nswap; ++iswap) {
      capacity = std::max({capacity, sendnum[iswap], recvnum[iswap]});
    }
    reserve(reverse_message_size(error_, capacity, size));
    sendlists.sync_device();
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
        MPI_Irecv(h_recv.data(), nrecv, MPI_DOUBLE, sendproc[iswap], 0, world,
                  &request);
      }
      if (recvnum[iswap] > 0) {
        MPI_Send(h_send.data(), nsend, MPI_DOUBLE, recvproc[iswap], 0, world);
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
      add_model_virial(tally[i], host.data() + 9 * static_cast<std::size_t>(m),
                       scale, 1., 9);
    }
  }

  void reserve(const int capacity) {
    if (static_cast<int>(send.extent(0)) >= capacity) {
      return;
    }
    send = Buffer("compact_canonical:fold_send", capacity);
    recv = Buffer("compact_canonical:fold_recv", capacity);
    h_send = decltype(h_send)("compact_canonical:fold_send_host", capacity);
    h_recv = decltype(h_recv)("compact_canonical:fold_recv_host", capacity);
  }

  // The pair packs into and unpacks from the device views of the buffers;
  // only the packed values of a swap are staged in the pinned host views.
  Error* error_;
  Buffer send, recv;
  Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> h_send, h_recv,
      h_local_virial;
  // A nonzero row width selects the centroid or ensemble pack callbacks.
  Buffer k_rows;
  int row_width = 0;
};

}  // namespace LAMMPS_NS
