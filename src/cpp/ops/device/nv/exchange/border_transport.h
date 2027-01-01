// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <nccl.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

#include "exchange/border_exchange.h"

#if NCCL_VERSION_CODE >= 22300 && defined(__linux__) && CUDART_VERSION >= 12050
#define DEEPMD_NCCL_REGISTRATION
#endif

namespace deepmd::border {

using Count = std::int64_t;
using Tensor = at::Tensor;

struct Plan;
struct Partition;
struct Group;
struct Buffers;

struct Transport;
struct RegisteredPackets;

#ifdef DEEPMD_NCCL_REGISTRATION
// A generation borrows the registered packet halves from its transport.
// The minimum row capacity is negotiated across the entire partition.
struct PacketRegistration {
  Tensor send, receive;
  Count max_row_bytes = 0;
  bool enabled = false;

  void bind(const RegisteredPackets& packets,
            const at::Device& device,
            Count max_bytes);
  bool accepts(Count row_bytes) const {
    return enabled && row_bytes <= max_row_bytes;
  }
};
#endif

#ifdef DEEPMD_NCCL_REGISTRATION
// The same endpoint may occur in several swaps. Keep its direction and
// group position, including the exact NCCL count since it can affect the
// selected channels. Local copies support arbitrary in-capacity lengths.
struct Route {
  int group;
  int swap;
  int peer;
  int network_rows;
  bool receive;

  bool operator==(const Route& other) const {
    return group == other.group && swap == other.swap && peer == other.peer &&
           network_rows == other.network_rows && receive == other.receive;
  }
};

using PacketFormat =
    std::tuple<at::ScalarType, bool, std::array<Count, kBorderFieldCount>>;

struct Warmup {
  std::optional<Count> gathered_rows;
  std::vector<Route> routes;
  std::set<PacketFormat> completed;
};
#endif

BorderActivation activate_transport(Plan& plan);
void nccl_exchange_rows(const Plan& plan,
                        const double* send,
                        double* receive,
                        const Count* offsets,
                        Count columns,
                        RowExchange direction);
void nccl_sum(const Plan& plan,
              const double* local,
              double* total,
              Count count);
void stage_transport(Plan& plan, const Plan& prior);

template <class T>
void nccl_exchange(const Plan& plan,
                   const Group& group,
                   BorderRows<T> rows,
                   const Buffers& buffers,
                   bool reverse);

#ifdef DEEPMD_NCCL_REGISTRATION
template <class T>
void record_packet(Plan& plan, BorderRows<T> rows, Count columns, bool reverse);
#endif

}  // namespace deepmd::border
