// SPDX-License-Identifier: LGPL-3.0-or-later
#include "exchange.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

#include "comm_brick.h"
#include "deepmd/deepmd.hpp"
#ifdef LMP_KOKKOS
#include <cuda_runtime_api.h>

#include "comm_kokkos.h"
#endif

using namespace LAMMPS_NS;

namespace {
// MPI accesses host storage only. A device packet is copied on the SDK's
// production stream. Finish the copy before MPI or storage reclamation.
DP_Status copy_packet(void* dst,
                      const void* src,
                      size_t bytes,
                      const DP_Stream* stream) {
  if (!bytes) {
    return DP_OK;
  }
  if (!stream) {
    std::memcpy(dst, src, bytes);
    return DP_OK;
  }
#ifdef LMP_KOKKOS
  const auto handle = static_cast<cudaStream_t>(stream->handle);
  if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, handle) !=
          cudaSuccess ||
      cudaStreamSynchronize(handle) != cudaSuccess) {
    return DP_RUNTIME_ERROR;
  }
  return DP_OK;
#else
  return DP_UNSUPPORTED;
#endif
}

// Form pointers to protected members through the derived type and apply
// them to the actual communicator owned by LAMMPS.
struct Routing : CommBrick {
  struct Plan {
    int count;
    const int *send_count, *receive_count, *to, *from, *first;
    int** send;
  };
  static Plan read(CommBrick& c) {
    return {c.*&Routing::nswap,    c.*&Routing::sendnum,
            c.*&Routing::recvnum,  c.*&Routing::sendproc,
            c.*&Routing::recvproc, c.*&Routing::firstrecv,
            c.*&Routing::sendlist};
  }
};
#ifdef LMP_KOKKOS
struct DeviceRouting : CommKokkos {
  static void sync(CommKokkos& c) {
    (c.*&DeviceRouting::k_sendlist).sync_host();
  }
};
#endif
}  // namespace

void BrickExchange::bind(Comm* comm,
                         MPI_Comm world,
                         const std::vector<int>& slots,
                         int owned) {
  auto* brick = dynamic_cast<CommBrick*>(comm);
  if (!brick) {
    throw deepmd::Error(DP_UNSUPPORTED,
                        "DeePMD domain entries require comm_style brick.");
  }
#ifdef LMP_KOKKOS
  if (auto* kk = dynamic_cast<CommKokkos*>(comm)) {
    DeviceRouting::sync(*kk);
  }
#endif
  group = world;
  const auto plan = Routing::read(*brick);
  swaps.resize(plan.count);
  for (int i = 0; i < plan.count; ++i) {
    auto& swap = swaps[i];
    swap.from = plan.from[i];
    swap.to = plan.to[i];
    swap.send.clear();
    swap.receive.clear();
    for (int k = 0; k < plan.send_count[i]; ++k) {
      const int row = slots[plan.send[i][k]];
      if (row >= 0) {
        swap.send.push_back(row);
      }
    }
    for (int k = 0; k < plan.receive_count[i]; ++k) {
      const int row = slots[plan.first[i] + k];
      if (row >= 0) {
        swap.receive.push_back(row);
      }
    }
  }
  domain = {comm->me,
            comm->nprocs,
            owned,
            domain.generation + 1,
            this,
            [](void* p, const DP_View* v, DP_Buffer* b, const DP_Stream* s) {
              return transfer(p, v, b, s, false);
            },
            [](void* p, const DP_View* v, DP_Buffer* b, const DP_Stream* s) {
              return transfer(p, v, b, s, true);
            },
            frame_sum,
            agree};
}

DP_Status BrickExchange::agree(void* p, DP_Status local, DP_Status* common) {
  const auto group = static_cast<BrickExchange*>(p)->group;
  const int rank = local == DP_OK                      ? 0
                   : local == DP_INSUFFICIENT_CAPACITY ? 1
                                                       : local + 2;
  int result = 0;
  if (MPI_Allreduce(&rank, &result, 1, MPI_INT, MPI_MAX, group) !=
      MPI_SUCCESS) {
    return DP_RUNTIME_ERROR;
  }
  *common = result == 0   ? DP_OK
            : result == 1 ? DP_INSUFFICIENT_CAPACITY
                          : result - 2;
  return DP_OK;
}

DP_Status BrickExchange::ready(DP_Status local) {
  DP_Status common;
  return agree(this, local, &common) == DP_OK ? common : DP_RUNTIME_ERROR;
}

template <typename T>
DP_Status BrickExchange::exchange(const DP_View& src,
                                  DP_Buffer& dst,
                                  const DP_Stream* stream,
                                  bool reverse) {
  const size_t owned = domain.owned_count;
  const size_t ghosts = (reverse ? src.layout : dst.layout).shape[0];
  const int64_t width = src.layout.shape[1];
  size_t largest = 0;
  for (const auto& swap : swaps) {
    largest = std::max({largest, swap.send.size(), swap.receive.size()});
  }
  // Include relayed copies in private storage. Reverse sends read partial
  // gradients accumulated during later swaps, without modifying the input.
  const size_t count = owned + ghosts + 2 * largest;
  const bool fits =
      width > 0 &&
      largest <= std::numeric_limits<int>::max() / static_cast<size_t>(width) &&
      count <= std::numeric_limits<std::ptrdiff_t>::max() / sizeof(T) /
                   static_cast<size_t>(width);
  std::unique_ptr<T[]> storage;
  if (fits) {
    storage.reset(new (std::nothrow) T[count * width]);
  }
  const size_t head = owned * width;
  const size_t tail = ghosts * width;
  T* rows = storage.get();
  auto local = !fits     ? DP_INVALID_ARGUMENT
               : storage ? copy_packet(rows, reverse ? dst.data : src.data,
                                       head * sizeof(T), stream)
                         : DP_OUT_OF_MEMORY;
  if (local == DP_OK && reverse) {
    local = copy_packet(rows + head, src.data, tail * sizeof(T), stream);
  }
  const auto common = ready(local);
  if (common != DP_OK) {
    return common;
  }
  T* send = rows + (owned + ghosts) * width;
  T* receive = send + largest * width;
  const auto dtype = std::is_same_v<T, double> ? MPI_DOUBLE : MPI_FLOAT;
  for (size_t step = 0; step < swaps.size(); ++step) {
    const auto& swap = swaps[reverse ? swaps.size() - 1 - step : step];
    const auto& out = reverse ? swap.receive : swap.send;
    const auto& in = reverse ? swap.send : swap.receive;
    for (size_t i = 0; i < out.size(); ++i) {
      std::copy_n(rows + out[i] * width, width, send + i * width);
    }
    if (MPI_Sendrecv(send, out.size() * width, dtype,
                     reverse ? swap.from : swap.to, 0, receive,
                     in.size() * width, dtype, reverse ? swap.to : swap.from, 0,
                     group, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
      return DP_RUNTIME_ERROR;
    }
    for (size_t i = 0; i < in.size(); ++i) {
      auto* dest = rows + in[i] * width;
      const auto* source = receive + i * width;
      if (reverse) {
        for (int64_t c = 0; c < width; ++c) {
          dest[c] += source[c];
        }
      } else {
        std::copy_n(source, width, dest);
      }
    }
  }
  return copy_packet(dst.data, rows + (reverse ? 0 : head),
                     (reverse ? head : tail) * sizeof(T), stream);
}

DP_Status BrickExchange::transfer(void* p,
                                  const DP_View* src,
                                  DP_Buffer* dst,
                                  const DP_Stream* stream,
                                  bool reverse) {
  auto& self = *static_cast<BrickExchange*>(p);
  if (src->layout.dtype == DP_FLOAT64) {
    return self.exchange<double>(*src, *dst, stream, reverse);
  }
  if (src->layout.dtype == DP_FLOAT32) {
    return self.exchange<float>(*src, *dst, stream, reverse);
  }
  return DP_UNSUPPORTED;
}

DP_Status BrickExchange::frame_sum(void* p,
                                   const DP_View* src,
                                   DP_Buffer* dst,
                                   const DP_Stream* stream) {
  auto& self = *static_cast<BrickExchange*>(p);
  const auto& layout = src->layout;
  int count = 1;
  for (uint32_t i = 0; i < layout.rank; ++i) {
    if (layout.shape[i] <= 0 ||
        layout.shape[i] > std::numeric_limits<int>::max() / count) {
      return DP_INVALID_ARGUMENT;
    }
    count *= layout.shape[i];
  }
  MPI_Datatype type;
  switch (layout.dtype) {
    case DP_FLOAT64:
      type = MPI_DOUBLE;
      break;
    case DP_FLOAT32:
      type = MPI_FLOAT;
      break;
    case DP_INT64:
      type = MPI_LMP_BIGINT;
      break;
    default:
      return DP_UNSUPPORTED;
  }
  int width;
  if (MPI_Type_size(type, &width) != MPI_SUCCESS) {
    return DP_RUNTIME_ERROR;
  }
  const size_t bytes = static_cast<size_t>(count) * width;
  std::unique_ptr<unsigned char[]> host;
  if (stream) {
    host.reset(new (std::nothrow) unsigned char[bytes]);
    const auto common =
        self.ready(host ? copy_packet(host.get(), src->data, bytes, stream)
                        : DP_OUT_OF_MEMORY);
    if (common != DP_OK) {
      return common;
    }
  }
  if (MPI_Allreduce(stream ? MPI_IN_PLACE : src->data,
                    stream ? host.get() : dst->data, count, type, MPI_SUM,
                    self.group) != MPI_SUCCESS) {
    return DP_RUNTIME_ERROR;
  }
  return stream ? copy_packet(dst->data, host.get(), bytes, stream) : DP_OK;
}

std::vector<double> BrickExchange::copy_conditions(
    const std::vector<double>& local, int width, const std::vector<int>& rows) {
  const int64_t owned = partition() ? domain.owned_count : rows.size();
  const int64_t copies = static_cast<int64_t>(rows.size()) - owned;
  const int64_t sent[] = {owned, width}, received[] = {copies, width};
  std::vector<double> values(rows.size() * width);
  for (int64_t i = 0; i < owned; ++i) {
    std::copy_n(local.data() + static_cast<int64_t>(rows[i]) * width, width,
                values.data() + i * width);
  }
  if (!partition()) {
    return values;
  }
  const DP_View source{values.data(),
                       {{DP_CPU, 0},
                        DP_FLOAT64,
                        2,
                        sent,
                        nullptr,
                        owned * width * sizeof(double)}};
  DP_Buffer target{copies ? values.data() + owned * width : nullptr,
                   {{DP_CPU, 0},
                    DP_FLOAT64,
                    2,
                    received,
                    nullptr,
                    copies * width * sizeof(double)}};
  if (exchange<double>(source, target, nullptr, false) != DP_OK) {
    throw deepmd::Error(DP_RUNTIME_ERROR,
                        "Failed to refresh ghost atomic conditions.");
  }
  return values;
}
