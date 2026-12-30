// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

// Intra-node copy-engine transport for a registered CUDA border allocation.
// Only the immutable plan setup uses MPI and local file descriptors. All
// data movement and handshakes are stream operations during graph capture.

#include <cuda.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <thread>
#include <utility>
#include <vector>

#if defined(__GNUC__)
#pragma weak cudaGetDriverEntryPointByVersion
#endif

namespace deepmd::border_ipc {

// Resolve the driver entry points through the runtime. The operator library
// remains loadable on hosts that do not provide these optional capabilities.
struct Driver {
  bool available = true;

  template <class Function>
  Function resolve(const char* symbol) {
    void* address = nullptr;
    if (!cudaGetDriverEntryPointByVersion ||
        cudaGetDriverEntryPointByVersion(symbol, &address, 12000,
                                         cudaEnableDefault) != cudaSuccess ||
        !address) {
      available = false;
      return nullptr;
    }
    return reinterpret_cast<Function>(address);
  }

#define DEEPMD_IPC_FUNCTION(name, symbol) \
  decltype(&symbol) name = resolve<decltype(&symbol)>(#symbol)
  DEEPMD_IPC_FUNCTION(retain, cuMemRetainAllocationHandle);
  DEEPMD_IPC_FUNCTION(properties, cuMemGetAllocationPropertiesFromHandle);
  DEEPMD_IPC_FUNCTION(granularity, cuMemGetAllocationGranularity);
  DEEPMD_IPC_FUNCTION(export_fd, cuMemExportToShareableHandle);
  DEEPMD_IPC_FUNCTION(import_fd, cuMemImportFromShareableHandle);
  DEEPMD_IPC_FUNCTION(reserve, cuMemAddressReserve);
  DEEPMD_IPC_FUNCTION(map, cuMemMap);
  DEEPMD_IPC_FUNCTION(access, cuMemSetAccess);
  DEEPMD_IPC_FUNCTION(release, cuMemRelease);
  DEEPMD_IPC_FUNCTION(unmap, cuMemUnmap);
  DEEPMD_IPC_FUNCTION(free, cuMemAddressFree);
  DEEPMD_IPC_FUNCTION(write, cuStreamWriteValue32);
  DEEPMD_IPC_FUNCTION(wait, cuStreamWaitValue32);
#undef DEEPMD_IPC_FUNCTION
};

inline const Driver& driver() {
  static const Driver api;
  return api;
}

inline std::size_t allocation_granularity(int device) {
  const auto& api = driver();
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  std::size_t bytes = 0;
  if (!api.available ||
      api.granularity(&bytes, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) !=
          CUDA_SUCCESS) {
    return 0;
  }
  return bytes;
}

// ncclMemAlloc can return a legacy allocation on devices without VMM.
// Only a retained physical allocation can safely back an imported mapping.
inline bool supports_registration(void* address) {
  CUmemGenericAllocationHandle handle;
  const auto& api = driver();
  if (!api.available || api.retain(&handle, address) != CUDA_SUCCESS) {
    return false;
  }
  return api.release(handle) == CUDA_SUCCESS;
}

struct Descriptor {
  explicit Descriptor(int fd = -1) : value(fd) {}
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
  ~Descriptor() {
    if (value >= 0) {
      close(value);
    }
  }
  int release() noexcept { return std::exchange(value, -1); }
  int value;
};

// MPI carries the endpoint and the expected credentials only inside the
// caller's shared-memory domain. A Linux abstract listener creates no files.
struct Endpoint {
  int rank;
  pid_t pid;
  uid_t uid;
  sockaddr_un address;
  socklen_t length;
  std::size_t bytes;
  std::size_t extent;
};

inline bool listen_local(int fd, Endpoint& local) {
  auto* address = reinterpret_cast<sockaddr*>(&local.address);
  local.address.sun_family = AF_UNIX;
  local.length = sizeof(local.address);
  return fd >= 0 && !bind(fd, address, sizeof(sa_family_t)) &&
         !getsockname(fd, address, &local.length) && !listen(fd, SOMAXCONN);
}

using Clock = std::chrono::steady_clock;

// All socket operations for one peer share a deadline. An interrupted
// syscall or a readiness race must not restart the timeout.
inline bool wait_socket(int fd, short events, Clock::time_point deadline) {
  pollfd event{fd, events, 0};
  for (;;) {
    const auto left =
        std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
    if (left.count() <= 0) {
      return false;
    }
    const int status = poll(&event, 1, static_cast<int>(left.count()));
    if (status >= 0) {
      return status && (event.revents & events);
    }
    if (errno != EINTR && errno != EAGAIN) {
      return false;
    }
  }
}

template <class Operation>
int socket_io(int fd,
              short events,
              Clock::time_point deadline,
              Operation operation) {
  while (Clock::now() < deadline) {
    const auto result = operation();
    if (result >= 0) {
      return static_cast<int>(result);
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno != EAGAIN || !wait_socket(fd, events, deadline)) {
      break;
    }
  }
  return -1;
}

inline int connect_local(int listener,
                         const Endpoint& peer,
                         bool server,
                         Clock::time_point deadline) {
  constexpr int flags = SOCK_CLOEXEC | SOCK_NONBLOCK;
  if (server) {
    return socket_io(listener, POLLIN, deadline, [&] {
      return accept4(listener, nullptr, nullptr, flags);
    });
  }
  const auto* address = reinterpret_cast<const sockaddr*>(&peer.address);
  while (Clock::now() < deadline) {
    Descriptor fd(socket(AF_UNIX, SOCK_SEQPACKET | flags, 0));
    if (fd.value < 0) {
      break;
    }
    if (connect(fd.value, address, peer.length) == 0) {
      return fd.release();
    }
    if (errno == EAGAIN) {
      // A full Unix-domain accept queue does not make the unconnected
      // socket pollable. Retry with a fresh descriptor after a short delay.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } else if (errno != EINTR) {
      break;
    }
  }
  return -1;
}

// SCM_RIGHTS installs descriptors even when the payload or the control
// record is truncated. The padding of one control record can hold a second
// descriptor. Reject malformed packets and release every installed handle.
inline int take_descriptor(msghdr& message, int count) {
  auto* header = CMSG_FIRSTHDR(&message);
  if (!header || header->cmsg_level != SOL_SOCKET ||
      header->cmsg_type != SCM_RIGHTS || header->cmsg_len < CMSG_LEN(0)) {
    return -1;
  }
  const auto bytes = header->cmsg_len - CMSG_LEN(0);
  const bool valid = count == 1 && bytes == sizeof(int) &&
                     !(message.msg_flags & (MSG_TRUNC | MSG_CTRUNC));
  for (std::size_t i = 0; i + sizeof(int) <= bytes; i += sizeof(int)) {
    int fd;
    std::memcpy(&fd, CMSG_DATA(header) + i, sizeof(fd));
    if (valid) {
      return fd;
    }
    close(fd);
  }
  return -1;
}

inline int exchange_fd(int listener,
                       int fd,
                       const Endpoint& peer,
                       bool server) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(500);
  Descriptor channel(connect_local(listener, peer, server, deadline));
  ucred credentials{};
  socklen_t length = sizeof(credentials);
  if (channel.value < 0 ||
      getsockopt(channel.value, SOL_SOCKET, SO_PEERCRED, &credentials,
                 &length) ||
      length != sizeof(credentials) || credentials.uid != geteuid() ||
      credentials.pid != peer.pid) {
    return -1;
  }
  char payload = 0;
  iovec byte{&payload, 1};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  const auto packet = [&] {
    std::memset(control, 0, sizeof(control));
    msghdr message{};
    message.msg_iov = &byte;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    return message;
  };
  auto outgoing = packet();
  auto* header = CMSG_FIRSTHDR(&outgoing);
  header->cmsg_level = SOL_SOCKET;
  header->cmsg_type = SCM_RIGHTS;
  header->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(header), &fd, sizeof(fd));
  const int sent = socket_io(channel.value, POLLOUT, deadline, [&] {
    return sendmsg(channel.value, &outgoing, MSG_NOSIGNAL);
  });
  if (sent != 1) {
    return -1;
  }
  msghdr incoming{};
  const int received = socket_io(channel.value, POLLIN, deadline, [&] {
    incoming = packet();
    return recvmsg(channel.value, &incoming, MSG_CMSG_CLOEXEC);
  });
  return received < 0 ? -1 : take_descriptor(incoming, received);
}

constexpr auto kHandle = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

inline bool export_packet(void* data, Endpoint& local, Descriptor& fd) {
  const auto& api = driver();
  CUmemGenericAllocationHandle handle;
  if (!api.available || !data || api.retain(&handle, data) != CUDA_SUCCESS) {
    return false;
  }
  CUmemAllocationProp prop{};
  std::size_t unit = 0;
  const bool ok =
      api.properties(&prop, handle) == CUDA_SUCCESS &&
      (prop.requestedHandleTypes & kHandle) &&
      api.granularity(&unit, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) ==
          CUDA_SUCCESS &&
      api.export_fd(&fd.value, handle, kHandle, 0) == CUDA_SUCCESS;
  api.release(handle);
  if (ok) {
    local.extent = (local.extent + unit - 1) / unit * unit;
  }
  return ok;
}

// Each mapping retains a physical allocation reference. A remote process
// may retire its communicator independently, without a destructor barrier.
struct Mapping {
  CUdeviceptr base = 0;
  std::size_t extent = 0;
  CUdeviceptr receive = 0;
  CUdeviceptr signals = 0;

  Mapping() = default;
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;

  bool open(int fd, const Endpoint& peer, int device) {
    const auto& api = driver();
    CUmemGenericAllocationHandle handle;
    if (fd < 0 ||
        api.import_fd(&handle, reinterpret_cast<void*>(std::intptr_t(fd)),
                      kHandle) != CUDA_SUCCESS) {
      return false;
    }
    extent = peer.extent;
    const bool mapped = api.reserve(&base, extent, 0, 0, 0) == CUDA_SUCCESS &&
                        api.map(base, extent, 0, handle, 0) == CUDA_SUCCESS;
    api.release(handle);
    if (!mapped) {
      return false;
    }
    receive = base + peer.bytes;
    signals = receive + peer.bytes;
    // Only the importing GPU needs a local ordinal. The peer can be
    // outside this process's CUDA_VISIBLE_DEVICES mask. CUDA validates
    // the cross-device mapping when granting local read/write access.
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return api.access(base, extent, &desc, 1) == CUDA_SUCCESS;
  }

  ~Mapping() {
    if (receive) {
      driver().unmap(base, extent);
    }
    if (base) {
      driver().free(base, extent);
    }
  }
};

inline bool agree(MPI_Comm comm, int peer, int ready) {
  int other = 0;
  MPI_Sendrecv(&ready, 1, MPI_INT, peer, 0, &other, 1, MPI_INT, peer, 0, comm,
               MPI_STATUS_IGNORE);
  return ready && other;
}

struct Links {
  cudaStream_t stream = nullptr;
  std::map<int, Mapping> peers;
  CUdeviceptr signals = 0;

  // Probe remote stores and local waits before issuing a device handshake.
  // Each participant has only one partner in this round. Host confirmation
  // of the write prevents a wait on a link that cannot carry the signal.
  bool test(MPI_Comm comm, int rank, const Mapping& peer) const {
    const auto& api = driver();
    const bool sent = api.write(stream, peer.signals, 1, 0) == CUDA_SUCCESS &&
                      cudaStreamSynchronize(stream) == cudaSuccess;
    const bool delivered = agree(comm, rank, sent);
    unsigned value = 0;
    auto* word = reinterpret_cast<void*>(signals);
    const bool received =
        delivered &&
        cudaMemcpyAsync(&value, word, sizeof(value), cudaMemcpyDeviceToHost,
                        stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess && value == 1 &&
        api.wait(stream, signals, 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS;
    const bool cleared = api.write(stream, signals, 0, 0) == CUDA_SUCCESS &&
                         cudaStreamSynchronize(stream) == cudaSuccess;
    return agree(comm, rank, received && cleared);
  }

  void prepare(MPI_Comm comm,
               int rank,
               int device,
               void* data,
               std::size_t bytes,
               std::size_t extent,
               std::vector<Endpoint>& hosts) {
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                        &local);
    int me, size;
    MPI_Comm_rank(local, &me);
    MPI_Comm_size(local, &size);
    Descriptor listener(
        socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    Descriptor fd;
    Endpoint self{};
    self.pid = getpid();
    self.uid = geteuid();
    self.rank = rank;
    self.bytes = bytes;
    self.extent = extent;
    if (size > 1 && listen_local(listener.value, self) &&
        export_packet(data, self, fd)) {
      signals = reinterpret_cast<CUdeviceptr>(data) + 2 * bytes;
    }
    MPI_Allgather(&self, sizeof(self), MPI_BYTE, hosts.data(), sizeof(self),
                  MPI_BYTE, local);
    // In round r the partner function i -> r-i is an involution. Both
    // endpoints reach their rendezvous without a cycle of socket waits.
    for (int r = 0; r < size; ++r) {
      const int p = (r + size - me) % size;
      if (p == me) {
        continue;
      }
      const auto& peer = hosts[p];
      const bool ready =
          signals && peers.count(peer.rank) && self.uid == peer.uid;
      if (!agree(local, p, ready)) {
        continue;
      }
      Descriptor remote(exchange_fd(listener.value, fd.value, peer, me < p));
      auto& mapping = peers.at(peer.rank);
      const bool mapped = mapping.open(remote.value, peer, device);
      if (!agree(local, p, mapped) || !test(local, p, mapping)) {
        peers.erase(peer.rank);
      }
    }
    MPI_Comm_free(&local);
    for (auto it = peers.begin(); it != peers.end();) {
      if (!it->second.receive) {
        it = peers.erase(it);
      } else {
        ++it;
      }
    }
  }
};

}  // namespace deepmd::border_ipc
