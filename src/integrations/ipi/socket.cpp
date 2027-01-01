// SPDX-License-Identifier: LGPL-3.0-or-later
// Adapted from the i-PI socket interface by Joshua More and Michele Ceriotti.
// The original copyright notice and permission terms are in socket.LICENSE.

#include "socket.h"

#include <netdb.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstring>
#include <memory>
#include <stdexcept>

namespace ipi {
namespace {

int connect_to(const sockaddr* address,
               socklen_t length,
               const std::string& name) {
  const int fd = socket(address->sa_family, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(), "Opening " + name);
  }
  if (connect(fd, address, length) != 0) {
    const int error = errno;
    close(fd);
    throw std::system_error(error, std::generic_category(),
                            "Connecting to " + name);
  }
  return fd;
}

}  // namespace

Socket::Socket(const std::string& host, uint16_t port) {
  if (host.empty() || host.find('\0') != std::string::npos) {
    throw std::invalid_argument("Expected a nonempty host without null bytes.");
  }
  if (port == 0) {
    const std::string path = "/tmp/ipi_" + host;
    sockaddr_un address{};
    if (path.size() >= sizeof(address.sun_path)) {
      throw std::invalid_argument("Unix socket path is too long: " + path);
    }
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    fd_ = connect_to(reinterpret_cast<const sockaddr*>(&address),
                     sizeof(address), path);
    return;
  }

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* addresses;
  const std::string service = std::to_string(port);
  const int status =
      getaddrinfo(host.c_str(), service.c_str(), &hints, &addresses);
  if (status != 0) {
    throw std::runtime_error("Cannot resolve " + host + ": " +
                             gai_strerror(status));
  }
  std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> address(addresses,
                                                             freeaddrinfo);
  fd_ = connect_to(address->ai_addr, address->ai_addrlen, host + ":" + service);
}

Socket::~Socket() { close(fd_); }

void Socket::read_exact(void* data, size_t bytes) const {
  transfer(fd_, static_cast<char*>(data), bytes, ::read,
           "Error reading from socket", ECONNRESET);
}

void Socket::write_all(const void* data, size_t bytes) const {
  transfer(fd_, static_cast<const char*>(data), bytes, ::write,
           "Error writing to socket", EPIPE);
}

}  // namespace ipi
