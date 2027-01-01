// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>

namespace ipi {

// A short transfer advances only the bytes actually consumed. EINTR leaves
// the remaining field intact, including after a successful partial transfer.
template <typename Byte, typename Operation>
void transfer(int fd,
              Byte* data,
              size_t bytes,
              Operation operation,
              const char* context,
              int no_progress) {
  while (bytes != 0) {
    const auto count = operation(fd, data, bytes);
    if (count > 0) {
      data += count;
      bytes -= count;
    } else if (count == 0 || errno != EINTR) {
      throw std::system_error(count == 0 ? no_progress : errno,
                              std::generic_category(), context);
    }
  }
}

class Socket {
 public:
  // A zero port selects the local i-PI socket /tmp/ipi_<host>.
  Socket(const std::string& host, uint16_t port);
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  ~Socket();

  void read_exact(void* data, size_t bytes) const;
  void write_all(const void* data, size_t bytes) const;

 private:
  int fd_;
};

}  // namespace ipi
