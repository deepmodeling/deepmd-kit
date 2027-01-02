// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "protocol.h"
#include "socket.h"

namespace {

void check(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

void test_short_transfers() {
  const std::string message = "READY       HAVEDATA    ";
  std::string wire;
  int calls = 0;
  auto write = [&](int, const char* data, size_t bytes) -> int {
    if (++calls == 1 || calls == 3) {
      errno = EINTR;
      return -1;
    }
    const auto count = std::min<size_t>(bytes, 3);
    wire.append(data, count);
    return count;
  };
  ipi::transfer(0, message.data(), message.size(), write, "write", EPIPE);
  check(wire == message, "Short writes changed the headers.");

  size_t offset = 0;
  auto read = [&](int, char* data, size_t bytes) -> int {
    if (++calls % 2 == 0) {
      errno = EINTR;
      return -1;
    }
    const auto count = std::min({bytes, wire.size() - offset, size_t{5}});
    std::memcpy(data, wire.data() + offset, count);
    offset += count;
    return count;
  };
  std::string header(ipi::header_size, ' ');
  for (const auto* expected : {"READY       ", "HAVEDATA    "}) {
    ipi::transfer(0, header.data(), header.size(), read, "read", ECONNRESET);
    check(header == expected, "Short reads crossed a message boundary.");
  }

  for (const int error : {0, EIO}) {
    auto stop = [=](int, const char*, size_t) {
      errno = error;
      return error ? -1 : 0;
    };
    try {
      ipi::transfer(0, message.data(), message.size(), stop, "write", EPIPE);
      throw std::runtime_error("A failed write was accepted.");
    } catch (const std::system_error& e) {
      check(e.code().value() == (error ? error : EPIPE), "Wrong write error.");
    }
  }
}

void test_nonfinite_reply() {
  std::string reply;
  double energy = 0, force[6] = {}, virial[9] = {};
  auto reject = [&](double& component, const char* field) {
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
      component = invalid;
      try {
        ipi::encode_forces(reply, 2, energy, force, virial);
      } catch (const std::runtime_error& error) {
        check(std::strstr(error.what(), field), "Incorrect failing component.");
        continue;
      }
      throw std::runtime_error("Nonfinite reply accepted.");
    }
    component = 0;
  };
  reject(energy, "energy");
  reject(force[5], "force[5]");
  reject(virial[7], "virial[7]");
}

void test_virial_order() {
  // An isotropic potential can hide a missing transpose behind a symmetric W.
  const double virial[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const double force[] = {0, 0, 0};
  std::string reply;
  ipi::encode_forces(reply, 1, 0, force, virial);
  const auto offset =
      ipi::header_size + sizeof(double) + sizeof(int32_t) + sizeof(force);
  double wire[9];
  check(reply.copy(reinterpret_cast<char*>(wire), sizeof(wire), offset) ==
            sizeof(wire),
        "Incomplete virial.");
  const double expected[] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
  for (size_t i = 0; i < 9; ++i) {
    check(std::abs(wire[i] * 27.211386246 - expected[i]) < 1e-7,
          "Incorrect virial component or unit.");
  }
}

}  // namespace

int main() {
  try {
    test_short_transfers();
    test_virial_order();
    test_nonfinite_reply();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
