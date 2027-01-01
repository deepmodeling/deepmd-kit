// SPDX-License-Identifier: LGPL-3.0-or-later
#include <Kokkos_Core.hpp>
#include <cassert>

void check_space(void* stream, int device) {
  const Kokkos::Cuda space;
  assert(space.cuda_stream() == stream);
  assert(space.cuda_device() == device);
}
