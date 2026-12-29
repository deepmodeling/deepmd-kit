// SPDX-License-Identifier: LGPL-3.0-or-later
#include "coord.h"
#include "gelu.h"

// check_musa links this caller without running it or allocating device memory.
template <typename T>
void check_region() {
  deepmd::Region<T> region(nullptr, nullptr);
  deepmd::normalize_coord_gpu<T>(nullptr, 0, region);
  deepmd::volume_gpu<T>(nullptr, region);
}

int main() {
  check_region<float>();
  check_region<double>();
  deepmd::gelu_gpu<double>(nullptr, nullptr, 0);
}
