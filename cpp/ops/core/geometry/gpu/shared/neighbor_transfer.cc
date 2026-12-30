// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "device.h"
#include "errors.h"
#include "neighbor_list.h"

int deepmd::validate_nlist_gpu_capacity(const InputNlist& nlist,
                                        const int row_capacity) {
  int max_numneigh = 0;
  for (int ii = 0; ii < nlist.inum; ++ii) {
    const int row_size = nlist.numneigh[ii];
    if (row_size > row_capacity) {
      throw deepmd::deepmd_exception_nlist_capacity(
          "Neighbor list row " + std::to_string(ii) + " contains " +
          std::to_string(row_size) +
          " neighbors, exceeding the allocated GPU row capacity " +
          std::to_string(row_capacity));
    }
    max_numneigh = std::max(max_numneigh, row_size);
  }
  return max_numneigh;
}

void deepmd::convert_nlist_gpu_device(InputNlist& gpu_nlist,
                                      InputNlist& cpu_nlist,
                                      int*& gpu_memory,
                                      const int& max_nbor_size) {
  // Each device row borrows a fixed-width slice of the caller's storage.
  // Check every source row before writing to the device.
  validate_nlist_gpu_capacity(cpu_nlist, max_nbor_size);
  const int inum = cpu_nlist.inum;

  // The list takes ownership only after all allocations and transfers succeed.
  using DeviceInts = std::unique_ptr<int, decltype(&gpuFree)>;
  DeviceInts ilist(detail::allocate_and_copy(cpu_nlist.ilist, inum), gpuFree);
  DeviceInts counts(detail::allocate_and_copy(cpu_nlist.numneigh, inum),
                    gpuFree);
  std::unique_ptr<int*, decltype(&gpuFree)> rows(
      detail::allocate_device<int*>(inum), gpuFree);
  std::vector<int*> firstneigh(inum);
  for (int ii = 0; ii < inum; ++ii) {
    firstneigh[ii] = gpu_memory + static_cast<std::size_t>(ii) * max_nbor_size;
    memcpy_host_to_device(firstneigh[ii], cpu_nlist.firstneigh[ii],
                          cpu_nlist.numneigh[ii]);
  }
  memcpy_host_to_device(rows.get(), firstneigh);
  gpu_nlist.inum = inum;
  gpu_nlist.ilist = ilist.release();
  gpu_nlist.numneigh = counts.release();
  gpu_nlist.firstneigh = rows.release();
}

void deepmd::free_nlist_gpu_device(InputNlist& gpu_nlist) {
  delete_device_memory(gpu_nlist.ilist);
  delete_device_memory(gpu_nlist.numneigh);
  delete_device_memory(gpu_nlist.firstneigh);
}
