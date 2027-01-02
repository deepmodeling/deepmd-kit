// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <deepmd/c_api.h>

#include <vector>

#include "pointers.h"

namespace LAMMPS_NS {

// Keep each brick swap in its original direction. Later sends may read
// rows received in an earlier stage, including on ranks without centers.
class BrickExchange {
 public:
  void bind(Comm* comm,
            MPI_Comm world,
            const std::vector<int>& slots,
            int owned);
  const DP_Partition* partition() const {
    return domain.size ? &domain : nullptr;
  }
  std::vector<double> copy_conditions(const std::vector<double>& local,
                                      int width,
                                      const std::vector<int>& rows);

 private:
  struct Swap {
    int from, to;
    std::vector<int> send, receive;
  };
  DP_Partition domain{};
  MPI_Comm group{};
  std::vector<Swap> swaps;
  template <typename T>
  DP_Status exchange(const DP_View& src,
                     DP_Buffer& dst,
                     const DP_Stream* stream,
                     bool reverse);
  DP_Status ready(DP_Status local);
  static DP_Status transfer(
      void*, const DP_View*, DP_Buffer*, const DP_Stream*, bool);
  static DP_Status frame_sum(void*,
                             const DP_View*,
                             DP_Buffer*,
                             const DP_Stream*);
  static DP_Status agree(void*, DP_Status, DP_Status*);
};

}  // namespace LAMMPS_NS
