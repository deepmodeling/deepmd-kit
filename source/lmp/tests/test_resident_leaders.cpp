// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <mpi.h>

#include <array>
#include <cstdio>
#include <limits>

#include "../resident/leader_plan.h"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  LAMMPS_NS::deepmd_resident::LeaderPlan plan;
  for (int n = 1; n <= size; ++n) {
    MPI_Comm group;
    MPI_Comm_split(MPI_COMM_WORLD, rank < n ? 0 : MPI_UNDEFINED, rank, &group);
    if (rank >= n) {
      continue;
    }
    plan.build(rank, n);
    // Use exact integer sums. A missing local sample vetoes the last column.
    for (int veto = -1; veto < n; ++veto) {
      for (int width : {1, 4, 12}) {
        for (int op : {0, 1, 2}) {
          const bool maximum = op == 1;
          const bool mixed = op == 2;
          const int count = width + int(mixed);
          std::array<double, 13> input{}, expected{}, scratch{};
          for (int i = 0; i < width; ++i) {
            input[i] = (rank * 17 + i * 11) % 127 - 61;
          }
          MPI_Allreduce(input.data(), expected.data(), width, MPI_DOUBLE,
                        maximum ? MPI_MAX : MPI_SUM, group);
          if (mixed) {
            input[width] = rank == veto
                               ? std::numeric_limits<double>::infinity()
                               : rank + 0.125;
            MPI_Allreduce(&input[width], &expected[width], 1, MPI_DOUBLE,
                          MPI_MAX, group);
          }
          auto exchange = [&](int peer, const double* send, double* recv) {
            MPI_Sendrecv(send, send ? count : 0, MPI_DOUBLE,
                         send ? peer : MPI_PROC_NULL, 0, recv, recv ? count : 0,
                         MPI_DOUBLE, recv ? peer : MPI_PROC_NULL, 0, group,
                         MPI_STATUS_IGNORE);
          };
          plan.reduce(input.data(), scratch.data(), count, maximum, exchange,
                      mixed);
          for (int i = 0; i < count; ++i) {
            if (input[i] != expected[i]) {
              std::fprintf(stderr, "group=%d rank=%d veto=%d op=%d col=%d\n", n,
                           rank, veto, op, i);
              MPI_Abort(MPI_COMM_WORLD, 1);
            }
          }
        }
      }
    }
    MPI_Comm_free(&group);
  }
  if (!rank) {
    std::printf("Verified leader groups of size 1 through %d\n", size);
  }
  MPI_Finalize();
}
