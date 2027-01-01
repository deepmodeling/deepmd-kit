// SPDX-License-Identifier: LGPL-3.0-or-later
#include <mpi.h>

#include <cstdio>
#include <stdexcept>

#include "submission.h"

namespace {
using namespace LAMMPS_NS;

struct Counts {
  int capacity = 0;
  int delivered = 0;
};

DP_Status agree(void* context, DP_Status local, DP_Status* common) {
  const int priority = local == DP_OK                      ? 0
                       : local == DP_INSUFFICIENT_CAPACITY ? 1
                                                           : 2;
  int group;
  MPI_Allreduce(&priority, &group, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  *common = group == 0   ? DP_OK
            : group == 1 ? DP_INSUFFICIENT_CAPACITY
                         : DP_INVALID_ARGUMENT;
  if (*common == DP_INSUFFICIENT_CAPACITY) {
    ++static_cast<Counts*>(context)->capacity;
  }
  return DP_OK;
}

// The pair lies entirely on rank one. Neither domain has ghost rows.
DP_Status exchange(void*,
                   const DP_View* src,
                   DP_Buffer* dst,
                   const DP_Stream*) {
  return src->layout.shape[0] && dst->layout.shape[0] ? DP_INVALID_ARGUMENT
                                                      : DP_OK;
}

DP_Status sum(void* context,
              const DP_View* share,
              DP_Buffer* result,
              const DP_Stream*) {
  MPI_Allreduce(share->data, result->data, 9, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  ++static_cast<Counts*>(context)->delivered;
  return DP_OK;
}

void run(const char* path, int rank) {
  constexpr DP_Device cpu{DP_CPU, 0};
  deepmd::Program program(path);
  const auto* entry = program.describe().entries[0].entry_id;
  deepmd::Session driver(program, entry, cpu), member(program, entry, cpu);
  Counts counts;
  const int64_t n = rank ? 2 : 0;
  DP_Partition partition{rank,     2,        n,   1,    &counts,
                         exchange, exchange, sum, agree};
  const int64_t xyz[]{n, 3}, grid[]{3, 3}, lines = n + 1, rows[]{1, n, 3};
  const double x[]{0, 0, 0, 2, 0, 0}, cell[]{20, 0, 0, 0, 20, 0, 0, 0, 20};
  const int64_t types[2]{}, offsets[]{0, 1, 2}, sources[]{1, 0}, images[6]{};
  FrameInputs frame;
  frame.positions = {x, {cpu, DP_FLOAT64, 2, xyz, nullptr, sizeof x}};
  frame.types = {types, {cpu, DP_INT64, 1, &n, nullptr, sizeof types}};
  frame.cell = {cell, {cpu, DP_FLOAT64, 2, grid, nullptr, sizeof cell}};
  const DP_Neighbors neighbors{
      {offsets, {cpu, DP_INT64, 1, &lines, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, &n, nullptr, sizeof sources}},
      {images, {cpu, DP_INT64, 2, xyz, nullptr, sizeof images}},
      nullptr};

  OutputRequest first;
  first.add("force");
  first.add("virial");
  auto driving = frame.evaluate(driver, first, neighbors, &partition);
  double force[6]{17};
  DP_Buffer scratch{force,
                    {cpu, DP_FLOAT64, 3, rows, nullptr, 5 * sizeof(double)}};
  OutputRequest second;
  second.add("force", rank ? &scratch : nullptr);
  second.add("virial");
  {
    auto result = frame.evaluate(member, second, neighbors, &partition);
    const auto values = result.get_output("force").values;
    if (!counts.capacity || counts.delivered != 2 || force[0] != 17 ||
        (rank && (values.data == force ||
                  *static_cast<const double*>(values.data) != 2))) {
      throw std::runtime_error("Failed to replace the short force buffer");
    }
  }

  // A short input on the empty peer takes precedence over a replaceable
  // destination. Neither rank can deliver the second member.
  if (!rank) {
    frame.cell.layout.accessible_bytes = 0;
  }
  counts.capacity = 0;
  try {
    frame.evaluate(member, second, neighbors, &partition);
    throw std::runtime_error("Accepted an incomplete cell");
  } catch (const deepmd::Error& error) {
    if (error.status != DP_INSUFFICIENT_CAPACITY || counts.capacity != 1 ||
        counts.delivered != 2 || force[0] != 17) {
      throw;
    }
  }

  frame.cell.layout.accessible_bytes = sizeof cell;
  // A capacity rejection must not mask a malformed destination, including
  // one after the first short buffer in the same request.
  const auto reject = [&](const DP_Buffer& values, const DP_Buffer* valid) {
    OutputRequest request;
    request.add("force", rank ? &values : nullptr, rank ? valid : nullptr);
    request.add("virial");
    counts.capacity = 0;
    try {
      frame.evaluate(member, request, neighbors, &partition);
      throw std::runtime_error("Accepted an invalid output buffer");
    } catch (const deepmd::Error& error) {
      if (error.status != DP_INVALID_ARGUMENT || counts.capacity ||
          counts.delivered != 2 || force[0] != 17) {
        throw;
      }
    }
  };
  const int64_t wrong[]{1, 3, 3};
  uint8_t mask[2]{};
  DP_Buffer valid{mask, {cpu, DP_BOOL, 2, wrong, nullptr, 1}};
  reject(scratch, &valid);
  valid.layout.shape = rows;
  valid.layout.dtype = DP_FLOAT32;
  reject(scratch, &valid);
  valid.layout.dtype = DP_BOOL;
  valid.data = force;
  reject(scratch, &valid);
  auto misaligned = scratch;
  misaligned.data = reinterpret_cast<uint8_t*>(force) + 1;
  reject(misaligned, nullptr);

  // A zero-byte probe has no memory to alias and permits a null address.
  scratch.data = nullptr;
  scratch.layout.accessible_bytes = 0;
  frame.evaluate(member, second, neighbors, &partition);
  if (!counts.capacity || counts.delivered != 3) {
    throw std::runtime_error("Failed to replace a zero-byte destination");
  }
  scratch.data = force;
  scratch.layout.accessible_bytes = sizeof force;
  auto result = frame.evaluate(member, second, neighbors, &partition);
  const auto original = driving.get_output("force").values;
  if (counts.delivered != 4 ||
      (rank &&
       (result.get_output("force").values.data != force || force[0] != 2 ||
        force[3] != -2 || *static_cast<const double*>(original.data) != 2))) {
    throw std::runtime_error("Incorrect destination or stale driving result");
  }
}
}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    if (argc != 2 || size != 2) {
      throw std::runtime_error("Expected two ranks and a CPU domain program");
    }
    run(argv[1], rank);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
