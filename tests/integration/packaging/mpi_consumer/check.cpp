// SPDX-License-Identifier: LGPL-3.0-or-later
#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <deepmd/deepmd.hpp>
#include <stdexcept>
#include <utility>

namespace {

struct Domain {
  MPI_Comm group;
  int rank;
  int endpoints = 2;
  int copies = 0;
  int owners[2]{};
  int reads = 0;
  int returns = 0;
  int sums = 0;
};

DP_Status agree(void* context, DP_Status local, DP_Status* group) {
  const auto& domain = *static_cast<Domain*>(context);
  // An invalid call takes precedence over a request for a larger buffer.
  const int priority = local == DP_OK                      ? 0
                       : local == DP_INSUFFICIENT_CAPACITY ? 1
                                                           : 2;
  int decision;
  MPI_Allreduce(&priority, &decision, 1, MPI_INT, MPI_MAX, domain.group);
  *group = decision == 0   ? DP_OK
           : decision == 1 ? DP_INSUFFICIENT_CAPACITY
                           : DP_INVALID_ARGUMENT;
  return DP_OK;
}

// Rank two holds a second copy of rank one's row. All four ranks enter
// each exchange, even when neither a local output nor a copy is needed.
template <bool Transpose>
DP_Status exchange(void* context,
                   const DP_View* source,
                   DP_Buffer* target,
                   const DP_Stream* stream) {
  auto& domain = *static_cast<Domain*>(context);
  const int rank = domain.rank;
  const int owned = rank < domain.endpoints;
  const int copies = domain.copies;
  const int width = source->layout.rank == 2 ? source->layout.shape[1] : 0;
  if (stream || source->layout.dtype != DP_FLOAT64 ||
      target->layout.dtype != DP_FLOAT64 || source->layout.rank != 2 ||
      target->layout.rank != 2 || width < 1 || width > 3 ||
      target->layout.shape[1] != width ||
      source->layout.shape[0] != (Transpose ? copies : owned) ||
      target->layout.shape[0] != (Transpose ? owned : copies)) {
    return DP_INVALID_ARGUMENT;
  }
  double rows[9]{};
  const auto* input = static_cast<const double*>(source->data);
  if (Transpose) {
    for (int i = 0; i < copies; ++i) {
      for (int j = 0; j < width; ++j) {
        rows[domain.owners[i] * width + j] += input[i * width + j];
      }
    }
  } else if (owned) {
    std::copy_n(input, width, rows + rank * width);
  }
  MPI_Allreduce(MPI_IN_PLACE, rows, domain.endpoints * width, MPI_DOUBLE,
                MPI_SUM, domain.group);
  auto* output = static_cast<double*>(target->data);
  if (Transpose) {
    ++domain.returns;
    for (int i = 0; i < owned * width; ++i) {
      output[i] += rows[rank * width + i];
    }
  } else {
    ++domain.reads;
    for (int i = 0; i < copies; ++i) {
      std::copy_n(rows + domain.owners[i] * width, width, output + i * width);
    }
  }
  return DP_OK;
}

DP_Status frame_sum(void* context,
                    const DP_View* share,
                    DP_Buffer* whole,
                    const DP_Stream*) {
  auto& domain = *static_cast<Domain*>(context);
  if (++domain.sums != domain.reads || 2 * domain.sums != domain.returns) {
    return DP_RUNTIME_ERROR;
  }
  MPI_Allreduce(share->data, whole->data, 9, MPI_DOUBLE, MPI_SUM, domain.group);
  return DP_OK;
}

void evaluate(deepmd::Session& session,
              Domain& domain,
              const char* path,
              const char* entry) {
  // The first two ranks each own one endpoint and read the other. The
  // third has only a copy. The fourth has no rows. Only rank zero asks
  // for force and virial, but the remote endpoint contributes to both.
  const auto rank = domain.rank;
  const int64_t owned = rank < 2;
  domain.copies = rank < 3;
  domain.owners[0] = rank == 1 ? 0 : 1;
  const int64_t slots = owned ? 2 : (rank == 2 ? 1 : 0);
  const DP_Device cpu{DP_CPU, 0};
  DP_Partition partition{
      rank,           4,         owned, 0, &domain, exchange<false>,
      exchange<true>, frame_sum, agree};
  double x[6]{rank == 0 ? 0.0 : 2.0, 0, 0, rank == 0 ? 2.0 : 0.0, 0, 0};
  double force[3]{17, 0, 0};
  const int64_t types[2]{};
  const double box[9]{20, 0, 0, 0, 20, 0, 0, 0, 20};
  const uint8_t pbc[3]{1, 1, 1};
  const int64_t offsets[2]{0, 1}, source = 1, shifts[3]{};
  const int64_t positions_shape[]{slots, 3}, box_shape[]{3, 3};
  const int64_t bounds[]{owned + 1}, edges[]{owned, 3}, rows[]{1, owned, 3};
  DP_View positions{slots ? x : nullptr,
                    {cpu, DP_FLOAT64, 2, positions_shape, nullptr, sizeof x}};
  DP_View cell{box, {cpu, DP_FLOAT64, 2, box_shape, nullptr, sizeof box}};
  DP_Neighbors neighbors{
      {offsets, {cpu, DP_INT64, 1, bounds, nullptr, sizeof offsets}},
      {&source, {cpu, DP_INT64, 1, edges, nullptr, sizeof source}},
      {shifts, {cpu, DP_INT64, 2, edges, nullptr, sizeof shifts}},
      nullptr};
  DP_Buffer destination{force,
                        {cpu, DP_FLOAT64, 3, rows, nullptr, sizeof force}};
  DP_OutputRequest outputs[]{{"energy", nullptr, nullptr},
                             {"force", &destination, nullptr},
                             {"virial", nullptr, nullptr}};
  DP_Call call{};
  call.frames.positions = &positions;
  call.frames.atom_types = {
      types, {cpu, DP_INT64, 1, positions_shape, nullptr, sizeof types}};
  call.frames.pbc = {pbc, {cpu, DP_BOOL, 1, box_shape, nullptr, sizeof pbc}};
  call.frames.cell = &cell;
  call.neighbors = &neighbors;
  call.partition = &partition;
  call.outputs = owned ? outputs : nullptr;
  call.output_count = rank == 0 ? 3 : owned;

  // One domain lacks space. No endpoint may be touched before agreement.
  destination.layout.accessible_bytes = 0;
  try {
    session.evaluate(call);
    throw std::runtime_error("Accepted a short force buffer");
  } catch (const deepmd::Error& error) {
    if (error.status != DP_INSUFFICIENT_CAPACITY || domain.reads ||
        domain.returns || force[0] != 17) {
      throw;
    }
  }
  // Only the C interface can omit the destination for a result handle.
  // The failing rank owns an endpoint, and all peers have valid requests.
  destination.layout.accessible_bytes = sizeof force;
  DP_Program* program = nullptr;
  DP_Session* raw = nullptr;
  DP_Result* result = nullptr;
  if (dp_open(DP_ABI_VERSION, path, &program, nullptr) != DP_OK ||
      dp_create_session(program, entry, cpu, &raw, nullptr) != DP_OK ||
      dp_close(program, nullptr) != DP_OK) {
    throw std::runtime_error("Cannot open C domain session");
  }
  if (dp_submit(raw, &call, rank == 1 ? nullptr : &result, nullptr) !=
          DP_INVALID_ARGUMENT ||
      result || force[0] != 17 || domain.reads || domain.returns) {
    throw std::runtime_error("Missing result handle was not rejected jointly");
  }
  if (dp_submit(raw, &call, &result, nullptr) != DP_OK ||
      dp_wait(result, nullptr, nullptr) != DP_OK ||
      (rank == 0 && force[0] != 2) ||
      dp_release(result, nullptr, nullptr) != DP_OK ||
      dp_destroy_session(raw, nullptr) != DP_OK) {
    throw std::runtime_error("Cannot retry the rejected partition");
  }
  // Retry with the same geometry, then swap owners without changing storage.
  const int completed = domain.sums;
  for (int step = 0; step < 2; ++step) {
    partition.generation = step;
    if (step && domain.copies) {
      x[0] = 2.0 - x[0];
      if (owned) {
        x[3] = 2.0 - x[3];
      }
    }
    auto result = session.evaluate(call);
    if (domain.sums != completed + step + 1) {
      throw std::runtime_error("Missing layer, endpoint or frame exchange");
    }
    if (owned) {
      const auto energy = result.get_output("energy");
      if (energy.distribution != DP_FRAME_SHARE ||
          *static_cast<const double*>(energy.values.data) != 1) {
        throw std::runtime_error("Incorrect energy share");
      }
    }
    if (rank == 0) {
      const auto value = result.get_output("force");
      const auto virial = result.get_output("virial");
      if (value.distribution != DP_OWNED_ROWS || value.values.data != force ||
          !value.valid || value.valid->layout.rank != 2 ||
          value.valid->layout.shape[1] != owned ||
          !*static_cast<const uint8_t*>(value.valid->data) ||
          force[0] != x[3] - x[0] || force[1] || force[2] ||
          virial.distribution != DP_WHOLE_FRAME ||
          *static_cast<const double*>(virial.values.data) != -4) {
        throw std::runtime_error("Incorrect endpoint force or global virial");
      }
    }
  }
}

// Three endpoints at x = 0, 1, 3 form a complete directed graph. Each
// rank changes both copy order and routing without reallocating its inputs.
void reorder_copies(deepmd::Session& session, Domain& domain) {
  domain.endpoints = 3;
  const int rank = domain.rank;
  const int64_t owned = rank < 3;
  domain.copies = owned ? 2 : 0;
  const DP_Device cpu{DP_CPU, 0};
  DP_Partition partition{
      rank,           4,         owned, 2, &domain, exchange<false>,
      exchange<true>, frame_sum, agree};
  const double positions[] = {0, 1, 3};
  const double forces[] = {4, 1, -5};
  // The local directed energies are 10/4, 5/4 and 13/4 eV. Each
  // center keeps half and distributes one quarter to each neighbor.
  const double shares[] = {2.375, 2.0625, 2.5625};
  double x[9]{};
  double force[3]{};
  const int64_t types[3]{};
  const double box[9]{20, 0, 0, 0, 20, 0, 0, 0, 20};
  const uint8_t pbc[3]{1, 1, 1};
  const int64_t offsets[]{0, 2}, sources[]{1, 2}, shifts[6]{};
  const int64_t shape[]{3 * owned, 3}, box_shape[]{3, 3};
  const int64_t bounds[]{owned + 1}, edges[]{2 * owned, 3}, rows[]{1, owned, 3};
  DP_View xyz{x, {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof x}};
  DP_View cell{box, {cpu, DP_FLOAT64, 2, box_shape, nullptr, sizeof box}};
  DP_Neighbors neighbors{
      {offsets, {cpu, DP_INT64, 1, bounds, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, edges, nullptr, sizeof sources}},
      {shifts, {cpu, DP_INT64, 2, edges, nullptr, sizeof shifts}},
      nullptr};
  DP_Buffer destination{force,
                        {cpu, DP_FLOAT64, 3, rows, nullptr, sizeof force}};
  DP_OutputRequest outputs[]{{"energy", nullptr, nullptr},
                             {"force", &destination, nullptr},
                             {"virial", nullptr, nullptr}};
  DP_Call call{};
  call.frames.positions = &xyz;
  call.frames.atom_types = {types,
                            {cpu, DP_INT64, 1, shape, nullptr, sizeof types}};
  call.frames.pbc = {pbc, {cpu, DP_BOOL, 1, box_shape, nullptr, sizeof pbc}};
  call.frames.cell = &cell;
  call.neighbors = &neighbors;
  call.partition = &partition;
  call.outputs = outputs;
  call.output_count = 3;
  for (int step = 0; step < 2; ++step) {
    partition.generation = 2 + step;
    if (owned) {
      x[0] = positions[rank];
      for (int i = 0; i < 2; ++i) {
        domain.owners[i] = (rank + 1 + (i ^ step)) % 3;
        x[3 * (i + 1)] = positions[domain.owners[i]];
      }
    }
    const int sums = domain.sums;
    auto result = session.evaluate(call);
    auto energy = result.get_output("energy");
    auto virial = result.get_output("virial");
    if (domain.sums != sums + 1 ||
        *static_cast<const double*>(energy.values.data) !=
            (owned ? shares[rank] : 0) ||
        (owned && (force[0] != forces[rank] || force[1] || force[2]))) {
      throw std::runtime_error("Stale copy routing after permutation");
    }
    const auto* tensor = static_cast<const double*>(virial.values.data);
    for (int i = 0; i < 9; ++i) {
      if (tensor[i] != (i ? 0 : -14)) {
        throw std::runtime_error("Incorrect three-endpoint virial");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    if (argc != 2 || size != 4) {
      throw std::runtime_error("Expected four ranks and a domain program");
    }
    Domain domain{};
    MPI_Comm_split(MPI_COMM_WORLD, 0, -rank, &domain.group);
    MPI_Comm_rank(domain.group, &domain.rank);
    deepmd::Program source(argv[1]);
    auto program = std::move(source);
    try {
      source.describe();
      throw std::runtime_error("A moved program retained a borrowed view");
    } catch (const deepmd::Error& error) {
      if (error.status != DP_INVALID_ARGUMENT) {
        throw;
      }
    }
    deepmd::Session session(program, program.describe().entries[0].entry_id,
                            {DP_CPU, 0});
    evaluate(session, domain, argv[1], program.describe().entries[0].entry_id);
    reorder_copies(session, domain);
    session.close();
    MPI_Comm_free(&domain.group);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
