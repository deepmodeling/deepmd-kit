// SPDX-License-Identifier: LGPL-3.0-or-later
//
// MPI exchanges of the latent-charge long range (contract in
// domain_exchange.h).
//
// With an MPI library that reads device memory (MPIX_Query_cuda_support), the
// rows travel between device buffers once the current stream has finished
// writing them, those of a gather as one point-to-point message between every
// pair of ranks, which the library transfers between the device buffers of
// the two ranks; otherwise they are staged through pinned host buffers, which
// a collective gathers. Either way the host waits for the device once per
// exchange, before MPI reads the data; the results return to the device
// without a further wait.

#include "domain_exchange.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>

#include <limits>
#include <vector>

#include "../communicator.h"

namespace deepmd {
namespace long_range {

/// The operator that names an exchange in its diagnostics.
constexpr const char* kOperator = "latent_charge_sum";

#ifdef USE_MPI
/// Tag of the rows of a gather. Messages between two ranks are received in
/// the order they are sent, so one tag serves every gather.
constexpr int kGatherTag = 0x4c52;
#endif

int domain_count(const torch::Tensor& communicator) {
  if (communicator_address(communicator, kOperator) == 0) {
    return 1;
  }
#ifdef USE_MPI
  int size = 1;
  MPI_Comm_size(communicator_handle(communicator, kOperator), &size);
  return size;
#else
  TORCH_CHECK(false,
              "latent_charge_sum: an evaluation across MPI ranks "
              "requires DeePMD-kit built with MPI");
#endif
}

int domain_rank(const torch::Tensor& communicator) {
  if (communicator_address(communicator, kOperator) == 0) {
    return 0;
  }
#ifdef USE_MPI
  int rank = 0;
  MPI_Comm_rank(communicator_handle(communicator, kOperator), &rank);
  return rank;
#else
  TORCH_CHECK(false,
              "domain_rank: an evaluation across MPI ranks requires "
              "DeePMD-kit built with MPI");
#endif
}

void broadcast_bytes(const torch::Tensor& communicator, void* data, int count) {
  if (communicator_address(communicator, kOperator) == 0) {
    return;
  }
#ifdef USE_MPI
  MPI_Bcast(data, count, MPI_BYTE, 0,
            communicator_handle(communicator, kOperator));
#else
  TORCH_CHECK(false,
              "broadcast_bytes: an evaluation across MPI ranks requires "
              "DeePMD-kit built with MPI");
#endif
}

bool domain_allreduce_and(const torch::Tensor& communicator, bool local_value) {
  if (communicator_address(communicator, kOperator) == 0) {
    return local_value;
  }
#ifdef USE_MPI
  int in = local_value ? 1 : 0;
  int out = 0;
  MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_LAND,
                communicator_handle(communicator, kOperator));
  return out != 0;
#else
  TORCH_CHECK(false,
              "domain_allreduce_and: an evaluation across MPI ranks requires "
              "DeePMD-kit built with MPI");
#endif
}

namespace {
#ifdef USE_MPI
MPI_Comm& cached_nccl_mpi_comm() {
  static MPI_Comm comm = MPI_COMM_NULL;
  return comm;
}
#endif
}  // namespace

bool domain_comm_matches_cached(const torch::Tensor& communicator) {
#ifdef USE_MPI
  if (communicator_address(communicator, kOperator) == 0) {
    return false;
  }
  MPI_Comm& saved = cached_nccl_mpi_comm();
  if (saved == MPI_COMM_NULL) {
    return false;
  }
  int cmp = MPI_UNEQUAL;
  MPI_Comm_compare(saved, communicator_handle(communicator, kOperator), &cmp);
  return cmp == MPI_IDENT || cmp == MPI_CONGRUENT;
#else
  (void)communicator;
  return false;
#endif
}

void domain_comm_record_cached(const torch::Tensor& communicator) {
#ifdef USE_MPI
  if (communicator_address(communicator, kOperator) == 0) {
    return;
  }
  MPI_Comm& saved = cached_nccl_mpi_comm();
  if (saved != MPI_COMM_NULL) {
    MPI_Comm_free(&saved);
    saved = MPI_COMM_NULL;
  }
  MPI_Comm_dup(communicator_handle(communicator, kOperator), &saved);
#else
  (void)communicator;
#endif
}

std::pair<torch::Tensor, std::int64_t> gather_domain_rows(
    const torch::Tensor& communicator, const torch::Tensor& rows) {
#ifdef USE_MPI
  TORCH_CHECK(rows.is_cuda() && rows.dim() == 2 &&
                  rows.scalar_type() == torch::kFloat64 && rows.is_contiguous(),
              "gather_domain_rows: rows must be a contiguous float64 CUDA "
              "matrix");
  const MPI_Comm comm = communicator_handle(communicator, kOperator);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  const std::int64_t width = rows.size(1);
  std::int64_t local = rows.size(0);
  std::vector<std::int64_t> counts(size);
  MPI_Allgather(&local, 1, MPI_INT64_T, counts.data(), 1, MPI_INT64_T, comm);
  std::vector<int> receive_counts(size);
  std::vector<int> displacements(size);
  std::int64_t total = 0;
  std::int64_t offset = 0;
  for (int r = 0; r < size; ++r) {
    if (r == rank) {
      offset = total;
    }
    TORCH_CHECK((total + counts[r]) * width <= std::numeric_limits<int>::max(),
                "gather_domain_rows: the rows of all ranks exceed the int "
                "range of an MPI count");
    receive_counts[r] = static_cast<int>(counts[r] * width);
    displacements[r] = static_cast<int>(total * width);
    total += counts[r];
  }
  const int send_count = static_cast<int>(local * width);
  auto gathered = torch::empty({total, width}, rows.options());
  if (mpi_reads_device_memory()) {
    // Every rank sends its rows to every other rank and receives theirs into
    // their place; a rank of no rows sends nothing, which every rank knows
    // from the counts. MPI reads the rows of the device once the stream has
    // written them.
    gathered.narrow(0, offset, local).copy_(rows);
    at::cuda::getCurrentCUDAStream().synchronize();
    std::vector<MPI_Request> requests;
    requests.reserve(2 * static_cast<std::size_t>(size));
    for (int r = 0; r < size; ++r) {
      if (r != rank && receive_counts[r] > 0) {
        MPI_Irecv(gathered.data_ptr<double>() + displacements[r],
                  receive_counts[r], MPI_DOUBLE, r, kGatherTag, comm,
                  &requests.emplace_back());
      }
    }
    for (int r = 0; r < size && send_count > 0; ++r) {
      if (r != rank) {
        MPI_Isend(rows.data_ptr<double>(), send_count, MPI_DOUBLE, r,
                  kGatherTag, comm, &requests.emplace_back());
      }
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                MPI_STATUSES_IGNORE);
  } else {
    const auto host = rows.options().device(torch::kCPU).pinned_memory(true);
    auto host_rows = torch::empty({local, width}, host);
    host_rows.copy_(rows);
    auto host_gathered = torch::empty({total, width}, host);
    MPI_Allgatherv(host_rows.data_ptr<double>(), send_count, MPI_DOUBLE,
                   host_gathered.data_ptr<double>(), receive_counts.data(),
                   displacements.data(), MPI_DOUBLE, comm);
    gathered.copy_(host_gathered, /*non_blocking=*/true);
  }
  return {gathered, offset};
#else
  TORCH_CHECK(false,
              "gather_domain_rows: an evaluation across MPI ranks requires "
              "DeePMD-kit built with MPI");
#endif
}

torch::Tensor sum_over_domains(const torch::Tensor& communicator,
                               const torch::Tensor& values) {
  // A zero address is the single-domain caller (no MPI communicator): the sum
  // over domains is the local values alone.  Handle this before checking MPI
  // build support so single-rank slab solves work without MPI.
  if (communicator_address(communicator, kOperator) == 0) {
    return values;
  }
#ifdef USE_MPI
  TORCH_CHECK(values.dim() == 1 && values.scalar_type() == torch::kFloat64,
              "sum_over_domains: values must be a float64 vector");
  const MPI_Comm comm = communicator_handle(communicator, kOperator);
  int size = 1;
  MPI_Comm_size(comm, &size);
  const torch::Tensor local = values.to(torch::kCPU).contiguous();
  const int count = static_cast<int>(local.numel());
  std::vector<double> every(static_cast<std::size_t>(size) * count);
  MPI_Allgather(local.data_ptr<double>(), count, MPI_DOUBLE, every.data(),
                count, MPI_DOUBLE, comm);
  auto total = torch::zeros({count}, local.options().pinned_memory(true));
  double* sum = total.data_ptr<double>();
  for (int r = 0; r < size; ++r) {
    for (int k = 0; k < count; ++k) {
      sum[k] += every[static_cast<std::size_t>(r) * count + k];
    }
  }
  return total.to(values.device(), /*non_blocking=*/true);
#else
  TORCH_CHECK(false,
              "sum_over_domains: an evaluation across MPI ranks requires "
              "DeePMD-kit built with MPI");
#endif
}

torch::Tensor sum_over_domains_f32(const torch::Tensor& communicator,
                                   const torch::Tensor& values) {
  // Single-domain caller: the sum over domains is the local values (see
  // sum_over_domains).  A null handle must not be dereferenced and must work
  // even when built without MPI.
  if (communicator_address(communicator, kOperator) == 0) {
    return values;
  }
#ifdef USE_MPI
  TORCH_CHECK(values.dim() == 1 && values.scalar_type() == torch::kFloat32,
              "sum_over_domains_f32: values must be a float32 vector");
  const MPI_Comm comm = communicator_handle(communicator, kOperator);
  const int count = static_cast<int>(values.numel());
  if (values.is_cuda() && mpi_reads_device_memory()) {
    auto total = torch::empty_like(values.contiguous());
    at::cuda::getCurrentCUDAStream().synchronize();
    MPI_Allreduce(values.contiguous().data_ptr<float>(),
                  total.data_ptr<float>(), count, MPI_FLOAT, MPI_SUM, comm);
    return total;
  }
  const auto host_options =
      torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true);
  const auto local = values.to(torch::kCPU).contiguous();
  auto total = torch::empty({values.numel()}, host_options);
  MPI_Allreduce(local.data_ptr<float>(), total.data_ptr<float>(), count,
                MPI_FLOAT, MPI_SUM, comm);
  return total.to(values.device(), /*non_blocking=*/true);
#else
  TORCH_CHECK(false,
              "sum_over_domains_f32: an evaluation across MPI ranks "
              "requires DeePMD-kit built with MPI");
#endif
}

}  // namespace long_range
}  // namespace deepmd
