// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Prepared NCCL transports exchange fixed row ranges on the current CUDA
// stream. The MPI fallback waits for the stream before reading the data.
// CUDA-aware MPI gathers rows by point-to-point device transfers. Other
// MPI libraries use a collective through pinned host buffers and enqueue
// the copy back to the device without another host wait.

#include "domain_exchange.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <limits>
#include <numeric>
#include <vector>

#include "comm/border_exchange.h"
#include "comm/communicator.h"

namespace deepmd {
namespace long_range {

constexpr const char* kOperator = "long-range domain exchange";

#ifdef USE_MPI
/// Tag of the rows of a gather. Messages between two ranks are received in
/// the order they are sent, so one tag serves every gather.
constexpr int kGatherTag = 0x4c52;
#endif

namespace {

// A plan carries exactly the original MPI handle as tensor data. Its storage
// also owns the rank offsets and the transport through the last graph replay.
struct Domain {
  int64_t address;
  torch::Tensor swaps;
  int rank;
  std::vector<int64_t> offsets;
};

void delete_domain(void* p) { delete static_cast<Domain*>(p); }

const Domain* prepared(const torch::Tensor& communicator) {
  return communicator.storage().data_ptr().cast_context<Domain>(delete_domain);
}

#ifdef USE_MPI
void gather_offsets(MPI_Comm comm,
                    int64_t local,
                    std::vector<int64_t>& offsets) {
  MPI_Allgather(&local, 1, MPI_INT64_T, offsets.data() + 1, 1, MPI_INT64_T,
                comm);
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
}
#endif

torch::Tensor prepare(const torch::Tensor& communicator,
                      const torch::Tensor& swaps,
                      int64_t local) {
  if (!border_fixed_domain(swaps)) {
    return communicator;
  }
#ifdef USE_MPI
  const auto address = communicator_address(communicator, kOperator);
  const border::Partition part(communicator_from_address(address, kOperator));
  torch::Tensor result;
  Domain* stored = nullptr;
  border::prepare_collectively(
      part,
      [&] {
        auto domain = std::make_unique<Domain>();
        domain->address = address;
        domain->swaps = swaps;
        domain->rank = part.rank;
        domain->offsets.resize(part.size + 1);
        stored = domain.get();
        result = at::for_blob(&stored->address, {1})
                     .context(domain.release(), delete_domain)
                     .options(communicator.options())
                     .make_tensor();
      },
      kOperator);
  gather_offsets(part.comm, local, stored->offsets);
  return result;
#else
  TORCH_CHECK(false, "A domain plan requires an MPI-enabled build.");
#endif
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, m) {
  m.def(
      "prepare_domain_exchange(Tensor communicator, Tensor swaps, int local) "
      "-> Tensor",
      &prepare);
}

const torch::Tensor* domain_plan(const torch::Tensor& communicator) {
  const auto* domain = prepared(communicator);
  return domain ? &domain->swaps : nullptr;
}

int64_t domain_rows(const torch::Tensor& communicator) {
  const auto* plan = prepared(communicator);
  return plan ? plan->offsets[plan->rank + 1] - plan->offsets[plan->rank] : -1;
}

int64_t domain_extent(const torch::Tensor& communicator) {
  const auto* plan = prepared(communicator);
  return plan ? plan->offsets.back() : -1;
}

int domain_rank(const torch::Tensor& communicator) {
  if (const auto* plan = prepared(communicator)) {
    return plan->rank;
  }
  const auto address = communicator_address(communicator, kOperator);
  if (address == 0) {
    return 0;
  }
#ifdef USE_MPI
  int rank;
  MPI_Comm_rank(communicator_from_address(address, kOperator), &rank);
  return rank;
#else
  TORCH_CHECK(false, "Distributed fields require an MPI-enabled build.");
#endif
}

int domain_count(const torch::Tensor& communicator) {
  if (const auto* plan = prepared(communicator)) {
    return static_cast<int>(plan->offsets.size() - 1);
  }
  const auto address = communicator_address(communicator, kOperator);
  if (address == 0) {
    return 1;
  }
#ifdef USE_MPI
  int size = 1;
  MPI_Comm_size(communicator_from_address(address, kOperator), &size);
  return size;
#else
  TORCH_CHECK(false, "Distributed fields require an MPI-enabled build.");
#endif
}

std::pair<torch::Tensor, std::int64_t> gather_domain_rows(
    const torch::Tensor& communicator,
    const torch::Tensor& rows,
    torch::Tensor gathered) {
#ifdef USE_MPI
  TORCH_CHECK(rows.is_cuda() && rows.dim() == 2 &&
                  rows.scalar_type() == torch::kFloat64 && rows.is_contiguous(),
              "gather_domain_rows: rows must be a contiguous float64 CUDA "
              "matrix");
  const auto* plan = prepared(communicator);
  const auto address = communicator_address(communicator, kOperator);
  const auto comm = communicator_from_address(address, kOperator);
  int rank;
  const int64_t local = rows.size(0), width = rows.size(1);
  std::vector<int64_t> dynamic;
  if (plan) {
    rank = plan->rank;
    TORCH_CHECK(local == plan->offsets[rank + 1] - plan->offsets[rank],
                "The owner extent differs from the prepared partition.");
  } else {
    int size;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    dynamic.resize(size + 1);
    gather_offsets(comm, local, dynamic);
  }
  const auto& offsets = plan ? plan->offsets : dynamic;
  const int size = static_cast<int>(offsets.size() - 1);
  const auto total = offsets.back();
  const auto offset = offsets[rank];
  TORCH_CHECK(width > 0 && total <= std::numeric_limits<int>::max() / width,
              "gather_domain_rows: the rows exceed the MPI count range");
  if (!gathered.defined()) {
    gathered = torch::empty({total, width}, rows.options());
  }
  TORCH_CHECK(gathered.sizes() == at::IntArrayRef({total, width}) &&
                  gathered.scalar_type() == torch::kFloat64 &&
                  gathered.device() == rows.device() &&
                  gathered.is_contiguous(),
              "Invalid destination for gathered domain rows");
  if (plan && border_exchange_rows(plan->swaps, rows.data_ptr<double>(),
                                   gathered.data_ptr<double>(), offsets.data(),
                                   width, RowExchange::Gather)) {
    return {gathered, offset};
  }
  std::vector<int> receive_counts(size);
  std::vector<int> displacements(size);
  for (int r = 0; r < size; ++r) {
    displacements[r] = static_cast<int>(offsets[r] * width);
    receive_counts[r] = static_cast<int>((offsets[r + 1] - offsets[r]) * width);
  }
  const int send_count = receive_counts[rank];
  if (plan && border_device_mpi(plan->swaps)) {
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

bool has_domain_transpose(const torch::Tensor& communicator) {
  const auto* plan = prepared(communicator);
  return plan && border_uses_nccl(plan->swaps);
}

bool return_domain_rows(const torch::Tensor& communicator,
                        const double* values,
                        double* received,
                        int64_t width) {
  const auto* plan = prepared(communicator);
  return plan && border_exchange_rows(plan->swaps, values, received,
                                      plan->offsets.data(), width,
                                      RowExchange::Transpose);
}

torch::Tensor sum_over_domains(const torch::Tensor& communicator,
                               const torch::Tensor& values,
                               torch::Tensor result) {
#ifdef USE_MPI
  TORCH_CHECK(values.dim() == 1 && values.scalar_type() == torch::kFloat64,
              "sum_over_domains: values must be a float64 vector");
  if (!result.defined()) {
    result = at::empty_like(values);
  }
  TORCH_CHECK(result.sizes() == values.sizes() &&
                  result.scalar_type() == torch::kFloat64 &&
                  result.device() == values.device() &&
                  result.is_contiguous() && values.is_contiguous(),
              "Invalid domain sum buffers");
  if (const auto* plan = prepared(communicator)) {
    if (border_sum(plan->swaps, values.data_ptr<double>(),
                   result.data_ptr<double>(), values.numel())) {
      return result;
    }
  }
  const auto address = communicator_address(communicator, kOperator);
  const auto comm = communicator_from_address(address, kOperator);
  TORCH_CHECK(values.numel() <= std::numeric_limits<int>::max(),
              "The domain reduction exceeds the MPI count range");
  const int count = static_cast<int>(values.numel());
  // MPI sums short vectors in rank order. Allreduce bounds host storage
  // for larger vectors independently of the number of ranks.
  constexpr int kRankOrderLimit = 32;
  auto total = torch::empty(
      {count}, values.options().device(torch::kCPU).pinned_memory(true));
  total.copy_(values);
  auto* data = total.data_ptr<double>();
  if (count > kRankOrderLimit) {
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, comm);
  } else {
    int size;
    MPI_Comm_size(comm, &size);
    std::vector<double> every(static_cast<std::size_t>(size) * count);
    MPI_Allgather(data, count, MPI_DOUBLE, every.data(), count, MPI_DOUBLE,
                  comm);
    std::fill_n(data, count, 0.);
    for (int r = 0; r < size; ++r) {
      for (int k = 0; k < count; ++k) {
        data[k] += every[static_cast<std::size_t>(r) * count + k];
      }
    }
  }
  return result.copy_(total, /*non_blocking=*/true);
#else
  TORCH_CHECK(false,
              "sum_over_domains: an evaluation across MPI ranks requires "
              "DeePMD-kit built with MPI");
#endif
}

}  // namespace long_range
}  // namespace deepmd
