// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Long-range fields use the address convention in comm/communicator.h.
// Each domain is one MPI rank. A zero address denotes a single domain.
// Prepared partitions reuse rank offsets and use NCCL when the border
// transport is active. Raw MPI communicators exchange counts on each gather.

#pragma once

#include <torch/types.h>

#include <cstdint>
#include <utility>

namespace deepmd {
namespace long_range {

// Borrow the prepared border plan that owns the communication stream.
// A raw communicator has no persistent packet storage.
const torch::Tensor* domain_plan(const torch::Tensor& communicator);

// The number of ranks of ``communicator``; one for a zero address.
int domain_count(const torch::Tensor& communicator);
int domain_rank(const torch::Tensor& communicator);

// Concatenates, in rank order, the rows of every rank. ``rows`` is a
// contiguous float64 matrix of shape (M_r, W) on the CUDA device, with the
// same W on every rank. Returns the rows of all ranks, of shape (sum_r M_r,
// W) on the device of ``rows``, and the index of the first row of this rank.
// Omit gathered to allocate the result. To reuse storage, pass a contiguous
// float64 matrix of shape (sum_r M_r, W) on the same device as rows.
std::pair<torch::Tensor, std::int64_t> gather_domain_rows(
    const torch::Tensor& communicator,
    const torch::Tensor& rows,
    torch::Tensor gathered = {});

// A prepared partition owns a fixed prefix of node slots. A negative
// extent denotes a caller that supplies only a device ownership mask.
std::int64_t domain_rows(const torch::Tensor& communicator);

// The sum of owner extents, or -1 before a partition has been prepared.
std::int64_t domain_extent(const torch::Tensor& communicator);

// A device transpose is available on every rank of an active transport,
// including ranks with empty halo buffers.
bool has_domain_transpose(const torch::Tensor& communicator);

// A prepared device exchange writes (domains, local, width) partials
// for the calling rank. The sender supplies (total, width) in rank order.
bool return_domain_rows(const torch::Tensor& communicator,
                        const double* values,
                        double* received,
                        std::int64_t width);

// Sum a float64 vector on all domains. The destination may alias the input.
torch::Tensor sum_over_domains(const torch::Tensor& communicator,
                               const torch::Tensor& values,
                               torch::Tensor result = {});

}  // namespace long_range
}  // namespace deepmd
