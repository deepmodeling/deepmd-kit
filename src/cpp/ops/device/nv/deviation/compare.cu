// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>

#include "ops/deviation/moments.h"

namespace deepmd::deviation {
namespace {

// Pass each group of member descriptors by value. Small ensembles need
// neither a host-to-device pointer table nor a device workspace.
constexpr uint64_t group_size = 32;
struct Group {
  Member members[group_size];
  uint64_t begin;
  uint64_t size;
};
static_assert(sizeof(Group) + sizeof(Comparison) + 64 <= 4096);

template <int Width>
__global__ void reduce_members(Comparison input,
                               Group group,
                               Moments<Width>* partial,
                               int32_t* error_flag) {
  for (uint64_t row = blockIdx.x * blockDim.x + threadIdx.x; row < input.rows;
       row += blockDim.x * gridDim.x) {
    const uint64_t f = row / input.sites;
    const uint64_t i = row % input.sites;
    const int64_t atoms =
        input.atom_counts.data ? input.atom_counts.at(f, i) : 1;
    if (atoms < 0) {
      atomicExch(error_flag, 1);
      continue;
    }
    if (!atoms || (input.selection.data && !input.selection.at(f, i))) {
      input.valid.at(f, i) = 0;
      input.values.at(f, i) = 0.;
      continue;
    }
    auto state = group.begin ? partial[row] : Moments<Width>{};
    for (uint64_t m = 0; m < group.size; ++m) {
      if (!state.add(group.members[m], group.begin + m, f, i, atoms)) {
        atomicExch(error_flag, 1);
      }
    }
    if (group.begin + group.size < input.member_count) {
      partial[row] = state;
      continue;
    }
    const double value = state.result(input.member_count, input.level);
    if (!isfinite(value)) {
      atomicExch(error_flag, 1);
    }
    input.valid.at(f, i) = 1;
    input.values.at(f, i) = value;
  }
}

template <int Width>
void launch(const Comparison& input,
            const Member* members,
            int32_t* error_flag,
            cudaStream_t stream) {
  if (!input.rows) {
    return;
  }
  // The caller guards this stream, so a temporary allocation cannot be
  // recycled by another stream before the last group finishes reading it.
  at::Tensor workspace;
  Moments<Width>* partial = nullptr;
  if (input.member_count > group_size) {
    static_assert(sizeof(Moments<Width>) == (Width + 1) * sizeof(double));
    workspace =
        at::empty({static_cast<int64_t>(input.rows), Width + 1},
                  at::TensorOptions().dtype(at::kDouble).device(at::kCUDA));
    partial = reinterpret_cast<Moments<Width>*>(workspace.data_ptr<double>());
  }
  constexpr int threads = 128;
  const auto blocks =
      std::min<uint64_t>((input.rows + threads - 1) / threads, 65535);
  Group group{};
  for (group.begin = 0; group.begin < input.member_count;
       group.begin += group_size) {
    group.size = std::min(group_size, input.member_count - group.begin);
    std::copy_n(members + group.begin, group.size, group.members);
    reduce_members<Width>
        <<<blocks, threads, 0, stream>>>(input, group, partial, error_flag);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
}  // namespace

void compare_cuda(const Comparison& input,
                  const Member* members,
                  int width,
                  int32_t* error_flag,
                  void* stream) {
  const auto device_stream = static_cast<cudaStream_t>(stream);
  if (width == 9) {
    launch<9>(input, members, error_flag, device_stream);
  } else if (width == 3) {
    launch<3>(input, members, error_flag, device_stream);
  } else {
    launch<1>(input, members, error_flag, device_stream);
  }
}

}  // namespace deepmd::deviation
