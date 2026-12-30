// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>

#include "math/gpu/nv/channels.cuh"
#include "train/gpu/nv/program.cuh"

namespace deepmd::training {

// The ordinary sweep contributes the value adjoint of a parameter. The
// mixed sweep contributes only its tangent adjoint. Both are FP32 inputs to
// a shared FP64 sum with a single conversion back to the parameter dtype.
struct ParameterSum {
  double* data{};

  template <class S>
  __device__ void add(Index i, S contribution) const {
    if (data) {
      atomicAdd(data + i, static_cast<double>(store_component(contribution)));
    }
  }
};

template <size_t N>
struct ParameterSums {
  ParameterSum sums[N]{};
  float* targets[N]{};
  Index ends[N]{};

  void finish(Run run) const;
};

template <size_t N>
__global__ void publish_gradients(ParameterSums<N> batch) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < batch.ends[N - 1]; i += Index(blockDim.x) * gridDim.x) {
    Index start = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
      if (i < batch.ends[j]) {
        const Index k = i - start;
        float& target = batch.targets[j][k];
        target = static_cast<float>(target + batch.sums[j].data[k]);
        break;
      }
      start = batch.ends[j];
    }
  }
}

template <size_t N>
void ParameterSums<N>::finish(Run run) const {
  if (ends[N - 1]) {
    constexpr int threads = 256;
    const Index blocks =
        std::min<Index>((ends[N - 1] + threads - 1) / threads, 65535);
    publish_gradients<<<blocks, threads, 0, run.stream>>>(*this);
  }
}

// The planner counts FP32 words. A live prefix can hold other inputs of
// the same operation, such as the packed scalar pairs of a radial network.
template <size_t N>
class ParameterReduction {
 public:
  ParameterReduction(Program& p, std::array<Var, N> fields, Index prefix = 0)
      : fields_(fields), offset_((prefix + 1) / 2) {
    if (p.pass == Pass::Forward) {
      fields_.fill(nullptr);
      return;
    }
    Index count = offset_;
    for (Var field : fields_) {
      if (field) {
        count += field->size();
      }
    }
    p.scratch(2 * count);
  }

  ParameterSums<N> begin(Run run) const {
    ParameterSums<N> result;
    if (!run.reverse()) {
      return result;
    }
    auto* buffer = reinterpret_cast<double*>(run.scratch) + offset_;
    Index count = 0;
    for (int i = 0; i < N; ++i) {
      Var field = fields_[i];
      if (field) {
        result.targets[i] = run.dual() ? field->h : field->g;
        if (result.targets[i]) {
          result.sums[i].data = buffer + count;
          count += field->size();
        }
      }
      result.ends[i] = count;
    }
    if (count) {
      check_cuda(
          cudaMemsetAsync(buffer, 0, count * sizeof(double), run.stream));
    }
    return result;
  }

 private:
  std::array<Var, N> fields_;
  Index offset_;
};

}  // namespace deepmd::training
