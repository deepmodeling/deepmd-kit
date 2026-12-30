// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_IMAGE_VIRIAL_H
#define DP_LMP_IMAGE_VIRIAL_H

namespace LAMMPS_NS::deepmd_resident::ResidentImpl {

template <int N>
__device__ inline void warp_sum(double (&value)[N]) {
  for (int j = 16; j; j /= 2) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      value[k] += __shfl_down_sync(0xffffffff, value[k], j);
    }
  }
}

// The normal force moment is too late after the reverse exchange. The
// packed writer has all periodic images here and no separate box term.
constexpr int image_blocks = 64;
template <bool partial>
__device__ inline void image_moment(const double* x,
                                    const double* f,
                                    int n,
                                    double* tensor,
                                    double scale,
                                    int block) {
  constexpr int count = partial ? 6 : 9;
  const int lane = threadIdx.x & 31, row = threadIdx.x >> 5;
  __shared__ double warp[8][count];
  double sum[count]{};
  for (int i = block * blockDim.x + threadIdx.x; i < n;
       i += (partial ? image_blocks : 1) * blockDim.x) {
    const auto* r = x + 3 * i;
    const auto* a = f + 3 * i;
    sum[0] += r[0] * a[0];
    sum[1] += r[1] * a[1];
    sum[2] += r[2] * a[2];
    sum[3] += r[0] * a[1];
    sum[4] += r[0] * a[2];
    sum[5] += r[1] * a[2];
    if constexpr (!partial) {
      sum[6] += r[1] * a[0];
      sum[7] += r[2] * a[0];
      sum[8] += r[2] * a[1];
    }
  }
  warp_sum(sum);
  if (!lane) {
#pragma unroll
    for (int k = 0; k < count; ++k) {
      warp[row][k] = sum[k];
    }
  }
  __syncthreads();
  if (!row) {
#pragma unroll
    for (int k = 0; k < count; ++k) {
      sum[k] = lane < blockDim.x / 32 ? warp[lane][k] : 0.0;
    }
    warp_sum(sum);
    if (!lane) {
      constexpr int model[] = {0, 4, 8, 3, 6, 7, 1, 2, 5};
#pragma unroll
      for (int k = 0; k < count; ++k) {
        if constexpr (partial) {
          tensor[k * image_blocks + block] = sum[k];
        } else {
          tensor[model[k]] = sum[k] / scale;
        }
      }
    }
  }
}

struct ImageVirial {
  const double* x{};
  int atoms{};
  double* partial{};

  __device__ void sample(const double* force) const {
    for (int b = blockIdx.x; b < image_blocks; b += gridDim.x) {
      image_moment<true>(x, force, atoms, partial, 1., b);
      __syncthreads();
    }
  }
};
}  // namespace LAMMPS_NS::deepmd_resident::ResidentImpl
#endif
