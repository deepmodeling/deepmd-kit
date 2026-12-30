// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Particle-mesh projection in the reciprocal basis.
// With D = (2 pi B^-1)^T P the density is Q - i m.D. Projecting each
// dipole component as soon as its axis is transformed leaves three fields
// after z and two after y. The x transform, influence and adjoint share
// one tile. The adjoint restores all four real fields in reverse order.

#pragma once

#include "long_range/gpu/nv/frame_sums.cuh"
#include "mesh_fft.cuh"
#include "multipole_mesh.cuh"

namespace deepmd::long_range::pme::spectral {

using namespace fft;

// The mode sum counts only representatives, including on the zero plane.
// The factor of two from the conjugate partner cancels the factor of one
// half for a quadratic energy.
__device__ inline void add_stress(const Mode& mode,
                                  Complex rho,
                                  const Complex* left,
                                  int64_t i,
                                  double* virial) {
  const auto other = left ? left[i] : rho;
  const double product = rho.x * other.x + rho.y * other.y;
  const double power = left ? 2.0 * product : product;
  const double slope = 2.0 * power * mode.slope;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    virial[4 * a] += power * mode.influence;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      virial[3 * a + b] += slope * mode.k[a] * mode.k[b];
    }
  }
}

struct Grid {
  FrequencyPartition partition;
  int frames;
  int planes;
  int modes;

  // The retained lines satisfy 2 k + b < n on a split axis. The
  // unsplit length is even and its Nyquist plane also has zero weight.
  Grid(FrequencyPartition layout, int count, int mode_count)
      : partition(layout),
        frames(count),
        planes((layout.grid.n[2] + 1 - ((layout.parity >> 2) & 1)) / 2),
        modes(mode_count) {}

  __device__ int frequency(int d, int j) const {
    const int m = partition.frequency(d, j);
    const int n = partition.grid.n[d] << ((partition.axes >> d) & 1);
    return 2 * m > n ? m - n : m;
  }

  // Each frame owns two neighboring complex entries per real-space point.
  // The three reduced spectra occupy the same entries even for batched
  // frames, so independent blocks never overwrite each other's inputs.
  __device__ int offset(int line, int i) const {
    return 2 * (line * partition.grid.n[2] + i / 2) * frames + 2 * blockIdx.x +
           i % 2;
  }
};

// At fixed x,y the z transform of q + i D_z and D_x + i D_y recovers
// three fields at nonnegative m_z. The z phase acts before unpacking,
// the x,y phase after it. A conjugate pair stays in one residue class.
template <bool Inverse, int A, int B, int C>
__global__ void pack_axis(Grid mesh,
                          Complex* grid,
                          const Complex* phase,
                          Tile<A, B, C>) {
  using T = Tile<A, B, C>;
  constexpr int rows = T::rows;
  constexpr int n = T::size;
  constexpr int pairs = rows / 2;
  static_assert(rows % 2 == 0);
  __shared__ Complex tile[rows * n];
  const int col = threadIdx.x / rows, row = threadIdx.x % rows;
  const int begin = blockIdx.y * pairs;
  const int line = begin + row / 2;
  const auto* dims = mesh.partition.grid.n;
  const int count = dims[0] * dims[1];
  const int base = line < count ? mesh.offset(line, row % 2) : 0;
  const int h = mesh.planes;
  const typename T::template Pass<> pass{tile, col, row};
  Complex v[C];
  if constexpr (!Inverse) {
    pass.begin(line < count, [&](int j) {
      const auto x = grid[base + 2 * mesh.frames * j];
      return phase ? x * conjugate(phase[j]) : x;
    });
    if (col < A * B && line < count) {
      pass.finish(v);
    }
    __syncthreads();
    if (col < A * B && line < count) {
#pragma unroll
      for (int j = 0; j < C; ++j) {
        tile[T::output(col, j) * rows + row] = v[j];
      }
    }
    __syncthreads();
  }

  for (int i = threadIdx.x; i < pairs * h; i += blockDim.x) {
    const int local = i / h, k = i % h;
    const int xy = begin + local;
    if (xy >= count) {
      continue;
    }
    const int pos = k * rows + 2 * local;
    const int neg = mesh.partition.mirror(2, k) * rows + 2 * local;
    const double m = mesh.partition.frequency(2, k);
    const int q = mesh.offset(xy, k);
    const int x = mesh.offset(xy, k + h);
    const int y = mesh.offset(xy, k + 2 * h);
    if constexpr (!Inverse) {
      const auto a = tile[pos], ar = conjugate(tile[neg]);
      const auto b = tile[pos + 1], br = conjugate(tile[neg + 1]);
      auto charge = ((a + ar) + (ar - a) * m) * 0.5;
      auto dx = (b + br) * 0.5;
      auto dy = multiply_i(br - b) * 0.5;
      if (phase) {
        const auto p = conjugate(phase[xy * n]);
        charge = charge * p;
        dx = dx * p;
        dy = dy * p;
      }
      grid[q] = charge;
      grid[x] = dx;
      grid[y] = dy;
    } else {
      auto charge = grid[q], dx = grid[x], dy = grid[y];
      if (phase) {
        const auto p = phase[xy * n];
        charge = charge * p;
        dx = dx * p;
        dy = dy * p;
      }
      tile[pos] = charge * (1.0 - m);
      tile[pos + 1] = dx + multiply_i(dy);
      if (pos != neg) {
        tile[neg] = conjugate(charge) * (1.0 + m);
        tile[neg + 1] = conjugate(dx - multiply_i(dy));
      }
      // The physical Nyquist plane is absent from the reduced spectra.
      if (k == 0 && (n - mesh.partition.bit(2)) % 2 == 0) {
        tile[h * rows + 2 * local] = {};
        tile[h * rows + 2 * local + 1] = {};
      }
    }
  }

  if constexpr (Inverse) {
    __syncthreads();
    if (col < A * B && line < count) {
#pragma unroll
      for (int j = 0; j < C; ++j) {
        v[j] = tile[T::output(col, j) * rows + row];
      }
    }
    __syncthreads();
    if (col < A * B && line < count) {
      pass.begin_adjoint(v);
    }
    pass.finish_adjoint(line < count, [&](int j, Complex x) {
      grid[base + 2 * mesh.frames * j] = phase ? phase[j] * x : x;
    });
  }
}

template <bool Inverse, int A, int B, int C>
__global__ void middle_axis(Grid mesh, Complex* grid, Tile<A, B, C>) {
  using T = Tile<A, B, C>;
  __shared__ Complex tile[T::rows * T::size];
  const int col = threadIdx.x / T::rows, row = threadIdx.x % T::rows;
  const int line = blockIdx.y * T::rows + row;
  const int width = mesh.planes * 3;
  const int x = line / width;
  const auto* dims = mesh.partition.grid.n;
  const int base = x < dims[0] ? mesh.offset(x * T::size, line % width) : 0;
  const int stride = 2 * dims[2] * mesh.frames;
  const typename T::template Pass<> pass{tile, col, row};
  pass.transform(
      x < dims[0],
      [&](int j) {
        const auto v = grid[base + stride * j];
        return Inverse ? conjugate(v) : v;
      },
      [&](int j, Complex v) {
        grid[base + stride * j] = Inverse ? conjugate(v) : v;
      });
}

// One pair of lines carries Q - i (m_y D_y + m_z D_z) and D_x. The
// thread handling a final butterfly holds both spectra at identical
// frequencies, including through the multiplication by the influence.
template <int A, int B, int C>
constexpr int projection_rows() {
  constexpr int width = std::max({2 * A * C * (B != 1), 2 * B * C, A * B});
  return std::min(Tile<A, B, C>::rows / 2, kFrameThreads / width);
}

template <bool Stress, int A, int B, int C>
__global__ void project_axis(Grid mesh,
                             Complex* grid,
                             const Mode* geometry,
                             Complex* density,
                             const Complex* left,
                             double* slices,
                             Tile<A, B, C>) {
  using T = Tile<A, B, C>;
  constexpr int pairs = projection_rows<A, B, C>();
  constexpr int rows = 2 * pairs;
  using Pass = typename T::template Pass<rows>;
  __shared__ Complex tile[rows * T::size];
  const auto* dims = mesh.partition.grid.n;
  const int h = mesh.planes;
  const int begin = blockIdx.y * pairs;
  const int row = threadIdx.x % rows;
  const int line = begin + row / 2;
  const int y = line / h, z = line % h;
  const int base = mesh.offset(y, z + (row % 2) * h);
  const int dy = mesh.offset(y, z + 2 * h);
  const int stride = dims[1] * dims[2] * 2 * mesh.frames;
  const double my = mesh.frequency(1, y);
  const Pass pass{tile, static_cast<int>(threadIdx.x / rows), row};
  pass.begin(y < dims[1], [&](int j) {
    const auto v = grid[base + j * stride];
    return row % 2 ? v : v - multiply_i(grid[dy + j * stride]) * my;
  });
  double virial[9] = {};
  const int col = threadIdx.x / pairs;
  const int p = threadIdx.x % pairs;
  // Pairing the lines changes the thread-to-frequency mapping.
  const int ky = (begin + p) / h, kz = (begin + p) % h;
  if (col < A * B && ky < dims[1]) {
    const Pass charge{tile, col, 2 * p};
    const Pass dipole{tile, col, 2 * p + 1};
    Complex q[C], x[C];
    charge.finish(q);
    dipole.finish(x);
#pragma unroll
    for (int j = 0; j < C; ++j) {
      const int kx = T::output(col, j);
      const double mx = mesh.frequency(0, kx);
      const auto rho = q[j] - multiply_i(x[j]) * mx;
      const int half = dims[2] / 2 + 1;
      const int offset = blockIdx.x * mesh.modes;
      const int i = offset + (kx * dims[1] + ky) * half + kz;
      const auto& mode = geometry[i];
      if (density) {
        density[i] = rho;
      }
      if constexpr (Stress) {
        if (mode.index >= 0) {
          add_stress(mode, rho, left, i, virial);
        }
      }
      // At zero m_z both signs are explicitly transformed along x and
      // y. Only the canonical representative stores the influence.
      int owner = i;
      if (kz == 0 && mode.index < 0) {
        owner = offset + mode.mirror / dims[2] * half;
      }
      q[j] = rho * geometry[owner].influence;
      x[j] = multiply_i(q[j]) * mx;
    }
    charge.begin_adjoint(q);
    dipole.begin_adjoint(x);
  }
  pass.finish_adjoint(y < dims[1], [&](int j, Complex v) {
    grid[base + j * stride] = v;
    if (row % 2 == 0) {
      grid[dy + j * stride] = multiply_i(v) * my;
    }
  });
  if constexpr (Stress) {
    write_slice_sum(virial, slices);
  }
}

// The final butterfly holds two fields through the mode projection.
// For coprime factors put the smaller odd radix last to bound live state.
template <int A, int B, int C>
auto projection_tile(Tile<A, B, C>) {
  if constexpr (C > A) {
    return Tile<C, B, A>{};
  } else {
    return Tile<A, B, C>{};
  }
}

template <int A, int B, int C>
int slice_count(Grid mesh, Tile<A, B, C>) {
  constexpr int pairs = projection_rows<A, B, C>();
  return (mesh.partition.grid.n[1] * mesh.planes + pairs - 1) / pairs;
}

inline int slice_count(Grid mesh) {
  return select_axis(mesh.partition.grid.n[0], [&](auto tile) {
    return slice_count(mesh, projection_tile(tile));
  });
}

template <bool Inverse>
void transform(Grid mesh,
               Complex* grid,
               const Complex* phase,
               cudaStream_t stream) {
  const auto* n = mesh.partition.grid.n;
  auto pack = [&](auto tile) {
    using T = decltype(tile);
    const int rows = T::rows / 2;
    const int blocks = (n[0] * n[1] + rows - 1) / rows;
    pack_axis<Inverse><<<dim3(mesh.frames, blocks), T::threads, 0, stream>>>(
        mesh, grid, phase, tile);
  };
  auto middle = [&](auto tile) {
    using T = decltype(tile);
    const int lines = n[0] * 3 * mesh.planes;
    const int blocks = (lines + T::rows - 1) / T::rows;
    middle_axis<Inverse><<<dim3(mesh.frames, blocks), T::threads, 0, stream>>>(
        mesh, grid, tile);
  };
  if constexpr (Inverse) {
    select_axis(n[1], middle);
    select_axis(n[2], pack);
  } else {
    select_axis(n[2], pack);
    select_axis(n[1], middle);
  }
}

template <bool Stress>
void solve(Grid mesh,
           Complex* grid,
           const Complex* phase,
           const Mode* geometry,
           Complex* density,
           const Complex* left,
           double* slices,
           cudaStream_t stream) {
  transform<false>(mesh, grid, phase, stream);
  select_axis(mesh.partition.grid.n[0], [&](auto tile) {
    const auto factors = projection_tile(tile);
    const dim3 blocks(mesh.frames, slice_count(mesh, factors));
    project_axis<Stress><<<blocks, kFrameThreads, 0, stream>>>(
        mesh, grid, geometry, density, left, slices, factors);
  });
  transform<true>(mesh, grid, phase, stream);
}

// The mode count scales with the number of pairs of transformed lines.
// Reducing each tensor component in one warp limits the serial depth.
static __global__ void collect_stress(const double* slices,
                                      int count,
                                      double* total) {
  const int frame = blockIdx.x;
  const int entry = blockIdx.y;
  double sum = 0.0;
  for (int i = threadIdx.x; i < count; i += kWarp) {
    sum += slices[(int64_t{frame} * count + i) * 9 + entry];
  }
  sum = warp_sum(sum);
  if (threadIdx.x == 0) {
    total[9LL * frame + entry] = sum;
  }
}

}  // namespace deepmd::long_range::pme::spectral
