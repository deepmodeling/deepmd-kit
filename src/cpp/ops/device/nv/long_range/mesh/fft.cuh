// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>

namespace deepmd::long_range::pme::fft {

using Complex = double2;

__device__ inline Complex operator+(Complex a, Complex b) {
  return {a.x + b.x, a.y + b.y};
}

__device__ inline Complex operator-(Complex a, Complex b) {
  return {a.x - b.x, a.y - b.y};
}

__device__ inline Complex operator*(Complex a, double b) {
  return {a.x * b, a.y * b};
}

__device__ inline Complex operator*(Complex a, Complex b) {
  return {a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y};
}

// Flip the imaginary sign bit without issuing an FP64 add.
__device__ inline Complex conjugate(Complex a) {
  return {a.x, __hiloint2double(__double2hiint(a.y) ^ 0x80000000u,
                                __double2loint(a.y))};
}

__device__ inline Complex multiply_i(Complex a) { return {-a.y, a.x}; }

__device__ inline void radix3(Complex& x, Complex& y, Complex& z) {
  const auto sum = y + z;
  const auto diff = multiply_i(y - z);
  const auto center = x - sum * 0.5;
  x = x + sum;
  y = center - diff * 0.86602540378443864676;
  z = center + diff * 0.86602540378443864676;
}

// Unnormalized negative-phase DFTs. The odd radices combine the conjugate
// coefficients of input pairs j and n-j before the scalar products.
template <int R>
__device__ __forceinline__ void butterfly(Complex* a) {
  static_assert(R >= 1 && (R <= 7 || R == 9));
  if constexpr (R == 2) {
    const auto x = a[0];
    a[0] = x + a[1];
    a[1] = x - a[1];
  } else if constexpr (R == 3) {
    radix3(a[0], a[1], a[2]);
  } else if constexpr (R == 4) {
    const auto x = a[0] + a[2], y = a[1] + a[3];
    const auto u = a[0] - a[2], v = multiply_i(a[1] - a[3]);
    a[0] = x + y;
    a[2] = x - y;
    a[1] = u - v;
    a[3] = u + v;
  } else if constexpr (R == 5) {
    const auto x = a[1] + a[4], y = a[2] + a[3];
    const auto u = multiply_i(a[1] - a[4]), v = multiply_i(a[2] - a[3]);
    const auto mid = a[0] - (x + y) * 0.25;
    const auto h1 = mid + (x - y) * 0.55901699437494742410;
    const auto h2 = mid - (x - y) * 0.55901699437494742410;
    constexpr double s1 = 0.95105651629515357212;
    constexpr double s2 = 0.58778525229247312917;
    const auto k1 = u * s1 + v * s2, k2 = u * s2 - v * s1;
    a[0] = a[0] + (x + y);
    a[1] = h1 - k1;
    a[4] = h1 + k1;
    a[2] = h2 - k2;
    a[3] = h2 + k2;
  } else if constexpr (R == 6) {
    auto x = a[0] + a[3], y = a[2] + a[5], z = a[4] + a[1];
    auto u = a[0] - a[3], v = a[2] - a[5], w = a[4] - a[1];
    radix3(x, y, z);
    radix3(u, v, w);
    a[0] = x;
    a[1] = v;
    a[2] = z;
    a[3] = u;
    a[4] = y;
    a[5] = w;
  } else if constexpr (R == 7) {
    constexpr double c1 = 0.62348980185873353053;
    constexpr double c2 = -0.22252093395631440429;
    constexpr double c3 = -0.90096886790241912624;
    constexpr double s1 = 0.78183148246802980871;
    constexpr double s2 = 0.97492791218182360702;
    constexpr double s3 = 0.43388373911755812048;
    const auto x = a[1] + a[6], y = a[2] + a[5], z = a[3] + a[4];
    const auto u = multiply_i(a[1] - a[6]), v = multiply_i(a[2] - a[5]);
    const auto w = multiply_i(a[3] - a[4]);
    const auto h1 = a[0] + x * c1 + y * c2 + z * c3;
    const auto h2 = a[0] + x * c2 + y * c3 + z * c1;
    const auto h3 = a[0] + x * c3 + y * c1 + z * c2;
    const auto k1 = u * s1 + v * s2 + w * s3;
    const auto k2 = u * s2 - v * s3 - w * s1;
    const auto k3 = u * s3 - v * s1 + w * s2;
    a[0] = a[0] + x + y + z;
    a[1] = h1 - k1;
    a[6] = h1 + k1;
    a[2] = h2 - k2;
    a[5] = h2 + k2;
    a[3] = h3 - k3;
    a[4] = h3 + k3;
  } else if constexpr (R == 9) {
    constexpr Complex w1{0.76604444311897803520, -0.64278760968653932632};
    constexpr Complex w2{0.17364817766693034885, -0.98480775301220805937};
    constexpr Complex w4{-0.93969262078590838405, -0.34202014332566873304};
    radix3(a[0], a[3], a[6]);
    radix3(a[1], a[4], a[7]);
    radix3(a[2], a[5], a[8]);
    a[4] = a[4] * w1;
    a[5] = a[5] * w2;
    a[7] = a[7] * w2;
    a[8] = a[8] * w4;
    radix3(a[0], a[1], a[2]);
    radix3(a[3], a[4], a[5]);
    radix3(a[6], a[7], a[8]);
    const auto t1 = a[1], t2 = a[2], t5 = a[5];
    a[1] = a[3];
    a[2] = a[6];
    a[5] = a[7];
    a[3] = t1;
    a[6] = t2;
    a[7] = t5;
  }
}

// Negative phase exp(-2 pi i j / 27) for j = 0,...,8.
static __device__ __constant__ Complex phase27[9] = {
    {1.0, 0.0},
    {0.97304487057982383883, -0.23061587074244017845},
    {0.89363264032341224819, -0.44879918020046217279},
    {0.76604444311897803520, -0.64278760968653932632},
    {0.59715859170278616485, -0.80212319275504378508},
    {0.39607976603915682370, -0.91821610688027401476},
    {0.17364817766693034885, -0.98480775301220805937},
    {-0.05814482891047582854, -0.99830815827126820805},
    {-0.28680323271109025310, -0.95798951231548887444}};

// Squares of the rounded phase27 entries. For (x,y), the components
// are fma(x,x,-y*y) and fma(x,y,x*y), with one rounded product in each.
static __device__ __constant__ Complex phase27_squared[9] = {
    {1.0, 0.0},
    {0.89363264032341216403, -0.44879918020046211113},
    {0.59715859170278617896, -0.80212319275504384564},
    {0.17364817766693030343, -0.98480775301220813134},
    {-0.28680323271109015026, -0.95798951231548878926},
    {-0.68624163786873348947, -0.7273736415730487348},
    {-0.93969262078590831688, -0.34202014332566871291},
    {-0.99323835774194291215, 0.11609291412523022047},
    {-0.83548781141293648744, 0.54950897807080612001}};

constexpr int crt_stride(int n, int factor) {
  if (factor == 1) {
    return 0;
  }
  for (int step = n / factor; step < n; step += n / factor) {
    if (step % factor == 1) {
      return step;
    }
  }
  return 0;
}

// For coprime A,B,C the Good-Thomas input permutation is
// n = BC a + AC b + AB c (mod N), with output k mod (A,B,C).
// For A=9,C=3 the combined index 3a+c uses the Cooley-Tukey phase
// exp(-2 pi i k_a c / 27) and output frequency k_a+9 k_c.
// Each block transforms several lines in place. Thread groups exchange
// the three axes of a factorization in shared memory.
template <int A, int B, int C>
struct Tile {
  static constexpr int size = A * B * C;
  static constexpr int width = std::max({A * C * (B != 1), A * B, B * C});
  // For radix 9, the final stage assigns a warp to each phase index.
  // Radix-5 tiles group six or eight lines for the three butterfly stages.
  static constexpr int rows = A == 9 ? 32 / B : (B % 3 == 0 ? 6 : 8);
  static constexpr int threads = width * rows;
  static constexpr bool coupled = std::gcd(A, C) != 1;
  static_assert(!coupled || (A == 9 && C == 3));
  static_assert(std::gcd(B, A* C) == 1);
  static_assert(threads <= 1024 && size * rows * sizeof(Complex) <= 48 * 1024);

  __device__ static int input(int col, int j) {
    const int origin = (col / C) * A * C + (col % C) * (coupled ? B : A * B);
    return (origin + B * C * j) % size;
  }

  __device__ static int output(int col, int j) {
    constexpr int sa = crt_stride(size, coupled ? A * C : A);
    constexpr int sb = crt_stride(size, B);
    constexpr int sc = coupled ? A * sa : crt_stride(size, C);
    return (col / B * sa + col % B * sb + j * sc) % size;
  }

  // A tile may use fewer rows for paired transforms that share a block.
  template <int Rows = rows>
  struct Pass {
    Complex* data;
    int col, row;

    __device__ void middle(bool active) const {
      __syncthreads();
      if constexpr (B != 1) {
        const int offset = (col / C) * B * C + col % C;
        Complex v[B];
        if (col < A * C && active) {
#pragma unroll
          for (int j = 0; j < B; ++j) {
            v[j] = data[(offset + j * C) * Rows + row];
          }
          butterfly<B>(v);
        }
        __syncthreads();
        if (col < A * C && active) {
#pragma unroll
          for (int j = 0; j < B; ++j) {
            data[(offset + j * C) * Rows + row] = v[j];
          }
        }
        __syncthreads();
      }
    }

    template <class Load>
    __device__ void begin(bool active, Load load) const {
      if (col < B * C && active) {
        Complex v[A];
#pragma unroll
        for (int j = 0; j < A; ++j) {
          v[j] = load(input(col, j));
        }
        butterfly<A>(v);
#pragma unroll
        for (int j = 0; j < A; ++j) {
          data[(j * B * C + col) * Rows + row] = v[j];
        }
      }
      middle(active);
    }

    __device__ void rotate(Complex* v) const {
      if constexpr (coupled) {
        // The operand order fixes the product rounded before the FMA.
        const auto phase = phase27[col / B];
        v[1] = v[1] * phase;
        v[2] = phase27_squared[col / B] * v[2];
      }
    }

    __device__ void finish(Complex* v) const {
#pragma unroll
      for (int j = 0; j < C; ++j) {
        v[j] = data[(col * C + j) * Rows + row];
      }
      rotate(v);
      butterfly<C>(v);
    }

    // The adjoint visits C, B, A in reverse order. Conjugating both
    // endpoints lets all three factors use negative-phase butterflies.
    __device__ void begin_adjoint(Complex* v) const {
#pragma unroll
      for (int j = 0; j < C; ++j) {
        v[j] = conjugate(v[j]);
      }
      butterfly<C>(v);
      rotate(v);
#pragma unroll
      for (int j = 0; j < C; ++j) {
        data[(col * C + j) * Rows + row] = v[j];
      }
    }

    template <class Store>
    __device__ void finish_adjoint(bool active, Store store) const {
      middle(active);
      if (col < B * C && active) {
        Complex v[A];
#pragma unroll
        for (int j = 0; j < A; ++j) {
          v[j] = data[(j * B * C + col) * Rows + row];
        }
        butterfly<A>(v);
#pragma unroll
        for (int j = 0; j < A; ++j) {
          store(input(col, j), conjugate(v[j]));
        }
      }
    }

    template <class Load, class Store>
    __device__ void transform(bool active, Load load, Store store) const {
      begin(active, load);
      if (col < A * B && active) {
        Complex v[C];
        finish(v);
#pragma unroll
        for (int j = 0; j < C; ++j) {
          store(output(col, j), v[j]);
        }
      }
    }
  };
};

template <class T>
__global__ void transform_axis(
    Complex* grid, int lines, int stride, bool inverse, const Complex* phase) {
  __shared__ Complex tile[T::size * T::rows];
  const int row = threadIdx.x % T::rows;
  const int col = threadIdx.x / T::rows;
  const int line = blockIdx.x * T::rows + row;
  const bool active = line < lines;
  const int base = active ? line + line / stride * (T::size - 1) * stride : 0;
  const typename T::template Pass<> pass{tile, col, row};
  pass.transform(
      active,
      [&](int j) {
        const int point = base + j * stride;
        const auto v = grid[point];
        if (inverse) {
          return conjugate(v);
        }
        return phase ? v * conjugate(phase[point / 2]) : v;
      },
      [&](int j, Complex v) {
        const int point = base + j * stride;
        if (inverse) {
          v = conjugate(v);
          if (phase) {
            // The rotation rounds the product of the imaginary input
            // before adding the contribution of the real input.
            const auto p = phase[point / 2];
            v = {fma(v.x, p.x, -v.y * p.y), fma(v.x, p.y, v.y * p.x)};
          }
        }
        grid[point] = v;
      });
}

using Axis = void (*)(Complex*, int, int, bool, const Complex*, cudaStream_t);

template <class T>
void execute(Complex* grid,
             int lines,
             int stride,
             bool inverse,
             const Complex* phase,
             cudaStream_t stream) {
  const int blocks = 1 + (lines - 1) / T::rows;
  transform_axis<T>
      <<<blocks, T::threads, 0, stream>>>(grid, lines, stride, inverse, phase);
}

template <class Select>
auto select_axis(int n, Select select) {
  switch (n) {
    case 5 * 2 * 7:
      return select(Tile<5, 2, 7>{});
    case 5 * 3 * 7:
      return select(Tile<5, 3, 7>{});
    case 5 * 4 * 7:
      return select(Tile<5, 4, 7>{});
    case 5 * 6 * 7:
      return select(Tile<5, 6, 7>{});
    case 9 * 1 * 3:
      return select(Tile<9, 1, 3>{});
    case 9 * 2 * 3:
      return select(Tile<9, 2, 3>{});
    case 9 * 4 * 3:
      return select(Tile<9, 4, 3>{});
    default:
      return decltype(select(Tile<9, 1, 3>{}))();
  }
}

struct Plan {
  Axis axis[3];
  int lines[3], stride[3];
  bool init(const int* shape, int channels) {
    const int64_t volume = int64_t{shape[0]} * shape[1] * shape[2] * channels;
    if (volume > std::numeric_limits<int>::max()) {
      return false;
    }
    int step = channels;
    for (int d = 2; d >= 0; --d) {
      axis[d] = select_axis(
          shape[d], [](auto tile) -> Axis { return execute<decltype(tile)>; });
      if (!axis[d]) {
        return false;
      }
      lines[d] = volume / shape[d];
      stride[d] = step;
      step *= shape[d];
    }
    return true;
  }
  // The phase of a residue class acts in real space. Both packed fields
  // share it, at the input of the first axis or output of the last axis.
  void transform(Complex* grid,
                 int direction,
                 const Complex* phase,
                 cudaStream_t stream) const {
    const bool inverse = direction == CUFFT_INVERSE;
    for (int d = 0; d < 3; ++d) {
      const auto* rotation = d == (inverse ? 2 : 0) ? phase : nullptr;
      axis[d](grid, lines[d], stride[d], inverse, rotation, stream);
    }
  }
};

}  // namespace deepmd::long_range::pme::fft
