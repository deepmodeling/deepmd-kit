// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <type_traits>

#include "cuda_sh_math.cuh"
#include "runtime/cuda_workspace.h"

namespace deepmd::rotation {

// The packed degree-one basis is (y, z, -x). Reflecting the x axis
// on both sides of R(q) gives the two frame tangents a and b and the
// normal n. Every row has length s = |q|^2, including off the unit sphere.
template <class T>
struct Triple {
  T x, y, z;
};

template <class T>
struct Frame {
  Triple<T> a, b, n;
  T s;
  __device__ Frame(T w, T x, T y, T z) {
    const T p = w * w + z * z, r = x * x + y * y;
    s = p + r;
    a = {w * w + x * x - y * y - z * z, 2.f * (w * z - x * y),
         -2.f * (x * z + w * y)};
    b = {-2.f * (x * y + w * z), w * w - x * x + y * y - z * z,
         2.f * (y * z - w * x)};
    n = {2.f * (w * y - x * z), 2.f * (y * z + w * x), p - r};
  }
};

template <class T>
struct Pair {
  T x, y;
};

template <class T>
__device__ __forceinline__ Pair<T> complex_step(Pair<T> z, Triple<T> v) {
  return {z.x * v.x - z.y * v.y, z.x * v.y + z.y * v.x};
}

// For m >= 0 the two real components are the real and imaginary parts
// of (n.x + i n.y)^m Q_l^m(n.z). Each tangent annihilates s, so Q and
// its z derivative share a scalar Legendre recurrence. The derivative
// of the complex power uses m times the preceding power. Multiplying by
// s^(L-l) reproduces the homogeneous degree 2L of the frozen polynomials.
template <int L, class T, class Store>
__device__ __forceinline__ void write_runs(const Frame<T>& f, Store store) {
  constexpr int dim = packed_dim<L>();
  T lifts[L + 1];
  lifts[L] = T{1.f};
#pragma unroll
  for (int l = L - 1; l >= 0; --l) {
    lifts[l] = f.s * lifts[l + 1];
  }
  const T r2 = f.s * f.s;
  Pair<T> z = {T{1.f}, T{}};
  float diagonal = 1.f;
#pragma unroll
  for (int m = 0; m <= L; ++m) {
    const auto da = complex_step(z, f.a), db = complex_step(z, f.b);
    if (m) {
      z = complex_step(z, f.n);
    }
    if (m > 1) {
      diagonal *= sqrtf(float(2 * m - 1) / float(2 * m));
    }
    T u{diagonal}, du{}, v{}, dv{};
#pragma unroll
    for (int l = m; l <= L; ++l) {
      if (l > m) {
        const float den = float(l * l - m * m);
        const float a = float(2 * l - 1) / sqrtf(den);
        const float b = sqrtf(float((l - 1) * (l - 1) - m * m) / den);
        const T value = a * f.n.z * u - b * r2 * v;
        const T slope = a * (u + f.n.z * du) - b * r2 * dv;
        v = u;
        dv = du;
        u = value;
        du = slope;
      }
      const int c = l * l + l;
      const T w = u * lifts[l];
      store(c + m, w * z.x);
      if (m) {
        store(c - m, w * z.y);
      }
      if (!l) {
        continue;
      }
      const T scale = lifts[l] / sqrtf(0.5f * l * (l + 1));
      const T D = float(m) * u * scale, dz = du * scale;
      const auto tangent = [&](int k, Pair<T> d, T t) {
        const int j = k * (dim - 1) + c;
        store(j + m, D * d.x + dz * t * z.x);
        if (m) {
          store(j - m, D * d.y + dz * t * z.y);
        }
      };
      tangent(1, db, f.b.z);
      tangent(2, da, f.a.z);
    }
  }
}

template <class T>
__device__ __forceinline__ T shift(T value, int delta, int width) {
  if constexpr (std::is_same_v<T, float>) {
    return __shfl_down_sync(0xffffffff, value, delta, width);
  } else {
    return {__shfl_down_sync(0xffffffff, value.v, delta, width),
            __shfl_down_sync(0xffffffff, value.d, delta, width)};
  }
}

template <class T>
__device__ __forceinline__ T inverse_norm(T s) {
  if constexpr (std::is_same_v<T, float>) {
    return s == 0.f ? 0.f : 2.f / s;
  } else {
    return s.v == 0.f ? T{} : 2.f / s;
  }
}

// One lane owns a cosine/sine pair for (l,m) with m >= 0. A right
// rotation of the quaternion mixes adjacent m for x and y, and the
// pair itself for z. The zero order is unpaired, giving its generator
// coefficient an extra factor sqrt(2). All three local orders use the
// same generators because the rotation acts on the global index.
template <int L>
constexpr int rotation_group = L <= 2   ? 8
                               : L <= 4 ? 16
                                        : 32;

template <int L, class T, class Read, class Adj, class Load, class Store>
__device__ __forceinline__ void pullback(deepmd::workspace::Index count,
                                         deepmd::workspace::Index stride,
                                         Read run,
                                         Adj grad,
                                         Load load,
                                         Store store) {
  using Index = deepmd::workspace::Index;
  constexpr int dim = packed_dim<L>();
  constexpr int group = rotation_group<L>;
  const Index e = (Index(blockIdx.x) * blockDim.x + threadIdx.x) / group;
  // Whole warps participate in the rotation shuffles.
  if (Index(blockIdx.x) * (blockDim.x / group) >= count) {
    return;
  }
  const int rank = threadIdx.x % group;
  int l = 0;
#pragma unroll
  for (int i = 1; i <= L; ++i) {
    l += rank >= i * (i + 1) / 2;
  }
  const int m = rank - l * (l + 1) / 2;
  const float k = sqrtf((l - min(m, l)) * (l + m + 1) * (m ? 0.25f : 0.5f));
  const int center = l * l + l;
  T gx{}, gy{}, gz{}, gs{};
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const Index p = e * stride + i * (dim - 1) + center;
    const bool live = e < count && m <= l && (l || !i);
    const T c = live ? run(p + m) : T{};
    const T s = live && m ? run(p - m) : T{};
    const T dc = live ? grad(p + m) : T{};
    const T ds = live && m ? grad(p - m) : T{};
    const T C = shift(c, 1, group);
    const T S = shift(s, 1, group);
    const T dC = shift(dc, 1, group);
    const T dS = shift(ds, 1, group);
    gx += k * (dS * c - dc * S + ds * C - dC * s);
    gy += k * (dC * c - dc * C + dS * s - ds * S);
    gz += float(m) * (ds * c - dc * s);
    gs += dc * c + ds * s;
  }
#pragma unroll
  for (int step = group / 2; step; step /= 2) {
    gx += shift(gx, step, group);
    gy += shift(gy, step, group);
    gz += shift(gz, step, group);
    gs += shift(gs, step, group);
  }
  if (e >= count || rank) {
    return;
  }
  // Euler homogeneity supplies the radial component. The three angular
  // components belong to q*i/2, q*j/2 and q*k/2. The only zero quaternion
  // is a guard, whose homogeneous polynomial and first derivative vanish.
  const auto q = load(e);
  const T w = q.x, x = q.y, y = q.z, z = q.w;
  const T s = (w * w + z * z) + (x * x + y * y);
  const T scale = inverse_norm(s);
  gs *= float(L);
  store(e, scale * (w * gs - x * gx - y * gy - z * gz),
        scale * (x * gs + w * gx + y * gz - z * gy),
        scale * (y * gs + w * gy + z * gx - x * gz),
        scale * (z * gs + w * gz + x * gy - y * gx));
}

}  // namespace deepmd::rotation
