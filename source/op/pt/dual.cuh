// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

namespace deepmd {

// The two components carry a primal value and its directional derivative.
template <typename T>
struct Dual {
  using Scalar = T;
  T v;
  T d;

  Dual() = default;
  __device__ Dual(T value, T tangent = T{}) : v(value), d(tangent) {}
};

template <typename T>
__device__ __forceinline__ Dual<T> d_make(T v, T d) {
  return {v, d};
}

template <typename T>
__device__ __forceinline__ Dual<T> d_add(Dual<T> a, Dual<T> b) {
  return {a.v + b.v, a.d + b.d};
}

template <typename T>
__device__ __forceinline__ Dual<T> d_sub(Dual<T> a, Dual<T> b) {
  return {a.v - b.v, a.d - b.d};
}

template <typename T>
__device__ __forceinline__ Dual<T> d_mul(Dual<T> a, Dual<T> b) {
  return {a.v * b.v, a.v * b.d + a.d * b.v};
}

template <typename T>
__device__ __forceinline__ Dual<T> d_scale(Dual<T> a, T s) {
  return {a.v * s, a.d * s};
}

template <class T>
__device__ inline Dual<T> operator+(Dual<T> a, Dual<T> b) {
  return d_add(a, b);
}
template <class T>
__device__ inline Dual<T> operator-(Dual<T> a, Dual<T> b) {
  return d_sub(a, b);
}
template <class T>
__device__ inline Dual<T> operator-(Dual<T> a) {
  return {-a.v, -a.d};
}
template <class T>
__device__ inline Dual<T> operator*(Dual<T> a, Dual<T> b) {
  return d_mul(a, b);
}
template <class T>
__device__ inline Dual<T> operator/(Dual<T> a, Dual<T> b) {
  T q = a.v / b.v;
  return {q, (a.d - q * b.d) / b.v};
}
template <class T>
__device__ inline Dual<T> operator+(Dual<T> a, typename Dual<T>::Scalar b) {
  return {a.v + b, a.d};
}
template <class T>
__device__ inline Dual<T> operator+(typename Dual<T>::Scalar a, Dual<T> b) {
  return b + a;
}
template <class T>
__device__ inline Dual<T> operator-(Dual<T> a, typename Dual<T>::Scalar b) {
  return {a.v - b, a.d};
}
template <class T>
__device__ inline Dual<T> operator-(typename Dual<T>::Scalar a, Dual<T> b) {
  return {a - b.v, -b.d};
}
template <class T>
__device__ inline Dual<T> operator*(Dual<T> a, typename Dual<T>::Scalar b) {
  return d_scale(a, b);
}
template <class T>
__device__ inline Dual<T> operator*(typename Dual<T>::Scalar a, Dual<T> b) {
  return d_scale(b, a);
}
template <class T>
__device__ inline Dual<T> operator/(Dual<T> a, typename Dual<T>::Scalar b) {
  return {a.v / b, a.d / b};
}
template <class T>
__device__ inline Dual<T> operator/(typename Dual<T>::Scalar a, Dual<T> b) {
  return Dual<T>{a, 0} / b;
}
template <class T>
__device__ inline Dual<T>& operator+=(Dual<T>& a, Dual<T> b) {
  return a = a + b;
}
template <class T>
__device__ inline Dual<T>& operator-=(Dual<T>& a, Dual<T> b) {
  return a = a - b;
}
template <class T>
__device__ inline Dual<T>& operator*=(Dual<T>& a, Dual<T> b) {
  return a = a * b;
}
template <class T>
__device__ inline Dual<T>& operator/=(Dual<T>& a, Dual<T> b) {
  return a = a / b;
}
template <class T>
__device__ inline Dual<T>& operator+=(Dual<T>& a, typename Dual<T>::Scalar b) {
  return a = a + b;
}
template <class T>
__device__ inline Dual<T>& operator-=(Dual<T>& a, typename Dual<T>::Scalar b) {
  return a = a - b;
}
template <class T>
__device__ inline Dual<T>& operator*=(Dual<T>& a, typename Dual<T>::Scalar b) {
  return a = a * b;
}
template <class T>
__device__ inline Dual<T>& operator/=(Dual<T>& a, typename Dual<T>::Scalar b) {
  return a = a / b;
}

#ifdef __CUDACC__
__device__ inline float reciprocal_norm(float a) { return rsqrtf(a); }
__device__ inline double reciprocal_norm(double a) { return rsqrt(a); }

template <class T>
__device__ Dual<T> reciprocal_norm(Dual<T> a) {
  const T inv = reciprocal_norm(a.v);
  return {inv, T(-0.5) * inv * inv * inv * a.d};
}

template <class T>
__device__ T reciprocal(T a) {
  return T(1) / a;
}

template <class T>
__device__ Dual<T> reciprocal(Dual<T> a) {
  const T inv = reciprocal(a.v);
  return {inv, T(-1) * inv * inv * a.d};
}

template <class T>
__device__ Dual<T> exp(Dual<T> a) {
  const T y = ::exp(a.v);
  return {y, a.d * y};
}

template <class T>
__device__ Dual<T> tanh(Dual<T> a) {
  const T y = ::tanh(a.v);
  return {y, a.d * (T(1) - y * y)};
}
#endif

}  // namespace deepmd
