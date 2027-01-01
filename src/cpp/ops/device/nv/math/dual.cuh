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

// Scalar kernels write values, differentiated kernels write tangents.
template <class T>
__device__ inline T component(T x) {
  return x;
}

template <class T>
__device__ inline T component(Dual<T> x) {
  return x.d;
}

template <class T>
__device__ inline Dual<T> operator+(Dual<T> a, Dual<T> b) {
  return {a.v + b.v, a.d + b.d};
}
template <class T>
__device__ inline Dual<T> operator-(Dual<T> a, Dual<T> b) {
  return {a.v - b.v, a.d - b.d};
}
template <class T>
__device__ inline Dual<T> operator-(Dual<T> a) {
  return {-a.v, -a.d};
}
template <class T>
__device__ inline Dual<T> operator*(Dual<T> a, Dual<T> b) {
  return {a.v * b.v, a.v * b.d + a.d * b.v};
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
  return {a.v * b, a.d * b};
}
template <class T>
__device__ inline Dual<T> operator*(typename Dual<T>::Scalar a, Dual<T> b) {
  return b * a;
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
  // Apply the tangent before repeated inverse factors can overflow.
  return {inv, T(-0.5) * a.d * inv * inv * inv};
}

template <class T>
__device__ T reciprocal(T a) {
  return T(1) / a;
}

template <class T>
__device__ Dual<T> reciprocal(Dual<T> a) {
  const T inv = reciprocal(a.v);
  return {inv, -a.d * inv * inv};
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
