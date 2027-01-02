// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ops/empty.h>
#include <ATen/ops/zeros_like.h>

#include "device/nv/math/scalar/dual.cuh"
#include "field.h"

namespace deepmd::long_range::training {

inline Jet empty_jet(at::IntArrayRef size,
                     const at::TensorOptions& options,
                     bool tangent) {
  return {at::empty(size, options),
          tangent ? at::empty(size, options) : at::Tensor{}};
}

inline Jet empty_like(const Jet& x) {
  return empty_jet(x.v.sizes(), x.v.options(), x.d.defined());
}

inline Jet zeros_like(const Jet& x) {
  return {at::zeros_like(x.v),
          x.d.defined() ? at::zeros_like(x.d) : at::Tensor{}};
}

// Network tensors use float storage. Field arithmetic and its directional
// derivatives use double, including the contractions at the network boundary.
template <class T, class S = double>
struct JetView {
  T *v = nullptr, *d = nullptr;

  JetView() = default;
  JetView(const Jet& x) : JetView(&x) {}
  explicit JetView(const Jet* x)
      : v(x && x->v.defined() ? x->v.data_ptr<T>() : nullptr),
        d(x && x->d.defined() ? x->d.data_ptr<T>() : nullptr) {}

  __device__ Dual<S> load(int64_t i) const { return {v[i], d ? d[i] : S{}}; }

  __device__ void store(int64_t i, Dual<S> x) const {
    v[i] = x.v;
    if (d) {
      d[i] = x.d;
    }
  }

  __device__ void add(int64_t i, Dual<S> x) const {
    v[i] += x.v;
    if (d) {
      d[i] += x.d;
    }
  }
};

}  // namespace deepmd::long_range::training
