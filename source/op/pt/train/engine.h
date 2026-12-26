// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "program.cuh"

namespace deepmd::training {

struct Exponents {
  int tangent, adjoint;
};

struct Forces {
  double *force, *virial, *force_mag = nullptr;
  const Exponents* scale = nullptr;
};

struct Seeds {
  const double *force, *virial;
  const float* output;
  const double* force_mag = nullptr;
  Exponents* scale = nullptr;
  bool explicit_geometry = false;
};

Index build_csr(const Graph& g,
                const Index* index,
                void* scratch,
                cudaStream_t stream);
void initialize(const Program& p,
                const double* vector,
                Seeds seed,
                Index frames,
                cudaStream_t stream);
void seed_output(const Program& p,
                 const float* weight,
                 Seeds seed,
                 const float* descriptor,
                 const float* l1,
                 cudaStream_t stream);
void feature_tangent(const Field& field,
                     Index rows,
                     float* output,
                     const Exponents* scale,
                     cudaStream_t stream);
void restore_gradients(float* gradients,
                       Index size,
                       const Exponents* scale,
                       cudaStream_t stream);
void scatter(const Program& p,
             const double* vector,
             Forces out,
             cudaStream_t stream);
void short_range(const Index* type,
                 const Index* frame,
                 const Index* index,
                 const double* vector,
                 const bool* mask,
                 const float* weight,
                 const float* pairs,
                 Index stride,
                 Index count,
                 double* energy,
                 Forces out,
                 cudaStream_t stream);

}  // namespace deepmd::training
