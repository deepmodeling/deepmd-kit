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

// Coupled sweeps borrow FP32 rows between evaluation and reverse. The
// descriptor and Cartesian [x, y, z] channels occupy separate contiguous
// planes. Replaying a tile reads the same immutable values from the tape.
struct FeatureRows {
  struct Plane {
    const float *value, *direction;
    float* gradient;
    Index size;
    int width;

    void tangent(float* output,
                 const Exponents* scale,
                 cudaStream_t stream) const;
    void accumulate(const float* source, cudaStream_t stream) const;
  };

  Plane descriptor, l1;
  FeatureRows(const Program& p, Index first, Index count);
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
// After tiled accumulation, pass the full planes' gradient pointers as
// feature seeds. One exponent applies to the whole batch, including the
// contributions of overlapping tiles and the direct output seed.
void seed_output(const Program& p,
                 const float* weight,
                 Seeds seed,
                 const float* descriptor,
                 const float* l1,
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
