// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>

#include "graph/pair_potential.h"
#include "train/gpu/nv/engine.h"

namespace deepmd::training {
namespace {

constexpr int threads = 256;
int blocks(Index count) {
  return std::min<Index>((count + threads - 1) / threads, 65535);
}

// The inactive suffix has a sentinel key after every physical node. Sorting
// retains original edge order inside a row, including repeated image pairs.
__global__ void make_keys(Index edges,
                          Index nodes,
                          const bool* mask,
                          const Index* endpoint,
                          Index* keys,
                          Index* order) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < edges;
       i += Index(gridDim.x) * blockDim.x) {
    keys[i] = mask[i] ? endpoint[i] : nodes;
    order[i] = i;
  }
}

__global__ void pointers(Index nodes,
                         Index edges,
                         const Index* keys,
                         Index* offsets) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i <= nodes;
       i += Index(gridDim.x) * blockDim.x) {
    Index lo = 0, hi = edges;
    while (lo < hi) {
      Index mid = lo + (hi - lo) / 2;
      if (keys[mid] < i) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    offsets[i] = lo;
  }
}

// The destination permutation defines the internal edge axis. Its inverse
// is unnecessary: only displacements and random frame rolls retain input order.
__global__ void endpoints(Graph g,
                          const Index* index,
                          Index* keys,
                          Index* order) {
  for (Index e = Index(blockIdx.x) * blockDim.x + threadIdx.x; e < g.edges;
       e += Index(gridDim.x) * blockDim.x) {
    const Index i = g.original[e];
    const bool live = g.mask[i];
    const Index src = live ? index[i] : 0;
    const_cast<Index*>(g.src)[e] = src;
    const_cast<Index*>(g.dst)[e] = live ? index[g.edges + i] : 0;
    keys[e] = live ? src : g.nodes;
    order[e] = e;
  }
}

// Absolute IEEE bit patterns order nonnegative doubles and place every
// NaN above infinity. A nonfinite seed therefore disables normalization.
using Magnitude = unsigned long long;
struct Maximum {
  __device__ Magnitude operator()(Magnitude a, Magnitude b) const {
    return a > b ? a : b;
  }
};

template <class T>
__device__ Magnitude maximum(const T* data, Index n, Magnitude peak) {
  if (data) {
    for (Index i = threadIdx.x; i < n; i += blockDim.x) {
      peak = Maximum{}(peak, __double_as_longlong(fabs(double(data[i]))));
    }
  }
  return peak;
}

// The degree is the squared norm of the incident cutoff envelopes. Near
// isolation, angular normalization can amplify the reverse by several
// orders of magnitude. An empty row has no such coordinate response.
__device__ int response_shift(const float* degree, Index n) {
  using Reduction = cub::BlockReduce<float, threads>;
  __shared__ typename Reduction::TempStorage storage;
  float minimum = 1.f;
  for (Index i = threadIdx.x; i < n; i += blockDim.x) {
    const float value = degree[i];
    if (value > 0.f) {
      minimum = fminf(minimum, value);
    }
  }
  minimum = Reduction(storage).Reduce(
      minimum, [] __device__(float a, float b) { return fminf(a, b); });
  // Reserve one bit per lost normal exponent in the physical adjoint.
  // Limiting this to half the negative normal range leaves the other half
  // for small gradients on well-coordinated sites in the same batch.
  constexpr float normal = 0x1p-14f;
  constexpr int max_shift = 7;
  if (threadIdx.x || minimum >= normal * normal) {
    return 0;
  }
  return min(max_shift, ilogbf(normal) - ilogbf(sqrtf(minimum)));
}

struct FeatureSeed {
  const float* data;
  Index size;
};

// The physical adjoint and the input tangents enter the pullback
// bilinearly. Their exponents add. The direct energy seed uses this sum
// as well, so one inverse scale restores every parameter gradient.
__global__ void seed_exponents(Seeds seed,
                               Graph g,
                               const float* degree,
                               Index frames,
                               Pass pass,
                               Index outputs,
                               FeatureSeed descriptor = {},
                               FeatureSeed l1 = {}) {
  const int shift = degree ? response_shift(degree, g.real) : 0;
  if (pass == Pass::Forward) {
    if (!threadIdx.x) {
      *seed.scale = {0, shift};
    }
    return;
  }
  using Reduction = cub::BlockReduce<Magnitude, threads>;
  __shared__ typename Reduction::TempStorage storage;
  auto peak = maximum(seed.output, outputs, 0);
  peak = maximum(descriptor.data, descriptor.size, peak);
  peak = maximum(l1.data, l1.size, peak);
  // Explicit long-range derivatives reach the node features even when the
  // local graph has no live edge. Padding alone contributes no direction.
  if (g.real && (seed.explicit_geometry || g.dst_ptr[g.real] > 0)) {
    peak = maximum(seed.force, 3 * g.real, peak);
    peak = maximum(seed.virial, 9 * frames, peak);
  }
  // Onsite energy depends on the moment even without any incident edges.
  peak = maximum(seed.force_mag, 3 * g.real, peak);
  const double value =
      __longlong_as_double(Reduction(storage).Reduce(peak, Maximum{}));
  if (!threadIdx.x) {
    const int loss = value && isfinite(value) ? ilogb(value) : 0;
    // The displacement tangent retains the full normalized loss direction.
    // Further attenuation would erase subnormal cutoff derivatives.
    *seed.scale = {loss, loss + shift};
  }
}

template <int Sign, bool Tangent = false>
__global__ void scale_direction(float* dst,
                                const float* src,
                                Index size,
                                const Exponents* scale) {
  const int k = Sign * (Tangent ? scale->tangent : scale->adjoint);
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
       i += Index(gridDim.x) * blockDim.x) {
    dst[i] = k ? scalbnf(src[i], k) : src[i];
  }
}

__global__ void add_gradient(float* dst, const float* src, Index size) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
       i += Index(gridDim.x) * blockDim.x) {
    dst[i] += src[i];
  }
}

__global__ void coordinate_seed(Graph g, Field r, const double* x, Seeds seed) {
  const int shift = r.d && seed.scale ? -seed.scale->tangent : 0;
  auto component = [=](double v) { return shift ? scalbn(v, shift) : v; };
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < g.edges * 3;
       i += Index(gridDim.x) * blockDim.x) {
    const Index e = i / 3;
    const int a = i % 3;
    const double* vector = x + 3 * g.original[e];
    r.v[i] = static_cast<float>(vector[a]);
    if (!r.d) {
      continue;
    }
    double value = 0;
    if (g.active(e)) {
      const Index src = g.src[e], dst = g.dst[e];
      if (seed.force) {
        value = component(seed.force[3 * dst + a]) -
                component(seed.force[3 * src + a]);
      }
      if (seed.virial) {
        const double* stress = seed.virial + 9 * g.frame[src] + 3 * a;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          value -= component(stress[j]) * vector[j];
        }
      }
    }
    r.d[i] = static_cast<float>(value);
  }
}

__device__ double physical_scale(const Exponents* scale) {
  return scale ? scalbn(1., scale->adjoint) : 1.;
}

// Reference rows carry physical moments, but only the original atoms
// can receive a loss direction or contribute a magnetic force.
template <bool Reverse>
__global__ void magnetic_leaf(Graph g,
                              Field m,
                              const bool* mask,
                              const Exponents* scale,
                              const float* spin,
                              const double* direction,
                              double* force_mag) {
  const int k = m.d && scale ? -scale->tangent : 0;
  const double factor = Reverse ? physical_scale(scale) : 1.;
  const Index count = Reverse ? g.real : g.nodes;
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += Index(gridDim.x) * blockDim.x) {
    // The energy seed selects owned sites. A ghost still supplies its
    // moment to local sites and receives their magnetic force.
    const bool live = mask[g.type[i]];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const Index a = 3 * i + j;
      if constexpr (Reverse) {
        force_mag[a] = live ? -double(m.g[a]) * factor : 0.;
      } else {
        m.v[a] = live ? spin[a] : 0.f;
        if (m.d) {
          m.d[a] = live && i < g.real && direction
                       ? -float(scalbn(direction[a], k))
                       : 0.f;
        }
      }
    }
  }
}

// Each endpoint owns its CSR row. The virial follows the source frame of
// the neighbor-minus-center displacement, including periodic self edges.
template <bool Force, bool Virial>
__global__ void physical_gradient(Graph g,
                                  const double* vector,
                                  const float* gradient,
                                  Forces out) {
  const double factor = physical_scale(out.scale);
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < g.real * 3;
       i += Index(gridDim.x) * blockDim.x) {
    const Index node = i / 3;
    const int a = i % 3;
    double force = 0, v[3] = {};
    if constexpr (Force) {
      for (Index k = g.dst_ptr[node]; k < g.dst_ptr[node + 1]; ++k) {
        force += gradient[k * 3 + a];
      }
    }
    for (Index k = g.src_ptr[node]; k < g.src_ptr[node + 1]; ++k) {
      const Index e = g.src_order[k];
      const Index offset = 3 * e;
      double value = gradient[offset + a];
      if constexpr (Force) {
        force -= value;
      }
      if constexpr (Virial) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          v[j] -= value * vector[3 * g.original[e] + j];
        }
      }
    }
    if constexpr (Force) {
      out.force[i] = force * factor;
    }
    if constexpr (Virial) {
      if (g.src_ptr[node] != g.src_ptr[node + 1]) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          atomicAdd(out.virial + 9 * g.frame[node] + 3 * a + j, v[j] * factor);
        }
      }
    }
  }
}

__constant__ float zero_residual[kPairRow];

template <bool Physical>
__global__ void pair_energy(const Index* type,
                            const Index* frame,
                            const Index* index,
                            const double* vector,
                            const bool* mask,
                            const float* weight,
                            const float* table,
                            Index stride,
                            Index count,
                            double* energy,
                            Forces out) {
  for (Index e = Index(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
       e += Index(gridDim.x) * blockDim.x) {
    if (!mask[e]) {
      continue;
    }
    const Index src = index[e], dst = index[count + e];
    const float* row = table + (type[dst] * stride + type[src]) * kPairRow;
    float r[3];
    float r2 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      r[j] = static_cast<float>(vector[3 * e + j]);
      r2 += r[j] * r[j];
    }
    if (r2 >= row[8] * row[8]) {
      continue;
    }
    double u, scale;
    pair_components(row, zero_residual, r, r2, u, scale);
    if (energy) {
      atomicAdd(energy + dst, 0.5 * u);
    }
    if constexpr (Physical) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const double grad = 0.5 * weight[dst] * scale * r[a];
        if (out.force && src != dst) {
          atomicAdd(out.force + 3 * dst + a, grad);
          atomicAdd(out.force + 3 * src + a, -grad);
        }
        if (out.virial) {
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            atomicAdd(out.virial + 9 * frame[src] + 3 * a + j,
                      -grad * vector[3 * e + j]);
          }
        }
      }
    }
  }
}

}  // namespace

Index build_csr(const Graph& g,
                const Index* index,
                void* scratch,
                cudaStream_t stream) {
  const Index n = g.nodes, e = g.edges;
  if (!e) {
    if (scratch) {
      check_cuda(cudaMemsetAsync(const_cast<Index*>(g.src_ptr), 0,
                                 2 * (n + 1) * sizeof(Index), stream));
    }
    return 0;
  }
  int bits = 1;
  for (Index i = n; i > 1; i >>= 1) {
    ++bits;
  }
  WorkspaceArena layout(scratch, std::numeric_limits<Index>::max());
  auto keys = layout.take<Index>(e);
  auto sorted = layout.take<Index>(e);
  auto order = layout.take<Index>(e);
  size_t bytes = 0;
  auto sort = [&](void* tmp, const Index* output) {
    check_cuda(cub::DeviceRadixSort::SortPairs(tmp, bytes, keys, sorted, order,
                                               const_cast<Index*>(output), e, 0,
                                               bits, stream));
  };
  sort(nullptr, g.src_order);
  auto tmp = layout.take<char>(bytes);
  if (!scratch) {
    return layout.peak();
  }
  make_keys<<<blocks(e), threads, 0, stream>>>(e, n, g.mask, index + e, keys,
                                               order);
  sort(tmp, g.original);
  pointers<<<blocks(n + 1), threads, 0, stream>>>(
      n, e, sorted, const_cast<Index*>(g.dst_ptr));
  endpoints<<<blocks(e), threads, 0, stream>>>(g, index, keys, order);
  sort(tmp, g.src_order);
  pointers<<<blocks(n + 1), threads, 0, stream>>>(
      n, e, sorted, const_cast<Index*>(g.src_ptr));
  return 0;
}

void initialize(const Program& p,
                const double* vector,
                Seeds seed,
                Index frames,
                cudaStream_t stream) {
  const Graph& g = p.graph;
  // The tangent requires its exponent before evaluation. A value VJP
  // can wait for the external feature seeds before selecting one.
  if (seed.scale && p.pass == Pass::Pullback) {
    seed_exponents<<<1, threads, 0, stream>>>(seed, g,
                                              p.degree ? p.degree->v : nullptr,
                                              frames, p.pass, p.output->size());
  }
  if (p.moment && g.nodes) {
    magnetic_leaf<false><<<blocks(g.nodes), threads, 0, stream>>>(
        g, *p.moment, p.spin_mask, seed.scale, p.spin, seed.force_mag, nullptr);
  }
  if (g.edges) {
    coordinate_seed<<<blocks(g.edges * 3), threads, 0, stream>>>(g, *p.edge,
                                                                 vector, seed);
  }
}

void seed_output(const Program& p,
                 const float* weight,
                 Seeds seed,
                 const float* descriptor,
                 const float* l1,
                 cudaStream_t stream) {
  const bool physical = p.pass == Pass::Forward;
  const auto& g = p.graph;
  auto feature = [&](Var field, const float* src) {
    return FeatureSeed{src, src ? g.real * field->width : 0};
  };
  const auto scalar = feature(p.descriptor, descriptor);
  const auto vector = feature(p.l1, l1);
  if (seed.scale && p.pass != Pass::Pullback) {
    seed_exponents<<<1, threads, 0, stream>>>(
        seed, g, p.degree ? p.degree->v : nullptr, 0, p.pass, p.output->size(),
        scalar, vector);
  }
  auto inject = [&](Var field, FeatureSeed input) {
    const auto [src, size] = input;
    if (!src || !size) {
      return;
    }
    float* dst = field->h ? field->h : field->g;
    if (seed.scale) {
      scale_direction<-1>
          <<<blocks(size), threads, 0, stream>>>(dst, src, size, seed.scale);
    } else if (dst != src) {
      check_cuda(cudaMemcpyAsync(dst, src, size * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
  };
  inject(p.output, physical ? feature(p.output, weight)
                            : FeatureSeed{seed.output, p.output->size()});
  inject(p.descriptor, scalar);
  inject(p.l1, vector);
}

FeatureRows::FeatureRows(const Program& p, Index first, Index count) {
  require(p.cfg.coupled && first >= 0 && count >= 0 &&
              count <= p.graph.real - first,
          "Expected a physical row interval in a coupled CUDA traversal");
  auto slice = [&](const Field& field) {
    const Index offset = first * field.width;
    // The mixed pullback reads the physical adjoint from the tape. Only
    // the loss adjoint receives contributions from the external VJP.
    float* gradient = p.pass == Pass::Pullback ? field.h : field.g;
    return Plane{field.v + offset, field.d ? field.d + offset : nullptr,
                 gradient ? gradient + offset : nullptr, count * field.width,
                 field.width};
  };
  descriptor = slice(*p.descriptor);
  l1 = p.l1 ? slice(*p.l1) : Plane{};
}

// The external VJP consumes a physical direction. Only the displacement
// exponent applies here, since no physical adjoint has entered this product.
void FeatureRows::Plane::tangent(float* output,
                                 const Exponents* scale,
                                 cudaStream_t stream) const {
  if (!size) {
    return;
  }
  require(direction && output,
          "Expected a CUDA feature tangent and destination");
  if (scale) {
    scale_direction<1, true>
        <<<blocks(size), threads, 0, stream>>>(output, direction, size, scale);
  } else {
    check_cuda(cudaMemcpyAsync(output, direction, size * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
  }
}

void FeatureRows::Plane::accumulate(const float* source,
                                    cudaStream_t stream) const {
  if (size) {
    require(gradient && source, "Expected a CUDA feature gradient and source");
    add_gradient<<<blocks(size), threads, 0, stream>>>(gradient, source, size);
  }
}

void restore_gradients(float* gradients,
                       Index size,
                       const Exponents* scale,
                       cudaStream_t stream) {
  if (size) {
    scale_direction<1><<<blocks(size), threads, 0, stream>>>(
        gradients, gradients, size, scale);
  }
}

void scatter(const Program& p,
             const double* vector,
             Forces out,
             cudaStream_t stream) {
  const Graph& g = p.graph;
  if (!g.real) {
    return;
  }
  if (out.force_mag) {
    magnetic_leaf<true><<<blocks(g.real), threads, 0, stream>>>(
        g, *p.moment, p.spin_mask, out.scale, nullptr, nullptr, out.force_mag);
  }
  auto launch = [&](auto kernel) {
    kernel<<<blocks(g.real * 3), threads, 0, stream>>>(g, vector, p.edge->g,
                                                       out);
  };
  if (out.force && out.virial) {
    launch(physical_gradient<true, true>);
  } else if (out.force) {
    launch(physical_gradient<true, false>);
  } else if (out.virial) {
    launch(physical_gradient<false, true>);
  }
}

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
                 cudaStream_t stream) {
  if (count) {
    auto launch = [&](auto kernel) {
      kernel<<<blocks(count), threads, 0, stream>>>(type, frame, index, vector,
                                                    mask, weight, pairs, stride,
                                                    count, energy, out);
    };
    if (out.force || out.virial) {
      launch(pair_energy<true>);
    } else if (energy) {
      launch(pair_energy<false>);
    }
  }
}

}  // namespace deepmd::training
