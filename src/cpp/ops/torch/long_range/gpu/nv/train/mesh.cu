// SPDX-License-Identifier: LGPL-3.0-or-later
//
// The particle-mesh map is W^T H W minus the free-space diagonal.
// Fractional coordinates in W move only with the position seed. Strain
// acts on the volume, the kernel and both dipole projections in H.

#include <ATen/cuda/CUDAContext.h>

#include <limits>
#include <memory>

#include "jet.cuh"
#include "long_range/gpu/nv/mesh/multipole_mesh.cuh"
#include "long_range/gpu/nv/multipole.cuh"
#include "spectrum.cuh"

namespace deepmd::long_range::training {
namespace {

using namespace pme;

struct MeshRows {
  int64_t size;
  int frames;
  struct Mask {
    const int64_t* frame;
    const bool* valid;
    const bool* periodic;

    __device__ bool operator[](int64_t i) const {
      return valid[i] && periodic[frame[i]];
    }
  } mask;
  const double* seed;
  const FrameMesh<double>* cells;

  __device__ int frame(int64_t i) const { return mask.frame[i]; }

  __device__ void displacement(int64_t i, double* du) const {
    if (seed) {
      const auto* transform = cells[frame(i)].gradient_to_force;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        du[d] = seed[3 * i] * transform[d] +
                seed[3 * i + 1] * transform[3 + d] +
                seed[3 * i + 2] * transform[6 + d];
      }
    }
  }
};

struct Grid {
  double2* v;
  double2* d;
};

__device__ double product(double2 a, double2 b) {
  return a.x * b.x + a.y * b.y;
}

struct Density {
  double2 v, d, projection[3];

  __device__ void load(const PackedPair& pair,
                       Grid grid,
                       const double* k,
                       const double* dk) {
    v = pair.density(grid.v, k, projection);
    if (grid.d) {
      d = pair.density(grid.d, k);
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        d.x += dk[a] * projection[a].x;
        d.y += dk[a] * projection[a].y;
      }
    }
  }
};

// The bilinear form on one conjugate pair is G P, where
// P = 2 Re(conj(rho_x) rho_primal), G = scale Khat(|k|^2).
// Its negative strain derivative is G P I + k (x) d(G P)/dk.
__device__ void add_stress(const Mode& mode,
                           const Density& x,
                           const Density& primal,
                           double power,
                           double* stress) {
#pragma unroll
  for (int b = 0; b < 3; ++b) {
    const double dp = 2.0 * (product(x.projection[b], primal.v) +
                             product(x.v, primal.projection[b]));
    const double gradient =
        2.0 * power * mode.slope * mode.k[b] + mode.influence * dp;
    stress[4 * b] += mode.influence * power;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      stress[3 * a + b] += mode.k[a] * gradient;
    }
  }
}

template <bool Tangent>
__global__ void propagate(Spectrum spec,
                          const Mode* geometry,
                          const double2* metric,
                          int modes,
                          Grid x,
                          Grid primal,
                          bool forces,
                          double* virial) {
  __shared__ KernelTerms<double> terms;
  if (metric && primal.v) {
    spec.load(terms);
  }
  const int f = blockIdx.x;
  double stress[9] = {};
  for (int64_t i = int64_t{blockIdx.y} * blockDim.x + threadIdx.x; i < modes;
       i += int64_t{gridDim.y} * blockDim.x) {
    const int64_t j = int64_t{f} * modes + i;
    const auto& mode = geometry[j];
    if (mode.index < 0) {
      continue;
    }
    const PackedPair pair(mode, gridDim.x, f);
    double dk[3] = {}, trace = 0.0, du = 0.0;
    if constexpr (Tangent) {
      trace = spec.strain(f, mode.k, dk);
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        du += 2.0 * mode.k[a] * dk[a];
      }
    }
    Density lhs{};
    lhs.load(pair, x, mode.k, dk);
    if (primal.v) {
      Density rhs{};
      rhs.load(pair, primal, mode.k, dk);
      const double power = 2.0 * product(lhs.v, rhs.v);
      if (virial) {
        add_stress(mode, lhs, rhs, power, stress);
      }
      if (metric && metric[j].y != 0.0) {
        const auto [u, scale] = metric[j];
        const double d_power =
            2.0 * (product(lhs.d, rhs.v) + product(lhs.v, rhs.d));
        spec.add_weight_grad<Tangent>(terms, u, scale, power, trace, du,
                                      d_power);
      }
      if (forces) {
        pair.potential(primal.v, mode.k,
                       {mode.influence * rhs.v.x, mode.influence * rhs.v.y});
      }
    }
    const double2 v = {mode.influence * lhs.v.x, mode.influence * lhs.v.y};
    pair.potential(x.v, mode.k, v);
    if constexpr (Tangent) {
      const double dg = trace * mode.influence + du * mode.slope;
      const double2 dv = {mode.influence * lhs.d.x + dg * lhs.v.x,
                          mode.influence * lhs.d.y + dg * lhs.v.y};
      pair.potential(x.d, mode.k, dv, dk, v);
    }
  }
  if (virial) {
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      const auto sum = warp_sum(stress[j]);
      if (threadIdx.x % kWarp == 0) {
        atomicAdd(virial + 9LL * f + j, sum);
      }
    }
  }
}

__global__ void response(MeshRows nodes,
                         Spectrum spec,
                         const double2* contact,
                         JetView<double> x,
                         JetView<double> primal,
                         JetView<double> y,
                         const Sample* samples,
                         const Sample* other,
                         double* force) {
  const double2 diagonal = contact ? *contact : spec.contact();
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < nodes.size; i += int64_t{gridDim.x} * blockDim.x) {
    const bool active = nodes.mask[i];
    double du[3] = {}, slope[3] = {};
    if (active && y.d && samples) {
      nodes.displacement(i, du);
    }
    double charge = 0.0, dipole = 0.0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t j = 4 * i + c;
      if (!active) {
        y.v[j] = 0.0;
        if (y.d) {
          y.d[j] = 0.0;
        }
        continue;
      }
      const double self = c ? diagonal.y : diagonal.x;
      const double field = samples ? samples[j].value : contact ? y.v[j] : 0.0;
      y.v[j] = field - self * x.v[j];
      if (y.d) {
        double tangent = contact ? y.d[j] : 0.0;
        if (samples) {
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            tangent += du[d] * samples[j].slope[d];
          }
        }
        y.d[j] = tangent - self * x.d[j];
      }
      if (other) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          slope[d] +=
              primal.v[j] * samples[j].slope[d] + x.v[j] * other[j].slope[d];
        }
      }
      if (primal.v && spec.grad) {
        const double weight = y.d ? x.d[j] * primal.v[j] + x.v[j] * primal.d[j]
                                  : x.v[j] * primal.v[j];
        (c ? dipole : charge) -= weight;
      }
    }
    if (active && other) {
      const auto& cell = nodes.cells[nodes.frame(i)];
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const auto* row = cell.gradient_to_force + 3 * a;
        force[3 * i + a] +=
            slope[0] * row[0] + slope[1] * row[1] + slope[2] * row[2];
      }
    }
    if (active && primal.v) {
      spec.add_contact_grad(charge, dipole);
    }
  }
}

class MeshField final : public Field {
 public:
  explicit MeshField(const FieldBatch& batch)
      : batch_(batch),
        spec_(batch),
        nodes_{batch.mask.numel(),
               static_cast<int>(batch.volume.numel()),
               {batch.frame.data_ptr<int64_t>(), batch.mask.data_ptr<bool>(),
                batch.periodic.data_ptr<bool>()},
               output_data(batch.force_seed),
               nullptr} {
    const auto [nx, ny, nz] = batch.mesh;
    // A two-point axis has only zero and Nyquist. When all three axes
    // have this length the periodic mask still selects the self terms.
    if (nodes_.size == 0 || int64_t{nx} + ny + nz <= 6) {
      return;
    }
    const MeshShape shape{{nx, ny, nz}, 0};
    // Two axis lengths fit in int64_t. Bound the third factor before
    // forming the point count used by the 32-bit mode indices.
    constexpr int limit = std::numeric_limits<int>::max();
    TORCH_CHECK(int64_t{nx} * ny <= limit / nz,
                "PME: the shared mesh exceeds 2^31 - 1 points");
    TORCH_CHECK(nodes_.frames <= limit / 2,
                "PME: two channels per frame exceed the FFT batch limit");
    const auto stream = batch.stream;
    plans_ = mesh_plans(shape, 2 * nodes_.frames, batch.order,
                        stream_capture(stream), stream, CUFFT_Z2Z);
    entries_ = 2LL * nodes_.frames * mesh_points(shape);
    modes_ = nx * ny * (nz / 2 + 1);
    const int64_t count = int64_t{nodes_.frames} * modes_;
    const auto bytes = dispatch_order_value(batch.order, [](auto order) {
      return sizeof(AxisStencil<decltype(order)::value, double>);
    });
    const auto cells_at = workspace_.reserve<FrameMesh<double>>(nodes_.frames);
    const auto stencil_at =
        workspace_.reserve<uint8_t>(3 * nodes_.size * bytes);
    const auto geometry_at = workspace_.reserve<Mode>(count);
    const auto metric_at = workspace_.reserve<double2>(spec_.grad ? count : 0);
    const auto contact_at = workspace_.reserve<double2>(1);
    workspace_.allocate(batch.coord.device());
    auto* cells = workspace_.at<FrameMesh<double>>(cells_at);
    nodes_.cells = cells;
    stencils_ = workspace_.at<uint8_t>(stencil_at);
    geometry_ = workspace_.at<Mode>(geometry_at);
    metric_ = spec_.grad ? workspace_.at<double2>(metric_at) : nullptr;
    contact_ = workspace_.at<double2>(contact_at);
    const FrequencyPartition partition{0, 0, shape};
    store_frame_mesh<<<nodes_.frames, kGeometryThreads, 0, stream>>>(
        shape, batch.box.data_ptr<double>(), 1.0, cells,
        batch.volume.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    prepare_modes<<<dim3(nodes_.frames, blocks_for(modes_)), kThreads, 0,
                    stream>>>(cells, modes_, batch.kernel, spec_.coefficient,
                              spec_.gaussians, output_data(plans_->factor),
                              partition, geometry_, contact_, metric_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto launch = float64_launch(3 * nodes_.size);
    dispatch_order(batch.order, [&](auto order) {
      using Stencil = AxisStencil<decltype(order)::value, double>;
      prepare_stencils<<<launch.blocks, launch.threads, 0, stream>>>(
          nodes_, output_data(batch.coord), cells, partition,
          static_cast<Stencil*>(stencils_));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  Jet apply(const Jet& x, const Jet* primal) override {
    const bool tangent = x.d.defined();
    auto y = empty_like(x);
    if (nodes_.size == 0) {
      return y;
    }
    const JetView<double> lhs(x), rhs(primal), out(y);
    const auto stream = batch_.stream;
    auto* force = primal ? output_data(batch_.force) : nullptr;
    auto* virial = primal ? output_data(batch_.virial) : nullptr;
    Workspace scratch;
    Sample* samples = nullptr;
    Sample* other = nullptr;
    if (plans_) {
      // The primal needs a forward transform for the bilinear derivatives.
      // Only coordinate forces also need its inverse and interpolation.
      const bool bilinear = primal && (force || virial || spec_.grad);
      const bool mixed = primal && tangent && spec_.grad;
      const bool slopes = force || (tangent && nodes_.seed);
      const int64_t count = entries_ * (1 + tangent + bilinear + mixed);
      const auto grid_at = scratch.reserve<double2>(count);
      const auto work_at = scratch.reserve<uint8_t>(plans_->work_bytes);
      const auto sample_at =
          scratch.reserve<Sample>(slopes ? 4 * nodes_.size : 0);
      const auto other_at =
          scratch.reserve<Sample>(force ? 4 * nodes_.size : 0);
      scratch.allocate(x.v.device());
      auto* grid = scratch.at<double2>(grid_at);
      auto* work = scratch.at<uint8_t>(work_at);
      samples = slopes ? scratch.at<Sample>(sample_at) : nullptr;
      other = force ? scratch.at<Sample>(other_at) : nullptr;
      const Grid a{grid, tangent ? grid + entries_ : nullptr};
      const Grid b{bilinear ? grid + entries_ * (1 + tangent) : nullptr,
                   mixed ? grid + entries_ * 3 : nullptr};
      C10_CUDA_CHECK(cudaMemsetAsync(grid, 0, count * sizeof(double2), stream));
      spread_grid(lhs, a, work);
      if (bilinear) {
        spread_grid(rhs, b, work);
      }
      const dim3 blocks(nodes_.frames, blocks_for(modes_));
      if (tangent) {
        propagate<true><<<blocks, kThreads, 0, stream>>>(
            spec_, geometry_, metric_, modes_, a, b, force != nullptr, virial);
      } else {
        propagate<false><<<blocks, kThreads, 0, stream>>>(
            spec_, geometry_, metric_, modes_, a, b, force != nullptr, virial);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      sample_grid(a.v, work, out.v, samples);
      if (tangent) {
        sample_grid(a.d, work, out.d, nullptr);
      }
      if (force) {
        sample_grid(b.v, work, nullptr, other);
      }
    }
    response<<<blocks_for(nodes_.size), kThreads, 0, stream>>>(
        nodes_, spec_, contact_, lhs, rhs, out, samples, other, force);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }

 private:
  void spread_grid(JetView<double> x, Grid grid, void* work) const {
    const int blocks = stencil_blocks_for(nodes_.size);
    const auto stream = batch_.stream;
    dispatch_order(batch_.order, [&](auto order) {
      constexpr int Order = decltype(order)::value;
      const auto* stencil =
          static_cast<const AxisStencil<Order, double>*>(stencils_);
      auto* values = reinterpret_cast<double*>(grid.v);
      if (grid.d) {
        transfer<Order, Transfer::SpreadTangent>
            <<<blocks, kStencilWarps * kWarp, 0, stream>>>(
                nodes_, stencil, x.v, values, nullptr, nullptr, x.d,
                reinterpret_cast<double*>(grid.d));
      } else {
        transfer<Order, Transfer::Spread>
            <<<blocks, kStencilWarps * kWarp, 0, stream>>>(
                nodes_, stencil, x.v, values, nullptr, nullptr);
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    plans_->complex_transform(stream, work, grid.v, CUFFT_FORWARD, nullptr);
    if (grid.d) {
      plans_->complex_transform(stream, work, grid.d, CUFFT_FORWARD, nullptr);
    }
  }

  void sample_grid(double2* grid,
                   void* work,
                   double* field,
                   Sample* samples) const {
    const int blocks = stencil_blocks_for(nodes_.size);
    const auto stream = batch_.stream;
    plans_->complex_transform(stream, work, grid, CUFFT_INVERSE, nullptr);
    dispatch_order(batch_.order, [&](auto order) {
      constexpr int Order = decltype(order)::value;
      const auto* stencil =
          static_cast<const AxisStencil<Order, double>*>(stencils_);
      auto* values = reinterpret_cast<double*>(grid);
      if (samples) {
        transfer<Order, Transfer::Slopes>
            <<<blocks, kStencilWarps * kWarp, 0, stream>>>(
                nodes_, stencil, nullptr, values, nullptr, samples);
      } else {
        transfer<Order, Transfer::Field>
            <<<blocks, kStencilWarps * kWarp, 0, stream>>>(
                nodes_, stencil, nullptr, values, field, nullptr);
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const FieldBatch& batch_;
  const Spectrum spec_;
  MeshRows nodes_;
  std::shared_ptr<MeshPlans> plans_;
  Workspace workspace_;
  int64_t entries_ = 0;
  int modes_ = 0;
  void* stencils_ = nullptr;
  Mode* geometry_ = nullptr;
  double2* metric_ = nullptr;
  double2* contact_ = nullptr;
};

}  // namespace

std::unique_ptr<Field> mesh_field(const FieldBatch& batch) {
  return std::make_unique<MeshField>(batch);
}

}  // namespace deepmd::long_range::training
