// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Smooth particle-mesh Ewald operator for Cartesian charges and dipoles.
// The rows of every cell share one FFT shape. The negative FFT phase gives
// rho = Q - i k.P, either by projecting one axis at a time in the
// reciprocal basis or by unpacking two full complex transforms.
// Its adjoint sends the potential V to (V, i k V). Both the assignment and
// interpolation of each source use the same fractional B-spline stencil.
//
// Stencils, modes and transform plans belong to the geometry. A saved
// left operand carries the local interpolants with their slopes and,
// for strain derivatives, one complex density per mode. The bilinear
// form then needs only the transform pair of its right operand.

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "long_range/gpu/nv/domain_exchange.h"
#include "long_range/gpu/nv/multipole.cuh"
#include "multipole_fft.cuh"

namespace deepmd::long_range {
namespace {

using namespace pme;

__global__ void phases(FrequencyPartition partition,
                       int points,
                       double2* phase) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < points;
       i += gridDim.x * blockDim.x) {
    const auto* n = partition.grid.n;
    const int row = i / n[2];
    const double angle = double(partition.bit(0) * (row / n[1])) / n[0] +
                         double(partition.bit(1) * (row % n[1])) / n[1] +
                         double(partition.bit(2) * (i % n[2])) / n[2];
    double s, c;
    sincospi(angle, &s, &c);
    phase[i] = {c, s};
  }
}

template <bool Stress>
__global__ void propagate(const Mode* geometry,
                          int modes,
                          double2* spectrum,
                          double2* density,
                          const double2* left,
                          double* slices) {
  double virial[9] = {};
  const int64_t offset = int64_t{blockIdx.x} * modes;
  for (int64_t i = int64_t{blockIdx.y} * blockDim.x + threadIdx.x; i < modes;
       i += int64_t{gridDim.y} * blockDim.x) {
    const auto& mode = geometry[offset + i];
    if (mode.index < 0) {
      continue;
    }
    const PackedPair pair(mode, gridDim.x, blockIdx.x);
    const double2 rho = pair.density(spectrum, mode.k);
    if (density) {
      density[offset + i] = rho;
    }
    if constexpr (Stress) {
      spectral::add_stress(mode, rho, left, offset + i, virial);
    }
    const double2 v = {mode.influence * rho.x, mode.influence * rho.y};
    pair.potential(spectrum, mode.k, v);
  }
  if constexpr (Stress) {
    write_slice_sum(virial, slices);
  }
}

// The spread packs q + i D_z and D_x + i D_y. The adjoint transforms
// the interpolated dipole values and all three fractional slopes back
// to Cartesian components before either geometry term is evaluated.
__global__ void project_moments(MultipoleRows rows,
                                const FrameMesh<double>* frames,
                                const double* source,
                                double* projected) {
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < rows.size; i += int64_t{blockDim.x} * gridDim.x) {
    if (!rows.mask[i]) {
      continue;
    }
    const auto* r = frames[rows.frame(i)].reciprocal;
    const auto* p = source + 4 * i;
    auto* out = projected + 4 * i;
    out[0] = p[0];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      out[1 + (j + 1) % 3] = p[1] * r[j] + p[2] * r[3 + j] + p[3] * r[6 + j];
    }
  }
}

__device__ void restore_vector(const double* r,
                               double& z,
                               double& x,
                               double& y) {
  const double a = r[0] * x + r[1] * y + r[2] * z;
  const double b = r[3] * x + r[4] * y + r[5] * z;
  const double c = r[6] * x + r[7] * y + r[8] * z;
  z = a;
  x = b;
  y = c;
}

__global__ void restore_fields(MultipoleRows rows,
                               const FrameMesh<double>* frames,
                               double* field,
                               Sample* samples) {
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < rows.size; i += int64_t{blockDim.x} * gridDim.x) {
    if (!rows.mask[i]) {
      continue;
    }
    const auto* r = frames[rows.frame(i)].reciprocal;
    if (samples) {
      auto* p = samples + 4 * i;
      restore_vector(r, p[1].value, p[2].value, p[3].value);
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        restore_vector(r, p[1].slope[d], p[2].slope[d], p[3].slope[d]);
      }
    } else {
      auto* p = field + 4 * i;
      restore_vector(r, p[1], p[2], p[3]);
    }
  }
}

// At fixed Cartesian dipoles k transforms as k (I - strain). The two
// projections in L^T A X give (A_mesh X)_p (x) L_p + (A_mesh L)_p (x) X_p,
// using the interpolants before the strain-independent contact subtraction.
// For X^T A X / 2 the identical sides combine into one.
template <bool Stress>
__global__ void node_response(MultipoleRows nodes,
                              const FrameMesh<double>* frames,
                              const double2* contact,
                              const Sample* samples,
                              const Sample* saved,
                              const double* source,
                              const double* left,
                              double* field,
                              double* force,
                              double* slices) {
  double projection[9] = {};
  const auto rows = nodes.slice();
  for (int64_t i = rows.begin + threadIdx.x; i < rows.end; i += kFrameThreads) {
    const int64_t base = 4 * i;
    if (!nodes.mask[i]) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        field[base + c] = 0.0;
      }
      if (force) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          force[3 * i + a] = 0.0;
        }
      }
      continue;
    }
    double gradient[3] = {};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t j = base + c;
      const double value = samples ? samples[j].value : field[j];
      const double diagonal = contact ? (c == 0 ? contact->x : contact->y) : 0.;
      field[j] = value - diagonal * source[j];
      if (force) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          gradient[d] += (left ? left : source)[j] * samples[j].slope[d];
          if (saved) {
            gradient[d] += source[j] * saved[j].slope[d];
          }
          if constexpr (Stress) {
            if (c > 0) {
              const int64_t k = base + 1 + d;
              auto& entry = projection[3 * (c - 1) + d];
              entry += value * (left ? left : source)[k];
              if (saved) {
                entry += saved[j].value * source[k];
              }
            }
          }
        }
      }
    }
    if (force) {
      const auto& frame = frames[blockIdx.x];
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const auto* row = frame.gradient_to_force + 3 * a;
        force[3 * i + a] =
            gradient[0] * row[0] + gradient[1] * row[1] + gradient[2] * row[2];
      }
    }
  }
  if constexpr (Stress) {
    write_slice_sum(projection, slices);
  }
}

__global__ void node_energy(MultipoleRows owners,
                            const double* source,
                            const double* left,
                            const double* field,
                            double* energy) {
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < owners.size; i += int64_t{gridDim.x} * blockDim.x) {
    double sum = 0.0;
    if (owners.mask[i]) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const auto j = 4 * i + c;
        sum += (left ? left : source)[j] * field[j];
      }
    }
    energy[i] = left ? sum : 0.5 * sum;
  }
}

// Force moments use owner forces after any frequency partition has been
// reduced. Masked coordinates need not be finite.
__global__ void force_moments(MultipoleRows nodes,
                              const double* coord,
                              const double* force,
                              double* sums) {
  const auto rows = nodes.slice();
  double values[10] = {};
  for (int64_t i = rows.begin + threadIdx.x; i < rows.end; i += kFrameThreads) {
    if (nodes.mask[i]) {
      values[9] += 1.0;
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        values[j] += force[3 * i + j / 3] * coord[3 * i + j % 3];
      }
    }
  }
  write_slice_sum(values, sums);
}

// In a decomposed frame each owner receives the same share of the
// remainder W - sum_i F_i (x) r_i. The frame output on a rank is its
// own force moment plus the remainder of its valid owners.
__global__ void frame_response(const double* modes,
                               const double* moments,
                               const double* local,
                               double* projection,
                               double* virial) {
  const int f = blockIdx.x;
  const int j = threadIdx.x;
  const auto i = 9LL * f + j;
  const double total = modes[i] + projection[i];
  if (moments) {
    const double count = moments[10LL * f + 9];
    const double remainder = total - moments[10LL * f + j];
    projection[i] = count ? remainder / count : 0.0;
  }
  virial[i] =
      local ? local[10LL * f + j] + local[10LL * f + 9] * projection[i] : total;
}

__global__ void atomic_virial(MultipoleRows nodes,
                              const double* coord,
                              const double* force,
                              const double* share,
                              double* virial) {
  for (int64_t index = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       index < 9 * nodes.size; index += int64_t{gridDim.x} * blockDim.x) {
    const auto node = index / 9;
    if (!nodes.mask[node]) {
      virial[index] = 0.0;
      continue;
    }
    const int j = index % 9;
    virial[index] = force[3 * node + j / 3] * coord[3 * node + j % 3] +
                    share[9LL * nodes.frame(node) + j];
  }
}

// mesh_dims_of_cells sizes each axis for the longest corresponding lattice
// vector of the batch. The per-axis rounding to an FFT length is monotone.
MeshShape shared_mesh(const MultipoleSystem& sys) {
  MeshShape shape{};
  const auto* cells = sys.box.data_ptr<double>();
  for (int64_t f = 0; f < sys.frames; ++f) {
    const auto frame = frame_mesh_size(cells + 9 * f, sys.spacing);
    for (int d = 0; d < 3; ++d) {
      shape.n[d] = std::max(shape.n[d], frame.n[d]);
    }
  }
  TORCH_CHECK(mesh_points(shape) < std::numeric_limits<int>::max(),
              "PME: the shared mesh exceeds 2^31 points");
  return shape;
}

FrequencyPartition partition_mesh(const MeshShape& mesh,
                                  const MultipoleSystem& sys) {
  // The exchange volume depends on the number of sources, while each
  // local transform shrinks with the number of frequency classes.
  const bool parallel =
      (sys.domains == 2 || sys.domains == 4 || sys.domains == 8) &&
      mesh_points(mesh) >= 262144 && mesh_points(mesh) / 32 >= sys.partners;
  const int axes = parallel ? sys.domains - 1 : 0;
  return {axes, sys.rank & axes, mesh.subgrid(axes)};
}

// The transpose of the source gather delivers exactly the local rows.
// Summing the frequency classes in rank order also supports uneven domains.
__global__ void sum_partitions(int64_t count,
                               int domains,
                               const double* incoming,
                               double* total) {
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
       i += int64_t{blockDim.x} * gridDim.x) {
    double sum = 0;
    for (int j = 0; j < domains; ++j) {
      sum += incoming[j * count + i];
    }
    total[i] = sum;
  }
}

class MultipoleMesh final : public MultipoleOperator {
 public:
  explicit MultipoleMesh(std::shared_ptr<const MultipoleSystem> system)
      : MultipoleOperator(std::move(system)),
        nodes_(*system_, system_->mask),
        partners_(*system_, system_->partner_mask),
        shape_(shared_mesh(*system_)),
        partition_(partition_mesh(shape_, *system_)),
        points_(static_cast<int>(mesh_points(partition_.grid))),
        modes_(partition_.grid.n[0] * partition_.grid.n[1] *
               (partition_.grid.n[2] / 2 + 1)),
        grid_size_(4 * system_->frames * points_),
        mode_count_(system_->frames * modes_),
        spectral_grid_(partition_, nodes_.frames, modes_),
        receivers_(partition_.axes ? partners_ : nodes_),
        node_slices_(
            frame_slices(receivers_.size, nodes_.frames, kFrameThreads)) {
    const auto& sys = *system_;
    const auto stream = sys.stream;
    const auto capture = stream_capture(stream);
    const bool pinned = sys.box.is_pinned();
    TORCH_CHECK(capture.status == cudaStreamCaptureStatusNone || pinned,
                "PME: CUDA graph capture requires a pinned CPU box");
    plans_ = mesh_plans(shape_, 2 * nodes_.frames, sys.order, capture, stream,
                        CUFFT_Z2Z, partition_.axes);

    // On small local transforms the two basis changes cost more than
    // the butterflies and memory passes eliminated by projection.
    projected_ = plans_->factored && points_ >= 131072;
    mode_slices_ = projected_ ? spectral::slice_count(spectral_grid_)
                              : influence_blocks(partition_.grid);

    // === Step 1. Per-geometry storage ===
    const auto stencil_bytes = dispatch_order_value(sys.order, [](auto order) {
      using Stencil = AxisStencil<decltype(order)::value, double>;
      return sizeof(Stencil);
    });
    const auto cells_at =
        workspace_.reserve<double>(pinned ? 0 : 9 * sys.frames);
    const auto frames_at = workspace_.reserve<FrameMesh<double>>(sys.frames);
    const auto stencil_at =
        workspace_.reserve<uint8_t>(3 * sys.partners * stencil_bytes);
    const auto geometry_at = workspace_.reserve<Mode>(mode_count_);
    const auto contact_at = workspace_.reserve<double2>(1);
    const auto phase_at =
        workspace_.reserve<double2>(partition_.parity ? points_ : 0);
    workspace_.allocate(sys.coord.device());
    frames_ = workspace_.at<FrameMesh<double>>(frames_at);
    stencils_ = workspace_.at<uint8_t>(stencil_at);
    geometry_ = workspace_.at<Mode>(geometry_at);
    contact_ = workspace_.at<double2>(contact_at);
    if (partition_.parity) {
      phase_ = workspace_.at<double2>(phase_at);
      phases<<<blocks_for(points_), kThreads, 0, stream>>>(partition_, points_,
                                                           phase_);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // === Step 2. Geometry shared by every application ===
    const double* cells = device_cells(
        sys.box, pinned ? nullptr : workspace_.at<double>(cells_at));
    store_frame_mesh<<<nodes_.frames, kGeometryThreads, 0, stream>>>(
        shape_, cells, 1.0, frames_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int gaussians = sys.kernel == kSog ? sys.coefficient.numel() / 2 : 0;
    prepare_modes<<<dim3(nodes_.frames, blocks_for(modes_)), kThreads, 0,
                    stream>>>(frames_, modes_, sys.kernel,
                              sys.coefficient.data_ptr<double>(), gaussians,
                              plans_->factor.data_ptr<double>(), partition_,
                              geometry_, contact_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto launch = float64_launch(3 * sys.partners);
    dispatch_order(sys.order, [&](auto order) {
      using Stencil = AxisStencil<decltype(order)::value, double>;
      prepare_stencils<<<launch.blocks, launch.threads, 0, stream>>>(
          partners_, sys.partner_coord.data_ptr<double>(), frames_, partition_,
          static_cast<Stencil*>(stencils_));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

 private:
  void solve(const at::Tensor& source,
             const State* left,
             State* save,
             FieldResponse& output) override {
    const auto& sys = *system_;
    const auto stream = sys.stream;
    const auto& terms = output.terms;
    const bool split = partition_.axes != 0;
    const bool forces = terms.force.defined();
    const bool stress = terms.frame_virial.defined();
    const bool moments =
        stress && (sys.distributed() || terms.atom_virial.defined());
    const bool emit =
        output.derivative.defined() || terms.atom_energy.defined();
    const auto all = sys.gather(source);
    if (save && split) {
      save->partners = all;
    }

    // === Step 1. Retained left operand and transient solve storage ===
    Sample* samples = nullptr;
    double2* density = nullptr;
    if (save && LocalNodeExtent::forces(sys.work())) {
      save->samples = at::empty({4 * receivers_.size, 4}, source.options());
      samples = reinterpret_cast<Sample*>(output_data(save->samples));
      if (LocalNodeExtent::stress(sys.work())) {
        save->density = at::empty({mode_count_, 2}, source.options());
        density = reinterpret_cast<double2*>(output_data(save->density));
      }
    }
    // A captured grid has a fixed address. Keep its extent independent
    // of the derivative requests that vary between field applications.
    Workspace transform, scratch;
    // The grid is dead while a partition collects its fields and forces.
    const auto incoming = split ? 4 * sys.owners * sys.domains : 0;
    const auto grid_at =
        transform.reserve<double>(std::max(grid_size_, incoming));
    // The projected source needs four doubles per sender. It shares no
    // storage with the mesh, which the spread updates with atomic adds.
    const auto work_at = transform.reserve<uint8_t>(
        projected_ ? 4 * sys.partners * sizeof(double) : plans_->work_bytes);
    const auto sample_at =
        scratch.reserve<Sample>(forces ? 4 * receivers_.size : 0);
    const auto field_at = scratch.reserve<double>(
        emit && !output.derivative.defined() ? 4 * sys.owners : 0);
    const auto partial_at = scratch.reserve<double>(
        split && emit ? (forces ? 7 : 4) * sys.partners : 0);
    const auto slices_at = scratch.reserve<double>(
        stress ? sys.frames * std::max(10 * node_slices_, 9 * mode_slices_)
               : 0);
    const int width =
        18 + (moments ? 10 : 0) + (stress && sys.distributed() ? 10 : 0);
    const auto totals_at =
        scratch.reserve<double>(stress ? width * sys.frames : 0);
    transform.allocate(sys.coord.device(), sys.storage);
    scratch.allocate(sys.coord.device());
    auto* grid = transform.at<double>(grid_at);
    auto* work = transform.at<uint8_t>(work_at);
    if (forces) {
      samples = scratch.at<Sample>(sample_at);
    }
    auto* result = output.derivative.defined() ? output_data(output.derivative)
                                               : scratch.at<double>(field_at);
    auto* field = split ? scratch.at<double>(partial_at) : result;
    auto* force =
        split && forces ? field + 4 * sys.partners : output_data(terms.force);
    auto* slices = stress ? scratch.at<double>(slices_at) : nullptr;
    auto* totals = stress ? scratch.at<double>(totals_at) : nullptr;
    auto* moment = moments ? totals + 9 * sys.frames : nullptr;
    auto* virial = stress ? totals + (moments ? 19 : 9) * sys.frames : nullptr;

    // === Step 2. Spread, propagate and interpolate ===
    const auto* spread_source = all.data_ptr<double>();
    if (projected_) {
      auto* projected = reinterpret_cast<double*>(work);
      project_moments<<<blocks_for(sys.partners), kThreads, 0, stream>>>(
          partners_, frames_, spread_source, projected);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      spread_source = projected;
    }
    C10_CUDA_CHECK(
        cudaMemsetAsync(grid, 0, sizeof(double) * grid_size_, stream));
    dispatch_order(sys.order, [&](auto order) {
      using Stencil = AxisStencil<decltype(order)::value, double>;
      transfer<decltype(order)::value, Transfer::Spread>
          <<<stencil_blocks_for(sys.partners), kStencilWarps * kWarp, 0,
             stream>>>(partners_, static_cast<Stencil*>(stencils_),
                       spread_source, grid, nullptr, nullptr);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto* spectrum = reinterpret_cast<double2*>(grid);
    const auto* other = left && stress ? output_data(left->density) : nullptr;
    const auto* lhs_density = reinterpret_cast<const double2*>(other);
    if (projected_) {
      if (stress) {
        spectral::solve<true>(spectral_grid_, spectrum, phase_, geometry_,
                              nullptr, lhs_density, slices, stream);
      } else {
        spectral::solve<false>(spectral_grid_, spectrum, phase_, geometry_,
                               density, nullptr, nullptr, stream);
      }
    } else {
      plans_->complex_transform(stream, work, spectrum, CUFFT_FORWARD, phase_);
      if (stress) {
        propagate<true>
            <<<dim3(sys.frames, mode_slices_), kFrameThreads, 0, stream>>>(
                geometry_, modes_, spectrum, nullptr, lhs_density, slices);
      } else {
        propagate<false>
            <<<dim3(sys.frames, blocks_for(modes_)), kThreads, 0, stream>>>(
                geometry_, modes_, spectrum, density, nullptr, nullptr);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      plans_->complex_transform(stream, work, spectrum, CUFFT_INVERSE, phase_);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (stress) {
      if (projected_) {
        spectral::collect_stress<<<dim3(sys.frames, 9), kWarp, 0, stream>>>(
            slices, mode_slices_, virial);
      } else {
        collect_slices<9>
            <<<sys.frames, kWarp, 0, stream>>>(slices, mode_slices_, virial);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    const int blocks = stencil_blocks_for(receivers_.size);
    dispatch_order(sys.order, [&](auto order) {
      using Stencil = AxisStencil<decltype(order)::value, double>;
      const auto* local =
          static_cast<Stencil*>(stencils_) + (split ? 0 : 3 * sys.first);
      if (samples) {
        transfer<decltype(order)::value, Transfer::Slopes>
            <<<blocks, kStencilWarps * kWarp, 0, stream>>>(
                receivers_, local, nullptr, grid, nullptr, samples);
      } else {
        transfer<decltype(order)::value, Transfer::Field>
            <<<blocks, kStencilWarps * kWarp, 0, stream>>>(
                receivers_, local, nullptr, grid, field, nullptr);
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (projected_) {
      restore_fields<<<blocks_for(receivers_.size), kThreads, 0, stream>>>(
          receivers_, frames_, field, samples);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (!emit) {
      return;
    }

    // === Step 3. Explicit response at fixed Cartesian moments ===
    const double* lhs = left && forces
                            ? output_data(split ? left->partners : left->local)
                            : nullptr;
    const auto* saved = left && forces ? output_data(left->samples) : nullptr;
    const auto* rhs = (split ? all : source).data_ptr<double>();
    const auto* contact = sys.rank == 0 || !split ? contact_ : nullptr;
    const dim3 node_grid(sys.frames, node_slices_);
    if (stress) {
      node_response<true><<<node_grid, kFrameThreads, 0, stream>>>(
          receivers_, frames_, contact, samples,
          reinterpret_cast<const Sample*>(saved), rhs, lhs, field, force,
          slices);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      collect_slices<9>
          <<<sys.frames, kWarp, 0, stream>>>(slices, node_slices_, totals);
    } else {
      node_response<false><<<node_grid, kFrameThreads, 0, stream>>>(
          receivers_, frames_, contact, samples,
          reinterpret_cast<const Sample*>(saved), rhs, lhs, field, force,
          nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (split) {
      reduce_rows(4, field, grid, result);
      if (forces) {
        reduce_rows(3, force, grid, output_data(terms.force));
      }
    }
    if (terms.atom_energy.defined()) {
      node_energy<<<blocks_for(sys.owners), kThreads, 0, stream>>>(
          nodes_, output_data(source),
          left ? output_data(left->local) : nullptr, result,
          output_data(terms.atom_energy));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (stress) {
      finish_virial(terms, slices, totals, moment, virial);
    }
  }

  void finish_virial(const InteractionTerms& terms,
                     double* slices,
                     double* totals,
                     double* moment,
                     double* modes) const {
    const auto& sys = *system_;
    const auto stream = sys.stream;
    const auto* coord = sys.coord.data_ptr<double>();
    const auto* force = output_data(terms.force);
    double* local = nullptr;
    if (moment) {
      const dim3 node_grid(sys.frames, node_slices_);
      force_moments<<<node_grid, kFrameThreads, 0, stream>>>(nodes_, coord,
                                                             force, slices);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      collect_slices<10>
          <<<sys.frames, kWarp, 0, stream>>>(slices, node_slices_, moment);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (sys.distributed()) {
      local = modes + 9 * sys.frames;
      C10_CUDA_CHECK(cudaMemcpyAsync(local, moment,
                                     10 * sys.frames * sizeof(double),
                                     cudaMemcpyDeviceToDevice, stream));
      // Replicated meshes have the entire mode contribution on each rank.
      // A split mesh contributes only the modes of its residue class.
      sys.sum(totals, (partition_.axes ? 28 : 19) * sys.frames);
    }
    frame_response<<<sys.frames, 9, 0, stream>>>(
        modes, moment, local, totals, output_data(terms.frame_virial));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (terms.atom_virial.defined()) {
      atomic_virial<<<blocks_for(9 * sys.owners), kThreads, 0, stream>>>(
          nodes_, coord, force, totals, output_data(terms.atom_virial));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  void reduce_rows(int width, double* values, double* grid, double* out) const {
    const auto& sys = *system_;
    const auto count = width * sys.owners;
    if (return_domain_rows(sys.communicator, values, grid, width)) {
      if (count) {
        sum_partitions<<<blocks_for(count), kThreads, 0, sys.stream>>>(
            count, sys.domains, grid, out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      return;
    }
    sys.sum(values, width * sys.partners);
    if (count) {
      C10_CUDA_CHECK(cudaMemcpyAsync(out, values + width * sys.first,
                                     count * sizeof(double),
                                     cudaMemcpyDeviceToDevice, sys.stream));
    }
  }

  const MultipoleRows nodes_, partners_;
  const MeshShape shape_;
  const FrequencyPartition partition_;
  const int points_, modes_;
  const int64_t grid_size_, mode_count_;
  const spectral::Grid spectral_grid_;
  bool projected_;
  int mode_slices_;
  const MultipoleRows receivers_;
  const int node_slices_;
  std::shared_ptr<MeshPlans> plans_;
  Workspace workspace_;
  FrameMesh<double>* frames_;
  void* stencils_;
  Mode* geometry_;
  double2* contact_;
  double2* phase_ = nullptr;
};

}  // namespace

std::unique_ptr<MultipoleOperator> make_multipole_mesh(
    std::shared_ptr<const MultipoleSystem> system) {
  return std::make_unique<MultipoleMesh>(std::move(system));
}

}  // namespace deepmd::long_range
