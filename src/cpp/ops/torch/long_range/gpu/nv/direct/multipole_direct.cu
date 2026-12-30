// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Direct charge and dipole interactions of open frames. Large single
// frames evaluate both ends of each pair of distinct tile groups in one
// warp. Smaller frames, batches and decomposed systems split each owner's
// partners into independent slices. The second pass reduces the partial
// sums in a fixed order. The slice count is bounded independently of N.

#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cstdint>
#include <memory>

#include "long_range/gpu/nv/multipole.cuh"
#include "multipole_direct.cuh"

namespace deepmd::long_range {
namespace {

// The four field components precede three forces and nine virials.
enum class Pass : int { Field = 4, Force = 7, Stress = 16 };

template <Pass pass>
constexpr int width() {
  return static_cast<int>(pass);
}

template <Pass pass, bool Bilinear, bool Symmetric>
__device__ __forceinline__ void interact(const Radial& h,
                                         const double* r,
                                         const Source* x,
                                         const Source* source,
                                         int64_t i,
                                         int64_t j,
                                         double* sums,
                                         double* reverse) {
  const Source right = source[j];
  const Projection<1> forward(right, h, r);
  forward.accumulate(right, h, r, sums[0], sums + 1);
  if constexpr (Symmetric) {
    const Source left = source[i];
    Projection<-1>(left, h, r).accumulate(left, h, r, reverse[0], reverse + 1);
  }

  if constexpr (pass != Pass::Field) {
    double gradient[3] = {};
    double radial = 0.0;
    derivative(x[i], right, h, r, forward, radial, gradient);
    if constexpr (Bilinear) {
      const auto other = x[j];
      derivative(source[i], other, h, r, Projection<1>(other, h, r), radial,
                 gradient);
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const double g = radial * r[a] + gradient[a];
      sums[4 + a] += g;
      if constexpr (Symmetric) {
        reverse[4 + a] -= g;
      }
      if constexpr (pass == Pass::Stress) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          sums[7 + 3 * a + b] += g * r[b];
          if constexpr (Symmetric) {
            reverse[7 + 3 * a + b] += g * r[b];
          }
        }
      }
    }
  }
}

struct Nodes {
  MultipoleRows owners, partners;
  int64_t first;
  const double* coord;
};

constexpr int kWarp = 32;
constexpr int kReductionWarps = 8;
constexpr int kMaxPairSlices = 128;

template <int Kernel, Pass pass, bool Bilinear>
struct Pairs {
  const double* coord;
  const Source *x, *source;
  const Gaussian* terms;
  double alpha;
  int gaussians;
  int64_t nodes;
  double* partial;

  template <bool Symmetric>
  __device__ __forceinline__ void add(int64_t i,
                                      int64_t j,
                                      double* sums,
                                      double* reverse) const {
    const double* owner = coord + 3 * i;
    const double* other = coord + 3 * j;
    const double r[3] = {owner[0] - other[0], owner[1] - other[1],
                         owner[2] - other[2]};
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const auto h = evaluate<Kernel>(r2, alpha, terms, gaussians);
    interact<pass, Bilinear, Symmetric>(h, r, x, source, i, j, sums, reverse);
  }

  template <bool Load = false>
  __device__ void transfer(int64_t row, int slice, double* values) const {
    if (row >= nodes) {
      return;
    }
    double* data = partial + int64_t{slice} * width<pass>() * nodes + row;
#pragma unroll
    for (int k = 0; k < width<pass>(); ++k) {
      if constexpr (Load) {
        values[k] = data[k * nodes];
      } else {
        data[k * nodes] = values[k];
      }
    }
  }

  __device__ void directed(const Nodes& layout) const {
    const int64_t row = int64_t{blockIdx.x} * kWarp + threadIdx.x;
    if (row >= nodes) {
      return;
    }
    double sums[width<pass>()] = {};
    const int64_t i = row + layout.first;
    const auto* offsets = layout.owners.offsets;
    const int frame = layout.owners.frame(row);
    if (layout.owners.mask[row] && frame >= 0) {
      const int64_t first = offsets ? offsets[frame] : 0;
      const int64_t stop = offsets ? offsets[frame + 1] : layout.partners.size;
      const int64_t count = stop - first;
      const int64_t start = first + count * blockIdx.y / gridDim.y;
      const int64_t end = first + count * (blockIdx.y + 1) / gridDim.y;
      for (int64_t j = start; j < end; ++j) {
        if (i != j && layout.partners.mask[j]) {
          add<false>(i, j, sums, nullptr);
        }
      }
    }
    transfer(row, blockIdx.y, sums);
  }

  // A block owns the two partial sums of one unordered pair of groups.
  // Tiles assigned to the same group are gridDim.x tiles apart. Within a
  // tile, the second sum rotates with its endpoint and returns to its home
  // lane after a full turn. On the diagonal only the first sum is needed.
  __device__ void symmetric(const bool* mask) const {
    const int64_t first = int64_t{blockIdx.x} * kWarp;
    const int64_t stride = int64_t{gridDim.x} * kWarp;
    const int lane = threadIdx.x;
    const bool off_diagonal = blockIdx.x != blockIdx.y;
    for (int64_t base = first; base < nodes; base += stride) {
      double sums[width<pass>()] = {};
      const int64_t i = base + lane;
      const bool valid = i < nodes && mask[i];
      for (int64_t tile = int64_t{blockIdx.y} * kWarp; tile < nodes;
           tile += stride) {
        double reverse[width<pass>()] = {};
        if (off_diagonal && base != first) {
          transfer<true>(tile + lane, blockIdx.x, reverse);
        }
#pragma unroll 1
        for (int k = 0; k < kWarp; ++k) {
          const int64_t j = tile + (lane + k) % kWarp;
          if (valid && j < nodes && i != j && mask[j]) {
            add<true>(i, j, sums, reverse);
          }
#pragma unroll
          for (int c = 0; c < width<pass>(); ++c) {
            reverse[c] =
                __shfl_sync(0xffffffff, reverse[c], (lane + 1) % kWarp);
          }
        }
        if (off_diagonal) {
          transfer(tile + lane, blockIdx.x, reverse);
        }
      }
      transfer(i, blockIdx.y, sums);
    }
  }
};

template <int Kernel, Pass pass, bool Bilinear, bool Symmetric>
__global__ void direct_pairs(Nodes nodes,
                             const double* coefficients,
                             int gaussians,
                             const Source* x,
                             const Source* source,
                             double* partial) {
  if constexpr (Symmetric) {
    if (blockIdx.x > blockIdx.y) {
      return;
    }
  }
  __shared__ Gaussian terms[Kernel == kSog ? kMaxGaussians : 1];
  const double alpha = stage_kernel<Kernel>(coefficients, gaussians, terms);
  const Pairs<Kernel, pass, Bilinear> pairs{
      nodes.coord,       x,      source, terms, alpha, gaussians,
      nodes.owners.size, partial};
  if constexpr (Symmetric) {
    pairs.symmetric(nodes.owners.mask);
  } else {
    pairs.directed(nodes);
  }
}

template <Pass pass>
__global__ void combine(double* partial, int64_t nodes, int slices) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const int64_t stride = width<pass>() * nodes;
  __shared__ double subtotal[kReductionWarps][kWarp];
  double value = 0.0;
  if (i < stride) {
    for (int s = threadIdx.y; s < slices; s += blockDim.y) {
      value += partial[s * stride + i];
    }
  }
  subtotal[threadIdx.y][threadIdx.x] = value;
  __syncthreads();
  if (i >= stride || threadIdx.y != 0) {
    return;
  }
#pragma unroll
  for (int warp = 1; warp < kReductionWarps; ++warp) {
    value += subtotal[warp][threadIdx.x];
  }
  partial[i] = value;
}

__global__ void direct_response(MultipoleRows nodes,
                                const double* sums,
                                const double* source,
                                const double* left,
                                double* field,
                                double* energy,
                                double* force,
                                double* atomic) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= nodes.size) {
    return;
  }
  double value = 0.0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const double v = sums[k * nodes.size + i];
    if (field) {
      field[4 * i + k] = v;
    }
    if (energy && nodes.mask[i]) {
      value += (left ? left : source)[4 * i + k] * v;
    }
  }
  if (energy) {
    energy[i] = left ? value : 0.5 * value;
  }
  if (force) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      force[3 * i + k] = -sums[(4 + k) * nodes.size + i];
    }
  }
  if (atomic) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      atomic[9 * i + k] = -0.5 * sums[(7 + k) * nodes.size + i];
    }
  }
}

__global__ void direct_virial(MultipoleRows nodes,
                              const double* sums,
                              double* slices) {
  const auto rows = nodes.slice();
  double values[9] = {};
  for (int64_t i = rows.begin + threadIdx.x; i < rows.end; i += kFrameThreads) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      values[k] -= 0.5 * sums[(7 + k) * nodes.size + i];
    }
  }
  write_slice_sum(values, slices);
}

class MultipoleDirect final : public MultipoleOperator {
 public:
  explicit MultipoleDirect(std::shared_ptr<const MultipoleSystem> system)
      : MultipoleOperator(std::move(system)),
        nodes_{{*system_, system_->mask},
               {*system_, system_->partner_mask},
               system_->first,
               system_->partner_coord.data_ptr<double>()} {
    const auto& sys = *system_;
    // A triangular launch needs enough groups to expose several warps
    // per multiprocessor. Below that threshold the directed launch exposes
    // more work by splitting the partner axis into finer slices. Bounding
    // the slice count keeps the storage linear in the number of nodes.
    const int64_t sms =
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t tiles = (sys.owners + kWarp - 1) / kWarp;
    symmetric_ = !sys.distributed() && sys.frames == 1 &&
                 tiles * (tiles + 1) / 2 >= 6 * sms;
    if (symmetric_) {
      const int64_t group = (tiles + kMaxPairSlices - 1) / kMaxPairSlices;
      slices_ = (tiles + group - 1) / group;
    } else {
      const int64_t limit =
          std::clamp<int64_t>(sys.partners, 1, kMaxPairSlices);
      const int64_t rows = std::max<int64_t>(sys.owners, 1);
      slices_ = std::clamp<int64_t>(16 * kWarp * sms / rows, 1, limit);
    }
  }

 private:
  void solve(const at::Tensor& source,
             const State* left,
             State* save,
             FieldResponse& output) override {
    const auto& sys = *system_;
    const auto all = sys.gather(source);
    if (save && sys.distributed()) {
      save->partners = all;
    }
    auto& terms = output.terms;
    // Preparing the left operand needs only its exchanged rows. The
    // direct kernel contracts both sides of the form in the same pass.
    if (!output.derivative.defined() && !terms.atom_energy.defined()) {
      return;
    }
    if (!sys.owners) {
      if (terms.frame_virial.defined()) {
        terms.frame_virial.zero_();
      }
      return;
    }
    const bool stress = terms.frame_virial.defined();
    const bool forces = terms.force.defined();
    const auto pass = stress   ? Pass::Stress
                      : forces ? Pass::Force
                               : Pass::Field;
    const int slices = stress ? frame_slices(sys.owners, sys.frames) : 0;
    Workspace work;
    const auto sums_at =
        work.reserve<double>(sys.owners * static_cast<int>(pass) * slices_);
    const auto virial_at = work.reserve<double>(9 * sys.frames * slices);
    work.allocate(sys.coord.device(), sys.storage);
    auto* sums = work.at<double>(sums_at);
    const auto* x = all.data_ptr<double>();
    const auto* y = left && forces
                        ? (sys.distributed() ? left->partners : left->local)
                              .data_ptr<double>()
                        : x;
    if (pass == Pass::Field) {
      launch<Pass::Field, false>(x, x, sums);
    } else if (pass == Pass::Stress) {
      left ? launch<Pass::Stress, true>(y, x, sums)
           : launch<Pass::Stress, false>(x, x, sums);
    } else {
      left ? launch<Pass::Force, true>(y, x, sums)
           : launch<Pass::Force, false>(x, x, sums);
    }
    const auto blocks = (sys.owners + kFrameThreads - 1) / kFrameThreads;
    direct_response<<<blocks, kFrameThreads, 0, sys.stream>>>(
        nodes_.owners, sums, source.data_ptr<double>(),
        left ? left->local.data_ptr<double>() : nullptr,
        output_data(output.derivative), output_data(terms.atom_energy),
        output_data(terms.force), output_data(terms.atom_virial));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (stress) {
      auto* partial = work.at<double>(virial_at);
      direct_virial<<<dim3(sys.frames, slices), kFrameThreads, 0, sys.stream>>>(
          nodes_.owners, sums, partial);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      collect_slices<9><<<sys.frames, kWarp, 0, sys.stream>>>(
          partial, slices, terms.frame_virial.data_ptr<double>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  template <Pass pass, bool Bilinear>
  void launch(const double* x, const double* source, double* partial) const {
    const auto& sys = *system_;
    const dim3 grid(symmetric_ ? slices_ : (sys.owners + kWarp - 1) / kWarp,
                    slices_);
    const auto* coeff = sys.coefficient.data_ptr<double>();
    const auto* xs = reinterpret_cast<const Source*>(x);
    const auto* sources = reinterpret_cast<const Source*>(source);
    const auto run = [&](auto kernel, auto symmetric) {
      constexpr int kind = decltype(kernel)::value;
      constexpr bool paired = decltype(symmetric)::value;
      const int count = kind == kSog ? sys.coefficient.numel() / 2 : 0;
      direct_pairs<kind, pass, Bilinear, paired>
          <<<grid, kWarp, 0, sys.stream>>>(nodes_, coeff, count, xs, sources,
                                           partial);
    };
    const auto select = [&](auto kernel) {
      if (symmetric_) {
        run(kernel, std::true_type{});
      } else {
        run(kernel, std::false_type{});
      }
    };
    if (sys.kernel == kLes) {
      select(std::integral_constant<int, kLes>{});
    } else {
      select(std::integral_constant<int, kSog>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (slices_ > 1) {
      const int64_t elements = width<pass>() * sys.owners;
      const dim3 threads(kWarp, kReductionWarps);
      combine<pass><<<(elements + kWarp - 1) / kWarp, threads, 0, sys.stream>>>(
          partial, sys.owners, slices_);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  Nodes nodes_;
  int slices_;
  bool symmetric_;
};

}  // namespace

std::unique_ptr<MultipoleOperator> make_multipole_direct(
    std::shared_ptr<const MultipoleSystem> system) {
  return std::make_unique<MultipoleDirect>(std::move(system));
}

}  // namespace deepmd::long_range
