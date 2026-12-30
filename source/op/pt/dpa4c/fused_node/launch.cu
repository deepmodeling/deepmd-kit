// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../../device/cuda_device_profile.h"
#include "launch.h"
#include "panel.cuh"

namespace dpa4c_fused_node {
namespace {
using dpa4c_fs::kTile;

// Forward, reverse and FP32 recovery use the same shared storage.
template <class P, int Rows>
constexpr size_t scratch_bytes(int columns, int layers, int products) {
  size_t bytes =
      Rows * dpa4c_fs::slope_span(columns, layers, products) * sizeof(float) +
      dpa4c_fs::workspace<P>(Rows, columns, products);
  if constexpr (dpa4c_fs::subwarp_projection<P>) {
    bytes += Rows * sizeof(dpa4c_fs::Probes);
  }
  const auto forward = (std::max(columns, P::OutputWidth) + 4) * sizeof(float) +
                       sizeof(deepmd_dpa4c::ReadoutRow<P>);
  const auto backward =
      (columns + 4) * sizeof(float) + sizeof(deepmd_dpa4c::ReadoutAdjoint<P>);

  const auto recovery =
      (dpa4c_fs::slope_span(columns, layers, 0) + columns + 4) * sizeof(float);
  return std::max(bytes, Rows * std::max({forward, backward, recovery}));
}

using Kernel = decltype(Tile::kernel);

// Bound the unrolled graph by the portable shared-memory limit for a
// two-panel block. Deeper networks keep the ordinary runtime loop.
template <class P, int Rows, int Products, int Warps, int Depth = 1>
Kernel unrolled(int layers) {
  constexpr size_t bytes =
      scratch_bytes<P, 2 * kTile>(Warps * kTile, Depth, Products);
  if constexpr (Depth <= kMaxLayers &&
                bytes + 2 * sizeof(unsigned) <= 48 * 1024) {
    if (layers == Depth) {
      return dpa4c_fs::fused_readout_fitting_vjp<P, Rows, Products, Warps,
                                                 Depth>;
    }
    return unrolled<P, Rows, Products, Warps, Depth + 1>(layers);
  }
  return nullptr;
}

template <class P,
          int Rows,
          int Products,
          int Warps = fitting_mma::pitch(P::OutputType) / kTile>
Kernel kernel_for(int width, int layers, bool uniform) {
  using dpa4c_fs::fused_readout_fitting_vjp;
  if constexpr (dpa4c_fs::subwarp_projection<P> &&
                Warps * kTile <= fitting_mma::kPanel) {
    if (width == Warps * kTile) {
      return uniform ? unrolled<P, Rows, Products, Warps>(layers)
                     : fused_readout_fitting_vjp<P, Rows, Products, Warps>;
    }
    return kernel_for<P, Rows, Products, Warps + 1>(width, layers, uniform);
  }
  return uniform ? nullptr : fused_readout_fitting_vjp<P, Rows, Products>;
}

template <class P, int Rows>
Tile plan_tile(int width,
               int layers,
               int products,
               const cudaDeviceProp& device,
               bool uniform) {
  const int columns = std::max(width, fitting_mma::pitch(P::OutputType));
  const int threads = 2 * columns;
  const auto bytes = scratch_bytes<P, Rows>(columns, layers, products);
  if (threads > device.maxThreadsPerBlock || columns > fitting_mma::kPanel ||
      bytes >
          std::max(device.sharedMemPerBlock, device.sharedMemPerBlockOptin)) {
    return {};
  }
  const auto fn = products == 3
                      ? kernel_for<P, Rows, 3>(width, layers, uniform)
                      : kernel_for<P, Rows, 6>(width, layers, uniform);
  if (!fn) {
    return {};
  }
  const int resident =
      deepmd::configure_kernel_smem_and_occupancy(fn, threads, bytes);
  return {fn, Rows, threads, resident, bytes};
}
}  // namespace

bool fits(int channels,
          int lmax,
          int width,
          int layers,
          int products,
          int act,
          const cudaDeviceProp& device,
          LaunchPlan& plan) {
  plan = {};
  if (width < kTile || width % kTile || width > fitting_mma::kPanel ||
      layers < 1 || layers > kMaxLayers || (products != 3 && products != 6) ||
      (act != kFittingTanh && act != kFittingSilu && act != kFittingGelu)) {
    return false;
  }
  deepmd_dpa4c::visit_profile(channels, lmax, [&](auto profile) {
    using P = decltype(profile);
    auto tiles = [&](bool uniform) {
      return TileSet{
          plan_tile<P, kTile>(width, layers, products, device, uniform),
          plan_tile<P, 2 * kTile>(width, layers, products, device, uniform)};
    };
    plan.standard = tiles(false);
    if (act == kFittingSilu) {
      plan.uniform = tiles(true);
    }
  });
  // Allow another block to fill the latency of one panel's projections.
  return plan.standard.single.resident >= 2;
}

cudaError_t launch(const Launch& a,
                   const LaunchPlan& plan,
                   cudaStream_t stream) {
  if (a.n <= 0) {
    return cudaSuccess;
  }
  // Complete rows and a uniform residual chain admit an unrolled schedule.
  bool regular = plan.uniform.single.resident >= 2 && a.n % kTile == 0;
  for (int l = 0; regular && l < a.layers; ++l) {
    regular = a.b[l] && !a.dt[l] && (!l || a.residual[l]);
  }
  const auto& tiles = regular ? plan.uniform : plan.standard;
  // A third plane doubles the number of products. Prefer reusing
  // those weights, otherwise fill a wave of resident panels first.
  const auto& pair = tiles.paired;
  const bool reuse = fitting_mma::planes(a.products) > 2 ||
                     a.n >= long(pair.rows) * a.sms * pair.resident;
  const auto& t = pair.resident >= 2 && (!regular || a.n % pair.rows == 0) &&
                          (reuse || tiles.single.resident <= pair.resident)
                      ? pair
                      : tiles.single;
  t.kernel<<<(a.n + t.rows - 1) / t.rows, t.threads, t.bytes, stream>>>(
      a.n, a.atype, a.state, static_cast<const dpa4c_fs::ModelParams&>(a),
      a.atom_energy, a.dmom, a.seed);
  return cudaGetLastError();
}
}  // namespace dpa4c_fused_node
