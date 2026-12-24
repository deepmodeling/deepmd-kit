// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Midtown mesh backend of deepmd::latent_charge_sum (schema in ops.cc).
//
// This backend evaluates a periodic batch with the CubeS2 / QuadS midtown
// splines and cuFFT of the SOG library instead of the B-spline SPME of
// mesh_sum.cu.  It shares the contract of ``mesh_sum``: the same arguments,
// the same outputs and the same formulas, so the caller does not change.
//
// The first version is deliberately narrow: one channel, the SOG kernel,
// orthogonal cells and a single rank.  Every unsupported combination raises
// instead of silently falling back, so a caller never gets a different
// physics than it asked for.
//
// Coordinate systems: the op takes absolute positions; the midtown kernels
// take positions in [0, L) with a zero origin, so the positions are wrapped
// on the device.  The real-space kernel of the op is
//
//     K_op(r) = sum_k a_k exp(-r^2 / (2 sigma_k^2)),
//
// while the midtown device code carries the normalized form
//
//     K_mid(r) = sum_m amp_m (2 pi bw_m)^{-3/2} exp(-r^2 / (2 bw_m)),
//
// so ``amp_m = a_k (2 pi bw_k)^{3/2}`` and ``bw_k = sigma_k^2``.
//
// Every per-node array stays on the device: the charges, the wrapped
// positions, the potential and the forces are torch tensors, and only the two
// scalars the device entry point wants on the host (the squared charge sum
// and the charged-node count) make the round trip.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/intrusive_ptr.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "charge_sum.h"
#include "midtown/sog_gpu.cuh"
#include "midtown/sog_green.h"

namespace deepmd {
namespace long_range {
namespace {

constexpr double kLn2 = 0.69314718055994530942;
constexpr double kTwoPi = 6.28318530717958647692;

// Double atomicAdd is a native instruction only from sm_60.  The default
// upstream CUDA architecture list still contains sm_50, where the call fails
// to compile; a CAS loop keeps that pass buildable while older devices are
// unsupported for this kernel anyway.
__device__ __forceinline__ void atomic_add_double(double* address, double val) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ < 600
  auto* addr = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *addr;
  unsigned long long assumed;
  do {
    assumed = old;
    old = atomicCAS(addr, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#else
  atomicAdd(address, val);
#endif
#endif
}

// One device state per CUDA device; the op serializes its calls.
struct MidtownState {
  SogGpuState* state = nullptr;
  int nx = 0, ny = 0, nz = 0;
  double cell[9] = {0.0};
  bool tilted = false;
  std::vector<double> amp;
  std::vector<double> bw;
  int spline = 0;
  bool ready = false;
  // The replicated path calls sog_gpu_setup (full-grid buffers and a full
  // green table) while the slab path calls sog_gpu_setup_slab (1/np scratch and
  // this rank's compact y-slice).  The two layouts must never be shared, so the
  // cache records which one built `ready`.  Ignoring this silently reuses a
  // full-grid table for a compact-stride lookup, or sizes the scratch below
  // what a stage indexes.
  bool slab = false;
  int slab_ylo = -1, slab_YL = 0;
  // Which green form is resident in the device tables: 0 = Form B
  // (variance subtraction), 1 = Form A (exact measured window symbol).
  // Only the replicated path converts, so this must be part of every
  // cache key or a rebuild in another path silently changes the physics.
  int form = 0;
  // Whether the measured Form-A <|W(k)|^2> symbol for the current replicated
  // (nx, ny, nz, spline, form_a_nth) grid is resident on the device; kept
  // separate from `form` so switching Form A -> Form B -> Form A or capturing
  // at a tilted cell and replaying orthorhombic never serves a stale table.
  bool has_form_a_win = false;
  int form_a_nth = 0;
  // Once a CUDA graph captures the device-cell path on this state, subsequent
  // replays mutate `f_gp`, `d_geom`, and `d_hinv` directly on the device
  // without running host code. Conservatively disable eager `same`-cache reuse
  // so interleaved replay/eager calls never consume stale replay-mutated state.
  bool graph_mutates_state = false;
  // Cached decoded SOG kernel coefficients keyed by weak TensorImpl identity,
  // data pointer, element count and mutation version, avoiding a per-step D2H
  // readback when ``coefficient`` is a static CUDA buffer.
  std::optional<
      c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>>
      coef_impl;
  const void* coef_ptr = nullptr;
  int64_t coef_numel = 0;
  uint64_t coef_version = 0;
  std::vector<double> coef_amp;
  std::vector<double> coef_bw;
  double coef_kernel_zero = 0.0;
  // Per-device cross-stream completion events guarding shared `d_red` and
  // scratch buffers so concurrent eager and CUDA-graph-replayed solves on
  // different CUDA streams never overlap resets and reads.  Events stay alive
  // for the lifetime of MidtownState so external event nodes captured inside a
  // CUDA graph never reference a destroyed event handle.
  std::map<int, cudaEvent_t> done_events;

  ~MidtownState() {
    for (auto& kv : done_events) {
      if (kv.second != nullptr) {
        cudaEventDestroy(kv.second);
      }
    }
    done_events.clear();
    if (state != nullptr) {
      sog_gpu_destroy(state);
    }
  }
};

// RAII guard that waits on the previous solve's shared MidtownState/d_red
// completion event on entry and records the new event on scope exit (both
// normal return and exception unwinding, e.g. a cuFFT error TORCH_CHECK after
// asynchronous work was already queued on `stream`).  During CUDA graph stream
// capture, external event wait/record nodes are emitted so every subsequent
// graph replay on any stream waits for prior solves and records completion for
// later eager or replayed solves.
struct MidtownDoneEventGuard {
  cudaEvent_t event = nullptr;
  cudaStream_t stream = nullptr;
  bool capturing = false;

  MidtownDoneEventGuard(MidtownState& st, cudaStream_t strm, int dev, bool cap)
      : stream(strm), capturing(cap) {
    cudaEvent_t& ev = st.done_events[dev];
    if (ev == nullptr) {
      cudaEvent_t created = nullptr;
      if (cudaEventCreateWithFlags(&created, cudaEventDisableTiming) ==
          cudaSuccess) {
        ev = created;
      }
    }
    event = ev;
    if (event != nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
      const unsigned int wait_flags =
          capturing ? cudaEventWaitExternal : cudaEventWaitDefault;
      cudaStreamWaitEvent(stream, event, wait_flags);
#else
      if (!capturing) {
        cudaStreamWaitEvent(stream, event, 0);
      }
#endif
    }
  }

  ~MidtownDoneEventGuard() {
    if (event == nullptr) {
      return;
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (capturing) {
      cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal);
    } else {
      cudaEventRecord(event, stream);
    }
#else
    if (!capturing) {
      cudaEventRecord(event, stream);
    }
#endif
  }
};

// The replicated path can convert its green table to Form A; the local-spread
// and slab paths cannot.  Refuse loudly rather than silently running Form B,
// which would read as an MPI bug (the two forms differ by up to 66x in the
// reciprocal error at order 4).
bool form_a_requested() {
  const char* e = std::getenv("SOG_MIDTOWN_FORM_A");
  return e != nullptr && std::atoi(e) != 0;
}

MidtownState& midtown_state(int device) {
  static std::mutex map_mutex;
  static auto* by_device =
      new std::unordered_map<int, std::unique_ptr<MidtownState>>();
  const std::lock_guard<std::mutex> lock(map_mutex);
  auto& slot = (*by_device)[device];
  if (!slot) {
    slot = std::make_unique<MidtownState>();
  }
  return *slot;
}

std::mutex& midtown_mutex() {
  static std::mutex mutex;
  return mutex;
}

int midtown_spline(int64_t order, bool quads = false) {
  TORCH_CHECK(order == 4 || order == 6,
              "midtown mesh backend supports spline order 4 or 6, got ", order);
  if (quads) {
    return order == 6 ? SOG_QUADS_6 : SOG_QUADS_4;
  }
  return order == 6 ? SOG_CUBES2_6 : SOG_CUBES2_4;
}

// Whether n factors over 2, 3 and 5.
//
// 7 is deliberately EXCLUDED even though cuFFT can transform it and the
// B-spline backend sizes its mesh over 2-3-5-7 (mesh_sum.cu even_fft_size):
// the plans are not equal in cost.  At L = 122.31 A and spacing 0.5 the
// requested extent is 245 points, which a 2-3-5 mesh rounds to 250 (2 * 5^3)
// but a 2-3-5-7 mesh accepts as 245 = 5 * 7^2.  Measured, the 245^3 plan runs
// regular_fft_factor<49> + regular_fft_factor<5> + vector_fft (1.42 ms of
// transforms plus 0.39 ms of pre/post processing) against 0.59 ms for 250^3 --
// the radix-7 pass makes the smaller mesh 3x more expensive.  A finer grid is
// cheaper than a factor-7 one.
bool factorable_235(int n) {
  for (const int p : {2, 3, 5}) {
    while (n % p == 0) {
      n /= p;
    }
  }
  return n == 1;
}

int next_factorable(int n) {
  const int minimum = 4;
  n = std::max(n, minimum);
  while (!factorable_235(n)) {
    ++n;
  }
  return n;
}

// The per-axis grid. The operator contract is a mesh of spacing at most
// `spacing`, and the same rule serves both backends so that one call means the
// same grid whichever mesh backend evaluates it.
//
// The spacing itself is NOT derived here: it comes from the caller, which is
// deepmd/dpmodel/long_range/grid_rule.py inverting the measured error law for a
// target force-relative accuracy.  The operator only rounds the extent up to a
// size cuFFT transforms well.  A non-positive spacing is rejected rather than
// silently sized by a second copy of the accuracy rule: the B-spline backend
// rejects it too (mesh_sum.cu), so accepting it here would make the same call
// mean different things per backend.
int midtown_axis(double length, double spacing) {
  TORCH_CHECK(spacing > 0.0,
              "the midtown mesh backend takes a positive mesh spacing, got ",
              spacing,
              "; the grid of a target accuracy comes from "
              "deepmd.dpmodel.long_range.grid_rule.spacing()");
  return next_factorable(static_cast<int>(std::ceil(length / spacing)));
}

}  // namespace

// The charges of a frame: q_i = w_i c_i, shifted uniformly over the charged
// nodes when a channel is constrained.  Phase 1 writes the masked charges and
// accumulates the count and the sum; phase 2 applies the shift.  Two kernels
// replace the six tensor operations (cast, multiply, sum, clamp, subtract,
// multiply) this used to take.
__global__ void k_midtown_charges1(
    int n, const float* raw, const bool* mask, double* q, double* sums) {
  __shared__ double ssum[2][8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double local[2] = {0.0, 0.0};
  if (i < n) {
    const double m = mask[i] ? 1.0 : 0.0;
    const double v = static_cast<double>(raw[i]) * m;
    q[i] = v;
    // Only a charged node enters the count: a row the caller does not own (a
    // ghost of a decomposed frame) carries no charge, and counting it would
    // shrink the uniform shift of the constraint below by the ghost fraction,
    // leaving the frame with a net charge and a wrong potential everywhere.
    local[0] = m;
    local[1] = v;
  }
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local[t] += __shfl_down_sync(0xffffffffu, local[t], off);
    }
  }
  __syncthreads();
  if (lane == 0) {
    ssum[0][warp] = local[0];
    ssum[1][warp] = local[1];
  }
  __syncthreads();
  const int nwarps = static_cast<int>(blockDim.x >> 5);
  if (static_cast<int>(threadIdx.x) < 2) {
    double v = ssum[threadIdx.x][0];
    for (int w = 1; w < nwarps; ++w) {
      v += ssum[threadIdx.x][w];
    }
    atomic_add_double(&sums[threadIdx.x], v);
  }
}

__global__ void k_midtown_charges2(int n,
                                   const bool* mask,
                                   const double* sums,
                                   const double* total_charge,
                                   int channel,
                                   double* q) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (channel < 0) {
    return;
  }
  const double cnt = sums[0] > 0.0 ? sums[0] : 1.0;
  const double shift = (sums[1] - total_charge[0]) / cnt;
  q[i] -= (mask[i] ? 1.0 : 0.0) * shift;
}

// The per-atom assembly, in two kernels instead of a dozen tensor ops.
//
// Phase 1 writes the energy and the r (x) F moments and accumulates the two
// scalars the frame needs (the potential sum of the constrained channel and
// the moment sum).  Phase 2 applies them: the charge gradient, the atomic
// virial and the share of the k-space virial.  Both read the same arrays, so
// nothing crosses to the host between them.
__global__ void k_midtown_finish1(int n,
                                  const double* vpot,
                                  const double* f3,
                                  const double* q,
                                  const bool* mask,
                                  const double* coord,
                                  double prefactor,
                                  double kernel_zero,
                                  int channel,
                                  double* energy,
                                  double* sums) {
  __shared__ double ssum[10][8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double local[10];
  for (int t = 0; t < 10; ++t) {
    local[t] = 0.0;
  }
  if (i < n) {
    const double m = mask[i] ? 1.0 : 0.0;
    const double phi = (vpot[i] - prefactor * kernel_zero * q[i]) * m;
    energy[i] = 0.5 * q[i] * phi;
    if (channel >= 0) {
      local[0] = phi;
    }
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        // Only the reduction needs it; finish2 recomputes the per-atom value.
        // A ghost row's force is the real force at that position but the row
        // owns no charge, so it must not enter the frame moment sum W - sum.
        local[1 + 3 * a + b] = m * f3[3 * i + a] * coord[3 * i + b];
      }
    }
  }
// Warp reduction, then one atomic per block and counter: the per-atom
// atomics all hit the same ten doubles and serialize.
#pragma unroll
  for (int t = 0; t < 10; ++t) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local[t] += __shfl_down_sync(0xffffffffu, local[t], off);
    }
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < 10; ++t) {
      ssum[t][warp] = local[t];
    }
  }
  __syncthreads();
  const int nwarps = static_cast<int>(blockDim.x >> 5);
  if (static_cast<int>(threadIdx.x) < 10) {
    double v = ssum[threadIdx.x][0];
    for (int w = 1; w < nwarps; ++w) {
      v += ssum[threadIdx.x][w];
    }
    atomic_add_double(&sums[threadIdx.x], v);
  }
}

__global__ void k_midtown_finish2(int n,
                                  const double* vpot,
                                  const double* q,
                                  const bool* mask,
                                  double prefactor,
                                  double kernel_zero,
                                  int channel,
                                  const double* sums,
                                  const double* count,
                                  const double* f3,
                                  const double* coord,
                                  const double* red,
                                  double virial_scale,
                                  const double* d_volume,
                                  float* grad,
                                  float* virial9) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const double m = mask[i] ? 1.0 : 0.0;
  const double phi = (vpot[i] - prefactor * kernel_zero * q[i]) * m;
  const double cnt = count[0] > 0.0 ? count[0] : 1.0;
  const double mean = channel >= 0 ? sums[0] / cnt : 0.0;
  grad[i] = static_cast<float>(phi - m * mean);
  // red[1..6] holds xx, yy, zz, xy, xz, yz of the k-space virial.
  const double v =
      (d_volume != nullptr) ? (0.5 * (*d_volume) * prefactor) : virial_scale;
  const double W[9] = {red[1] * v, red[4] * v, red[5] * v,
                       red[4] * v, red[2] * v, red[6] * v,
                       red[5] * v, red[6] * v, red[3] * v};
  // F_i (x) r_i recomputed here rather than carried through a 72 B/atom
  // scratch written by finish1 and read back: the same fp64 product of the
  // same arrays, so bit-identical, without the write+read of 144 B/atom/step.
  const int k = i * 9;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      const int t = 3 * a + b;
      const double mom = f3[3 * i + a] * coord[3 * i + b];
      // The share of the rest of W belongs to the charged nodes: a ghost row
      // that took it would add to the caller's sum over every row.
      virial9[k + t] =
          static_cast<float>(m * (mom + (W[t] - sums[1 + t]) / cnt));
    }
  }
}

// The frame virial is nine values of the six k-space sums: one thread each.
__global__ void k_midtown_virial(const double* red, double scale, float* out) {
  static const int kSym[9] = {0, 3, 4, 3, 1, 5, 4, 5, 2};
  const int t = threadIdx.x;
  if (t >= 9) {
    return;
  }
  out[t] = static_cast<float>(red[1 + kSym[t]] * scale);
}

namespace {
// Per-stage CPU timing of the operator, off unless SOG_MIDTOWN_CPU is set.
struct CpuTimer {
  static bool on() {
    static const bool on_ = std::getenv("SOG_MIDTOWN_CPU") != nullptr;
    return on_;
  }
  // Entry-to-entry interval: everything the marks cannot see (the return
  // path, the tensor destructors, the caller) shows up here.
  static void cycle() {
    if (!on()) {
      return;
    }
    static std::chrono::steady_clock::time_point prev;
    static bool first = true;
    const auto now = std::chrono::steady_clock::now();
    if (!first) {
      acc()["cycle"] +=
          std::chrono::duration<double, std::micro>(now - prev).count();
    }
    first = false;
    prev = now;
  }
  static std::map<std::string, double>& acc() {
    static std::map<std::string, double> m;
    return m;
  }
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  void mark(const char* name) {
    if (!on()) {
      return;
    }
    auto t1 = std::chrono::steady_clock::now();
    acc()[name] += std::chrono::duration<double, std::micro>(t1 - t0).count();
    t0 = t1;
  }
  static void flush() {
    if (!on()) {
      return;
    }
    static int n = 0;
    if (++n % 50 != 0) {
      return;
    }
    for (auto& kv : acc()) {
      fprintf(stderr, "[midtown cpu] %-16s %8.1f us/call\n", kv.first.c_str(),
              kv.second / 50.0);
      kv.second = 0.0;
    }
  }
};
}  // namespace

ChargeSumOutputs midtown_sum(const torch::Tensor& coord,
                             const torch::Tensor& charge,
                             const torch::Tensor& node_mask,
                             const torch::Tensor& n_node_per_frame,
                             const torch::Tensor& total_charge,
                             const torch::Tensor& box,
                             const torch::Tensor& coefficient,
                             int64_t kernel,
                             int64_t channel,
                             double prefactor,
                             int64_t order,
                             double spacing,
                             int owner_begin,
                             int owner_count,
                             const torch::Tensor* communicator,
                             int64_t force_mode,
                             bool quads) {
  // This call's kernels and tensor operations run on the caller's stream;
  // the NCCL exchange and cuFFT plans follow it in sog_gpu.cu.
  const auto stream = at::cuda::getCurrentCUDAStream();

  CpuTimer::cycle();
  TORCH_CHECK(kernel == kSog,
              "the midtown mesh backend evaluates the SOG kernel only");
  TORCH_CHECK(charge.size(1) == 1,
              "the midtown mesh backend supports one channel, got ",
              charge.size(1));
  TORCH_CHECK(channel == -1 || channel == 0,
              "the midtown mesh backend supports a constraint on channel 0 "
              "only");
  const int64_t n = coord.size(0);
  const int64_t frame_count = n_node_per_frame.size(0);
  // Every rank of a decomposed system receives the complete frame from the
  // caller (domain_exchange), so this backend solves the frame on each rank and
  // returns the owner slice.  The mesh is replicated across ranks; a genuinely
  // distributed mesh is a later step.
  TORCH_CHECK(owner_begin >= 0 && owner_begin + owner_count <= n,
              "the midtown mesh backend got an owner range outside the frame");
  (void)communicator;
  TORCH_CHECK(coefficient.size(0) > 1 && coefficient.size(0) % 2 == 0,
              "the midtown mesh backend needs amplitude and rate pairs, got ",
              coefficient.size(0), " coefficients");

  const int spline = midtown_spline(order, quads);
  const bool is_quads = (spline == SOG_QUADS_4 || spline == SOG_QUADS_6);
  const int64_t bands = coefficient.size(0) / 2;
  if (std::getenv("SOG_MIDTOWN_DEBUG") != nullptr) {
    std::fprintf(stderr, "[midtown] nodes=%lld frames=%lld\n",
                 static_cast<long long>(n),
                 static_cast<long long>(frame_count));
  }

  // The coefficients are metadata: the caller passes them on the host, so no
  // device synchronization happens here.  The frame boundaries are only read
  // when there is more than one frame; the total charge never leaves the
  // device (the charge constraint reads it there).
  CpuTimer tm;
  const bool coef_host = coefficient.device().is_cpu();
  // A CUDA coefficient (the frozen canonical graph carries it as a device
  // constant) cannot be copied to an ordinary CPU tensor while a stream is
  // being captured: ATen rejects the copy and the whole graph capture falls
  // back to eager.  During eager calls, always refresh the tiny pinned host
  // mirror from the device so in-place updates and recycled allocator pointers
  // never serve stale coefficients.  During CUDA graph capture, reuse the
  // pinned mirror populated on the mandatory eager warmup call.
  cudaStream_t call_stream = at::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus call_cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(call_stream, &call_cap);
  const bool call_capturing = call_cap != cudaStreamCaptureStatusNone;
  torch::Tensor coef_h;
  if (coef_host) {
    coef_h = coefficient.detach().flatten().contiguous();
  } else {
    static std::mutex coef_mutex;
    static const void* coef_ptr = nullptr;
    static int64_t coef_numel = -1;
    static torch::Tensor coef_pinned;
    const std::lock_guard<std::mutex> lock(coef_mutex);
    const void* ptr = coefficient.data_ptr();
    const bool same_pinned =
        coef_pinned.defined() && coef_numel == coefficient.numel();
    if (!same_pinned) {
      coef_pinned = torch::empty(
          {coefficient.numel()},
          coefficient.options().device(at::kCPU).pinned_memory(true));
    }
    if (!call_capturing || !same_pinned || coef_ptr != ptr) {
      coef_pinned.copy_(coefficient.detach().flatten());
      coef_ptr = ptr;
      coef_numel = coefficient.numel();
    }
    coef_h = coef_pinned.clone();
  }
  const double* cf = coef_h.data_ptr<double>();
  std::vector<double> amp(bands), bw(bands);
  double kernel_zero = 0.0;
  for (int64_t m = 0; m < bands; ++m) {
    const double a = cf[m];
    const double rate = cf[bands + m];
    TORCH_CHECK(rate > 0.0, "the midtown mesh backend needs positive rates");
    const double sigma_sq = 1.0 / (2.0 * rate * kLn2);
    bw[m] = sigma_sq;
    // The op's kernel is un-normalized; the device green tables are normalized.
    amp[m] = a * std::pow(kTwoPi * sigma_sq, 1.5);
    kernel_zero += a;
  }
  tm.mark("pack");
  const bool box_pinned =
      box.device().is_cpu() && box.scalar_type() == at::kDouble &&
      box.is_contiguous() && box.is_pinned() && box.numel() > 0;
  const double* box_dev_base = nullptr;
  if (box_pinned) {
    void* mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped,
                                 const_cast<double*>(box.data_ptr<double>()),
                                 0) == cudaSuccess) {
      box_dev_base = static_cast<const double*>(mapped);
    } else {
      (void)cudaGetLastError();
    }
  }
  torch::Tensor cells =
      box_pinned ? box : box.detach().to(at::kCPU).to(at::kDouble).contiguous();
  const double* cell = cells.data_ptr<double>();
  std::vector<int64_t> nf_host(frame_count);
  if (frame_count == 1 && call_capturing &&
      !n_node_per_frame.device().is_cpu()) {
    // Inside CUDA graph capture the device count cannot be synced to host;
    // captured graphs pass exact single-frame batches without trailing padding.
    nf_host[0] = n;
  } else {
    torch::Tensor nf =
        n_node_per_frame.device().is_cpu()
            ? n_node_per_frame.detach().flatten().to(at::kLong)
            : n_node_per_frame.detach().flatten().to(at::kCPU).to(at::kLong);
    int64_t total_declared = 0;
    for (int64_t f = 0; f < frame_count; ++f) {
      nf_host[f] = static_cast<int64_t>(nf.data_ptr<int64_t>()[f]);
      TORCH_CHECK(nf_host[f] >= 0,
                  "midtown: n_node_per_frame must be non-negative");
      total_declared += nf_host[f];
    }
    TORCH_CHECK(total_declared <= n,
                "midtown: sum(n_node_per_frame)=", total_declared,
                " exceeds coord rows=", n);
  }
  const int64_t* nf_all = nf_host.data();
  // total_charge is a CUDA tensor by contract; the constraint kernel reads it
  // in place, one entry per frame.
  TORCH_CHECK(total_charge.device().is_cuda(),
              "the midtown mesh backend reads the total charge on the device");
  const double* qtot = total_charge.data_ptr<double>();

  const auto double_options = coord.options().dtype(at::kDouble);
  const auto float_options = charge.options().dtype(at::kFloat);

  // Zero-initialize outputs so any trailing padding rows outside declared
  // frame counts always carry deterministic zero outputs.
  auto atom_energy = torch::zeros({n, 1}, double_options);
  auto charge_gradient = torch::zeros({n, 1}, float_options);
  auto force = torch::zeros({n, 3}, float_options);
  auto atom_virial = torch::zeros({n, 9}, float_options);
  auto virial = torch::zeros({frame_count, 9}, float_options);

  tm.mark("hostparse");
  std::lock_guard<std::mutex> lock(midtown_mutex());
  const int cur_dev = coord.device().index();
  MidtownState& local = midtown_state(cur_dev);
  if (local.state == nullptr) {
    local.state = sog_gpu_create();
    TORCH_CHECK(local.state != nullptr, "midtown: sog_gpu_create failed");
  }
  MidtownDoneEventGuard done_guard(local, call_stream, cur_dev, call_capturing);

  int64_t begin = 0;
  for (int64_t f = 0; f < frame_count; ++f) {
    const int64_t count = nf_all[f];
    if (count <= 0) {
      continue;
    }
    const double* c = cell + 9 * f;
    const bool tilted = std::fabs(c[1]) >= 1e-12 || std::fabs(c[2]) >= 1e-12 ||
                        std::fabs(c[3]) >= 1e-12 || std::fabs(c[5]) >= 1e-12 ||
                        std::fabs(c[6]) >= 1e-12 || std::fabs(c[7]) >= 1e-12;
    TORCH_CHECK(!(is_quads && tilted),
                "the QuadS backend supports orthogonal cells only");
    const double lx = c[0], ly = c[4], lz = c[8];

    // The metric of a triclinic cell: W = A^{-1} A^{-T} with A the rows.  The
    // grid lives in fractional coordinates, so its spacing is set by the
    // lattice-vector lengths, and the volume by |det A|.
    double Ainv[9] = {0.0};
    double W[9] = {0.0};
    double lens[3];
    double volume;
    for (int d = 0; d < 3; ++d) {
      lens[d] = std::sqrt(c[3 * d] * c[3 * d] + c[3 * d + 1] * c[3 * d + 1] +
                          c[3 * d + 2] * c[3 * d + 2]);
      TORCH_CHECK(lens[d] > 0.0,
                  "the midtown mesh backend needs non-degenerate lattice "
                  "vectors");
    }
    if (tilted) {
      const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) -
                         c[1] * (c[3] * c[8] - c[5] * c[6]) +
                         c[2] * (c[3] * c[7] - c[4] * c[6]);
      TORCH_CHECK(std::fabs(det) > 1e-8 * lens[0] * lens[1] * lens[2],
                  "the midtown mesh backend rejects a singular cell");
      volume = std::fabs(det);
      const double id = 1.0 / det;
      Ainv[0] = (c[4] * c[8] - c[5] * c[7]) * id;
      Ainv[1] = (c[2] * c[7] - c[1] * c[8]) * id;
      Ainv[2] = (c[1] * c[5] - c[2] * c[4]) * id;
      Ainv[3] = (c[5] * c[6] - c[3] * c[8]) * id;
      Ainv[4] = (c[0] * c[8] - c[2] * c[6]) * id;
      Ainv[5] = (c[2] * c[3] - c[0] * c[5]) * id;
      Ainv[6] = (c[3] * c[7] - c[4] * c[6]) * id;
      Ainv[7] = (c[1] * c[6] - c[0] * c[7]) * id;
      Ainv[8] = (c[0] * c[4] - c[1] * c[3]) * id;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          double s = 0.0;
          for (int d = 0; d < 3; ++d) {
            s += Ainv[3 * d + a] * Ainv[3 * d + b];
          }
          W[3 * a + b] = s;
        }
      }
    } else {
      volume = lx * ly * lz;
    }

    tm.mark("state");
    // ── charges, with the uniform constraint of the op (on the device) ──
    auto mask_f = node_mask.narrow(0, begin, count);
    auto raw = charge.narrow(0, begin, count).select(1, 0);
    auto q = at::empty({count}, double_options);
    auto csums = at::zeros({2}, double_options);
    const int qblocks = std::max(1, static_cast<int>((count + 255) / 256));
    k_midtown_charges1<<<qblocks, 256, 0, stream>>>(
        static_cast<int>(count), raw.data_ptr<float>(), mask_f.data_ptr<bool>(),
        q.data_ptr<double>(), csums.data_ptr<double>());
    k_midtown_charges2<<<qblocks, 256, 0, stream>>>(
        static_cast<int>(count), mask_f.data_ptr<bool>(),
        csums.data_ptr<double>(), qtot + f, static_cast<int>(channel),
        q.data_ptr<double>());

    // ── positions: the midtown kernels wrap into [0, L) themselves ──
    auto c_f = coord.narrow(0, begin, count);

    // ── grid, green tables and device state ──
    const int nx = midtown_axis(lens[0], spacing);
    const int ny = midtown_axis(lens[1], spacing);
    const int nz = midtown_axis(lens[2], spacing);
    // The green tables and the metric depend on the exact cell (1/V and k(L));
    // reusing them after even a 5e-4 cell change shifts the reciprocal energy
    // by ~4.7% and the virial by ~2.5% due to E_k - E_self cancellation and
    // introduces history dependence in variable-cell runs.  Reuse the cache
    // only when all nine cell entries match exactly (zero overhead in fixed-
    // cell NVT/NVE, zero history dependence in NPT/variable-cell).
    bool same_cell = local.ready;
    if (same_cell) {
      for (int k = 0; k < 9; ++k) {
        if (local.cell[k] != c[k]) {
          same_cell = false;
          break;
        }
      }
    }
    // Must mirror the default chosen at the rebuild below, or a rebuild in one
    // form would be reported as satisfying a request for the other.
    //
    // Default: Form A on for every non-tilted midtown mesh, at both CubeS2
    // orders.  `SOG_MIDTOWN_FORM_A=0/1` overrides either way; tilted cells have
    // no measured window symbol and stay on Form B.
    const char* fa_env_want = std::getenv("SOG_MIDTOWN_FORM_A");
    // Tilt-independent Form-A policy for CubeS2: `k_fill_gp_from_geom` ignores
    // `form_a_w2` whenever the live device cell is tilted and applies Form A
    // whenever the live device cell is orthorhombic, so device-cell capture
    // must gate on this policy rather than the host-time `!tilted` flag.
    const bool form_a_policy =
        !is_quads &&
        (fa_env_want != nullptr ? std::atoi(fa_env_want) != 0 : true);
    const char* nth_env = std::getenv("SOG_MIDTOWN_FORM_A_NTH");
    const int nth = std::max(1, nth_env ? std::atoi(nth_env) : 8);
    // QuadS builds the exact window inverse directly (sog_green.h), so its
    // table is Form A by construction; the env switch above only governs the
    // CubeS2 variance subtraction.
    const int want_form = (is_quads || (!tilted && form_a_policy)) ? 1 : 0;
    const bool same = !local.graph_mutates_state && local.ready &&
                      !local.slab && local.form == want_form &&
                      local.nx == nx && local.ny == ny && local.nz == nz &&
                      local.spline == spline && local.amp == amp &&
                      local.bw == bw && local.tilted == tilted && same_cell;
    // On eager calls, ensure the Form-A window symbol is resident whenever the
    // tilt-independent Form-A policy is enabled so a subsequent capture at a
    // tilted cell can dynamically dispatch Form A on orthorhombic replays.
    if (!call_capturing && form_a_policy && amp.size() <= 32 && local.ready &&
        !local.slab && local.nx == nx && local.ny == ny && local.nz == nz &&
        local.spline == spline &&
        (!local.has_form_a_win || local.form_a_nth != nth) &&
        sog_gpu_replicated_ready(local.state) != 0) {
      const int fa_rc =
          sog_gpu_ensure_form_a_window_f32(local.state, spline, nth);
      TORCH_CHECK(fa_rc == 0,
                  "midtown: Form-A window symbol failed rc=", fa_rc);
      local.has_form_a_win = true;
      local.form_a_nth = nth;
    }
    // Device-cell variable-cell path: when `box` lives in pinned host memory
    // (PinnedCell in DeepPotPTExpt or pinned Python tensors), read the live
    // cell directly on the GPU so CUDA graph capture & replay track variable-
    // cell NPT steps with zero host intervention and zero stale-box replay.
    const bool form_ready =
        !form_a_policy || (local.has_form_a_win && local.form_a_nth == nth);
    const bool can_device_cell =
        box_dev_base != nullptr && !local.slab && !is_quads &&
        amp.size() <= 32 && local.ready && local.nx == nx && local.ny == ny &&
        local.nz == nz && local.spline == spline && form_ready &&
        sog_gpu_replicated_ready(local.state) != 0;
    const bool use_device_cell = can_device_cell && (call_capturing || !same);
    if (call_capturing && box_dev_base != nullptr && !is_quads &&
        amp.size() <= 32 && !use_device_cell) {
      TORCH_CHECK(false,
                  "midtown: variable-cell CUDA graph capture requires an "
                  "eager warmup for the current grid and Form-A settings; "
                  "falling back to eager evaluation");
    }
    if (use_device_cell) {
      if (std::getenv("SOG_MIDTOWN_DEBUG") != nullptr) {
        fprintf(stderr,
                "[midtown] rebuild grid %dx%dx%d (device-cell%s) tilted=%d "
                "form=%d policy=%d bands=%zu\n",
                nx, ny, nz, call_capturing ? ",graph" : "", int(tilted),
                want_form, int(form_a_policy), amp.size());
      }
      const int upd_rc = sog_gpu_update_green_from_cell_f32(
          local.state, box_dev_base + 9 * f, static_cast<int>(amp.size()),
          amp.data(), bw.data(), spline, form_a_policy ? 1 : 0, nth);
      TORCH_CHECK(upd_rc == 0,
                  "midtown: GPU device-cell green update failed rc=", upd_rc);
      local.amp = amp;
      local.bw = bw;
      if (call_capturing) {
        // Subsequent graph replays mutate `f_gp`, `d_geom`, and `d_hinv` on
        // the device without running host code; disable eager `same`-cache
        // reuse so interleaved replay/eager calls always refresh the table.
        local.graph_mutates_state = true;
        local.cell[0] = std::numeric_limits<double>::quiet_NaN();
      } else {
        // Keep host-side metric/volume synchronized with `local.cell` so a
        // subsequent eager call at the same cell using
        // `sog_gpu_compute_dev_defer` never reads stale `s->metric`/`volume`.
        sog_gpu_set_metric(local.state, Ainv, volume, tilted ? 1 : 0);
        for (int k = 0; k < 9; ++k) {
          local.cell[k] = c[k];
        }
        local.tilted = tilted;
        local.form = want_form;
      }
    } else if (!same) {
      // Pageable `box` cannot be read live on replay: refuse CUDA graph capture
      // on a cell change so GraphReplay falls back to eager execution, while
      // keeping fixed-cell NVT/NVE graph capture intact when `same_cell` holds.
      TORCH_CHECK(!call_capturing || same_cell,
                  "midtown: variable-cell CUDA graph capture requires box in "
                  "pinned memory; falling back to eager evaluation");
      // Exact variable-cell fast path: when the grid dimensions (nx, ny, nz)
      // and spline are unchanged, recompute `f_gp` in-place on the GPU using
      // the cached cuFFT plans and (for Form A) cached <|W(k)|^2> symbol.
      // Keeping `f_gp` in-place avoids reallocating buffers that a live CUDA
      // graph may still reference across ortho/tilted or Form A/B transitions.
      const bool can_fast_update =
          local.ready && !local.slab && !is_quads && local.nx == nx &&
          local.ny == ny && local.nz == nz && local.spline == spline &&
          (!call_capturing || form_ready) && amp.size() <= 32 &&
          sog_gpu_replicated_ready(local.state) != 0;
      // Invalidate cache readiness before mutating any resident GPU table so a
      // failed setup or Form-A conversion never leaves stale cache keys active.
      local.ready = false;
      if (can_fast_update) {
        if (std::getenv("SOG_MIDTOWN_DEBUG") != nullptr) {
          fprintf(stderr,
                  "[midtown] rebuild grid %dx%dx%d (fast) tilted=%d form=%d "
                  "bands=%zu\n",
                  nx, ny, nz, int(tilted), want_form, amp.size());
        }
        int upd_rc = 0;
        if (tilted) {
          upd_rc = sog_gpu_update_green_metric_f32(
              local.state, W, static_cast<int>(amp.size()), amp.data(),
              bw.data(), spline);
        } else {
          upd_rc = sog_gpu_update_green_ortho_f32(
              local.state, lx, ly, lz, static_cast<int>(amp.size()), amp.data(),
              bw.data(), spline, want_form, nth);
          if (upd_rc == 0 && want_form == 1) {
            local.has_form_a_win = true;
            local.form_a_nth = nth;
          }
        }
        TORCH_CHECK(upd_rc == 0,
                    "midtown: GPU green-table fast update failed rc=", upd_rc);
        sog_gpu_set_metric(local.state, Ainv, volume, tilted ? 1 : 0);
        local.amp = amp;
        local.bw = bw;
        local.tilted = tilted;
        local.form = want_form;
        for (int k = 0; k < 9; ++k) {
          local.cell[k] = c[k];
        }
        local.ready = true;
      } else {
        if (std::getenv("SOG_MIDTOWN_DEBUG") != nullptr) {
          fprintf(stderr,
                  "[midtown] rebuild grid %dx%dx%d tilted=%d bands=%zu\n", nx,
                  ny, nz, int(tilted), amp.size());
        }
        std::vector<double> ge, gf, gv;
        // Refuse before the host-side green build: at a large box the
        // replicated mesh costs several GiB per rank, and a bare `cudaMalloc:
        // out of memory` arrives only after tens of GB of host tables and about
        // a minute of single-threaded work.  `setup_replicated` allocates f_gp
        // (8 B), f_rho_r (4 B) and f_rho_fx (8 B) per grid point; keep 10%
        // headroom for the cuFFT work area.
        {
          // cudaMemGetInfo is not permitted while the caller's stream is being
          // captured, and this backend may rebuild its plan inside a capture
          // (the whole evaluation runs there).  Query the capture state first,
          // which is allowed, and skip the refusal when it is unknown.
          size_t free_b = 0, total_b = 0;
          cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
          cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &cap_status);
          const bool capturing = cap_status != cudaStreamCaptureStatusNone;
          if (!capturing) {
            cudaMemGetInfo(&free_b, &total_b);
          }
          const double ng = static_cast<double>(nx) * ny * nz;
          // f_gp (float2, 8 B) + f_rho_r (4) + f_rho_fx (8) per grid point.
          // QuadS adds its half-spectrum buffer (4 B) and the ik force mode the
          // three gradient meshes (12 B) plus their half-spectrum scratch (4
          // B); the old flat 20 counted neither, so a QuadS-ik mesh could pass
          // this check and then fail inside the solve.
          const double per_point =
              20.0 + (is_quads ? 4.0 : 0.0) + (force_mode != 0 ? 16.0 : 0.0);
          const double need = ng * per_point;
          TORCH_CHECK(capturing || static_cast<double>(free_b) >= need * 1.10,
                      "midtown: the replicated mesh needs ",
                      need / 1073741824.0, " GiB of device memory for a ", nx,
                      "x", ny, "x", nz, " grid, but only ",
                      static_cast<double>(free_b) / 1073741824.0,
                      " GiB is free. Use a coarser mesh (a larger "
                      "`pme_spacing` or a less demanding `pme_accuracy`), a "
                      "smaller box, or a distributed backend where the force "
                      "mode allows one.");
        }
        if (tilted) {
          sog_green::build_green_metric(nx, ny, nz, W, amp, bw, spline, ge, gf,
                                        gv);
        } else {
          sog_green::build_green(nx, ny, nz, lx, ly, lz, amp, bw, spline, ge,
                                 gf, gv);
        }
        // The replicated solve reads only the single-precision meshes, so the
        // fp64 set (56 B per grid point) would never be touched.
        sog_gpu_setup_f32(local.state, nx, ny, nz, ge.data(), gf.data(),
                          gv.data());
        local.has_form_a_win = false;
        local.form_a_nth = 0;
        if (local.nx != nx || local.ny != ny || local.nz != nz || local.slab ||
            is_quads) {
          local.graph_mutates_state = false;
        }
        TORCH_CHECK(sog_gpu_replicated_ready(local.state) != 0,
                    "midtown: GPU mesh/cuFFT plan setup failed for ", nx, "x",
                    ny, "x", nz);
        // Form A: replace the Form-B variance subtraction by the exact measured
        // assignment-window symbol (see the Midtown paper).
        //
        // Default: ON at both CubeS2 orders, for every non-tilted mesh.  The
        // variance-subtraction residual dominates the order-4 energy error
        // (18-78x on the same grid) and is small but nonzero at order 6; exact
        // inversion is the reference form and `SOG_MIDTOWN_FORM_A=0/1`
        // overrides.
        const int nord = (spline == SOG_CUBES2_6) ? 6 : 4;
        if (form_a_policy) {
          if (!tilted) {
            const int fa_rc =
                (amp.size() <= 32)
                    ? sog_gpu_update_green_ortho_f32(
                          local.state, lx, ly, lz, static_cast<int>(amp.size()),
                          amp.data(), bw.data(), spline, /*use_form_a=*/1, nth)
                    : sog_gpu_green_form_a(local.state, nord, nth, lx, ly, lz);
            TORCH_CHECK(fa_rc == 0,
                        "midtown: Form-A window symbol failed rc=", fa_rc);
            if (amp.size() <= 32) {
              local.has_form_a_win = true;
              local.form_a_nth = nth;
            }
          } else if (amp.size() <= 32 && !call_capturing) {
            // Precompute <|W(k)|^2> on a tilted warmup as well so capturing a
            // CUDA graph at a tilted cell can dynamically switch to Form A when
            // replaying an orthorhombic cell on the same mesh.
            const int fa_rc =
                sog_gpu_ensure_form_a_window_f32(local.state, spline, nth);
            TORCH_CHECK(fa_rc == 0,
                        "midtown: Form-A window symbol failed rc=", fa_rc);
            local.has_form_a_win = true;
            local.form_a_nth = nth;
          }
        }
        local.form = want_form;
        sog_gpu_set_metric(local.state, Ainv, volume, tilted ? 1 : 0);
        local.nx = nx;
        local.ny = ny;
        local.nz = nz;
        local.spline = spline;
        local.amp = amp;
        local.bw = bw;
        local.tilted = tilted;
        local.slab = false;
        for (int k = 0; k < 9; ++k) {
          local.cell[k] = c[k];
        }
        local.ready = true;
      }
    }

    // ── the midtown solve, device to device ──
    auto d_vpot = torch::empty({count}, double_options);
    auto d_force = torch::empty({3 * count}, double_options);
    torch::Tensor f3;
    const double* d_volume_ptr = nullptr;
    if (use_device_cell) {
      sog_gpu_compute_dev_defer_geom(
          local.state, static_cast<int>(count), c_f.data_ptr<double>(),
          q.data_ptr<double>(), prefactor, spline, /*want_potential=*/1,
          d_force.data_ptr<double>(), d_vpot.data_ptr<double>(),
          static_cast<int>(force_mode));
      TORCH_CHECK(sog_gpu_last_fft_error(local.state) == 0,
                  "midtown replicated cuFFT execution failed with status ",
                  sog_gpu_last_fft_error(local.state));
      f3 = d_force.reshape({count, 3});
      d_volume_ptr = sog_gpu_geom_volume_ptr(local.state);
    } else {
      // A tilted cell runs on the unit cell in fractional coordinates.
      torch::Tensor Ainv_mat;
      torch::Tensor x = c_f;
      if (tilted) {
        Ainv_mat =
            at::from_blob(Ainv, {3, 3}, at::kDouble).clone().to(coord.device());
        // s = r A^{-1} (row vectors): s_d = sum_j r_j (A^{-1})_{j d}.
        x = c_f.matmul(Ainv_mat);
      }
      const double ux = tilted ? 1.0 : lx;
      const double uy = tilted ? 1.0 : ly;
      const double uz = tilted ? 1.0 : lz;
      const double boxlo[3] = {0.0, 0.0, 0.0};
      sog_gpu_compute_dev_defer(
          local.state, static_cast<int>(count), x.data_ptr<double>(), boxlo, ux,
          uy, uz, q.data_ptr<double>(), prefactor, spline,
          /*want_potential=*/1, d_force.data_ptr<double>(),
          d_vpot.data_ptr<double>(), /*self_coeff=*/0.0, /*qsqsum=*/0.0,
          /*remove_self=*/0, static_cast<int>(force_mode));
      TORCH_CHECK(sog_gpu_last_fft_error(local.state) == 0,
                  "midtown replicated cuFFT execution failed with status ",
                  sog_gpu_last_fft_error(local.state));
      auto f_s = d_force.reshape({count, 3});
      // A tilted cell gathers -dE/ds in fractional space; the physical force is
      // F = F_s A^{-T}.
      f3 = tilted ? f_s.matmul(Ainv_mat.transpose(0, 1)) : f_s;
    }
    // The 20 reduction sums stay on the device: the finish kernels read them
    // in place, so no scalar and no copy crosses to the host.
    const double* red = sog_gpu_red_device_ptr(local.state);

    tm.mark("solve");
    // ── outputs, with the conventions of mesh_sum.cu, in two kernels ──
    force.narrow(0, begin, count).copy_(f3);

    auto sums = at::zeros({10}, double_options);
    const int fblocks = std::max(1, static_cast<int>((count + 255) / 256));
    // The energy lands in the output directly: no buffer, no copy.
    double* energy_out = atom_energy.data_ptr<double>() + begin;
    k_midtown_finish1<<<fblocks, 256, 0, stream>>>(
        static_cast<int>(count), d_vpot.data_ptr<double>(),
        f3.data_ptr<double>(), q.data_ptr<double>(), mask_f.data_ptr<bool>(),
        c_f.data_ptr<double>(), prefactor, kernel_zero,
        static_cast<int>(channel), energy_out, sums.data_ptr<double>());
    k_midtown_finish2<<<fblocks, 256, 0, stream>>>(
        static_cast<int>(count), d_vpot.data_ptr<double>(),
        q.data_ptr<double>(), mask_f.data_ptr<bool>(), prefactor, kernel_zero,
        static_cast<int>(channel), sums.data_ptr<double>(),
        csums.data_ptr<double>(), f3.data_ptr<double>(), c_f.data_ptr<double>(),
        red, 0.5 * volume * prefactor, d_volume_ptr,
        charge_gradient.narrow(0, begin, count).data_ptr<float>(),
        atom_virial.narrow(0, begin, count).data_ptr<float>());

    // The frame virial is the sum of the per-node shares belonging to BOTH
    // this frame [begin, begin+count) and this rank's owner slice.
    const int64_t own_lo = std::max<int64_t>(begin, owner_begin);
    const int64_t own_hi =
        std::min<int64_t>(begin + count, owner_begin + owner_count);
    if (own_hi > own_lo) {
      virial.narrow(0, f, 1).copy_(
          atom_virial.narrow(0, own_lo, own_hi - own_lo)
              .to(torch::kFloat64)
              .sum(0)
              .reshape({1, 9})
              .to(at::kFloat));
    }

    tm.mark("finish");
    begin += count;
  }
  tm.mark("postloop");
  // The caller keeps only the nodes this rank owns.
  //
  // The flush is NOT part of the ownership branch: with np > 1 every rank owns
  // a slice, so gating the report on "this rank owns the whole frame" meant the
  // timer printed nothing exactly where the per-step cost matters.  flush()
  // itself already throttles to one report per 50 calls.
  CpuTimer::flush();
  if (owner_begin == 0 && owner_count == n) {
    return {atom_energy, charge_gradient, force, atom_virial, virial};
  }
  auto cut = [&](const torch::Tensor& t) {
    return t.narrow(0, owner_begin, owner_count).contiguous();
  };
  return {cut(atom_energy), cut(charge_gradient), cut(force), cut(atom_virial),
          virial};
}

// The distributed solve: every rank spreads only its own atoms into the full
// mesh, the meshes are summed over the ranks, and then each rank runs the
// transform and gathers its own atoms.  The mesh itself is still replicated
// (one full grid per rank); what is distributed is the particle work.
ChargeSumOutputs midtown_sum_local(const torch::Tensor& coord,
                                   const torch::Tensor& charge,
                                   const torch::Tensor& node_mask,
                                   const torch::Tensor& n_node_per_frame,
                                   const torch::Tensor& total_charge,
                                   const torch::Tensor& box,
                                   const torch::Tensor& coefficient,
                                   int64_t kernel,
                                   int64_t channel,
                                   double prefactor,
                                   int64_t order,
                                   double spacing,
                                   const torch::Tensor* communicator) {
  TORCH_CHECK(!form_a_requested(),
              "midtown: SOG_MIDTOWN_FORM_A is implemented on the replicated "
              "solve only; unset it for the local-spread path");
  TORCH_CHECK(kernel == kSog,
              "the midtown mesh backend evaluates the SOG kernel only");
  TORCH_CHECK(charge.size(1) == 1,
              "the midtown mesh backend supports one channel");
  TORCH_CHECK(channel == -1 || channel == 0,
              "the midtown mesh backend supports a constraint on channel 0");
  TORCH_CHECK(n_node_per_frame.size(0) == 1,
              "the distributed midtown backend takes one frame");
  const int64_t total_rows = coord.size(0);
  const int64_t count = n_node_per_frame.to(at::kCPU).item<int64_t>();
  const bool local_count_ok = (count >= 0 && count <= total_rows);
  const bool all_counts_ok =
      deepmd::long_range::domain_allreduce_and(*communicator, local_count_ok);
  TORCH_CHECK(all_counts_ok,
              "midtown local: invalid n_node_per_frame on at least one rank "
              "(this rank has count=",
              count, ", coord rows=", total_rows, ")");
  if (std::getenv("SOG_MIDTOWN_DEBUG") != nullptr) {
    std::fprintf(stderr, "[slab] count=%lld\n", static_cast<long long>(count));
  }

  const bool coef_host = coefficient.device().is_cpu();
  torch::Tensor coef_h =
      coef_host ? coefficient.detach().flatten().contiguous()
                : coefficient.detach().flatten().to(at::kCPU).contiguous();
  const double* pk = coef_h.data_ptr<double>();
  const int64_t bands = coefficient.size(0) / 2;
  std::vector<double> amp(bands), bw(bands);
  double kernel_zero = 0.0;
  for (int64_t m = 0; m < bands; ++m) {
    const double a = pk[m];
    const double rate = pk[bands + m];
    TORCH_CHECK(rate > 0.0, "the midtown mesh backend needs positive rates");
    const double sigma_sq = 1.0 / (2.0 * rate * kLn2);
    bw[m] = sigma_sq;
    amp[m] = a * std::pow(kTwoPi * sigma_sq, 1.5);
    kernel_zero += a;
  }
  TORCH_CHECK(total_charge.device().is_cuda(),
              "the midtown mesh backend reads the total charge on the device");
  const double* qtot = total_charge.data_ptr<double>();
  const int spline = midtown_spline(order);

  torch::Tensor cells = box.detach().to(at::kCPU).to(at::kDouble).contiguous();
  const double* c = cells.data_ptr<double>();
  const bool tilted = std::fabs(c[1]) >= 1e-12 || std::fabs(c[2]) >= 1e-12 ||
                      std::fabs(c[3]) >= 1e-12 || std::fabs(c[5]) >= 1e-12 ||
                      std::fabs(c[6]) >= 1e-12 || std::fabs(c[7]) >= 1e-12;
  TORCH_CHECK(!tilted,
              "the distributed midtown backend supports orthogonal cells only");
  const double lx = c[0], ly = c[4], lz = c[8];
  const double volume = lx * ly * lz;

  const auto double_options = coord.options().dtype(at::kDouble);
  const auto float_options = charge.options().dtype(at::kFloat);
  auto atom_energy = torch::zeros({total_rows, 1}, double_options);
  auto charge_gradient = torch::zeros({total_rows, 1}, float_options);
  auto force = torch::zeros({total_rows, 3}, float_options);
  auto atom_virial = torch::zeros({total_rows, 9}, float_options);
  auto virial = torch::zeros({1, 9}, float_options);

  cudaStream_t local_stream = at::cuda::getCurrentCUDAStream();
  sog_gpu_set_stream(local_stream);

  auto mask_f = node_mask.narrow(0, 0, count);
  auto raw = charge.narrow(0, 0, count).select(1, 0);
  auto q = at::empty({count}, double_options);
  auto csums = at::zeros({2}, double_options);
  const int qblocks = std::max(1, static_cast<int>((count + 255) / 256));
  if (count > 0) {
    k_midtown_charges1<<<qblocks, 256, 0, local_stream>>>(
        static_cast<int>(count), raw.data_ptr<float>(), mask_f.data_ptr<bool>(),
        q.data_ptr<double>(), csums.data_ptr<double>());
  }
  // The uniform constraint of the operator is a property of the whole frame,
  // not of this rank's slice: shifting each rank to neutrality on its own
  // changes the charges by a different constant per rank.
  csums.copy_(sum_over_domains(*communicator, csums));
  if (count > 0) {
    k_midtown_charges2<<<qblocks, 256, 0, local_stream>>>(
        static_cast<int>(count), mask_f.data_ptr<bool>(),
        csums.data_ptr<double>(), qtot, static_cast<int>(channel),
        q.data_ptr<double>());
  }
  auto count_d = csums.narrow(0, 0, 1).clamp_min(1.0);

  std::lock_guard<std::mutex> lock(midtown_mutex());
  const int cur_dev = coord.device().index();
  MidtownState& local = midtown_state(cur_dev);
  if (local.state == nullptr) {
    local.state = sog_gpu_create();
    TORCH_CHECK(local.state != nullptr, "midtown: sog_gpu_create failed");
  }
  MidtownDoneEventGuard done_guard(local, local_stream, cur_dev,
                                   /*capturing=*/false);
  const int nx = midtown_axis(lx, spacing);
  const int ny = midtown_axis(ly, spacing);
  const int nz = midtown_axis(lz, spacing);
  // Reuse the green tables only when the cell matches exactly, avoiding
  // history-dependent energy/virial drift in variable-cell runs while keeping
  // full reuse for fixed-cell trajectories.
  (void)lx;
  bool same_cell = local.ready;
  if (same_cell) {
    for (int k = 0; k < 9; ++k) {
      if (local.cell[k] != c[k]) {
        same_cell = false;
        break;
      }
    }
  }
  const bool same = local.ready && !local.slab && local.form == 0 &&
                    local.nx == nx && local.ny == ny && local.nz == nz &&
                    local.spline == spline && local.amp == amp &&
                    local.bw == bw && !local.tilted && same_cell;
  if (!same) {
    local.ready = false;
    static const double kZero[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<double> ge, gf, gv;
    sog_green::build_green(nx, ny, nz, lx, ly, lz, amp, bw, spline, ge, gf, gv);
    // Local spread runs sog_gpu_solve_f, i.e. the single-precision meshes.
    sog_gpu_setup_f32(local.state, nx, ny, nz, ge.data(), gf.data(), gv.data());
    local.has_form_a_win = false;
    local.form_a_nth = 0;
    local.graph_mutates_state = false;
    TORCH_CHECK(sog_gpu_replicated_ready(local.state) != 0,
                "midtown local: GPU mesh/cuFFT plan setup failed for ", nx, "x",
                ny, "x", nz);
    sog_gpu_set_metric(local.state, kZero, volume, 0);
    local.form = 0;
    local.nx = nx;
    local.ny = ny;
    local.nz = nz;
    local.spline = spline;
    local.amp = amp;
    local.bw = bw;
    local.tilted = false;
    local.slab = false;
    for (int k = 0; k < 9; ++k) {
      local.cell[k] = c[k];
    }
    local.ready = true;
  }

  auto c_f = coord.narrow(0, 0, count);
  auto d_vpot = torch::empty({count}, double_options);
  auto d_force = torch::empty({3 * count}, double_options);
  const double boxlo[3] = {0.0, 0.0, 0.0};
  sog_gpu_spread_f(local.state, static_cast<int>(count), c_f.data_ptr<double>(),
                   boxlo, lx, ly, lz, q.data_ptr<double>(),
                   (double)(nx * ny * nz) / volume, spline);
  sog_gpu_fx_to_real(local.state);
  {
    const int64_t ng = int64_t{nx} * ny * nz;
    auto real = at::from_blob(sog_gpu_real_device_ptr(local.state), {ng},
                              float_options);
    // The density is float32 and grid-sized: it stays on the device when the
    // MPI library reads device memory.  The float64 allgather it used to take
    // moved 8 bytes per grid point through the host on every step.
    const bool red_dbg = (std::getenv("SOG_DIST_CPU") != nullptr);
    auto t0 = std::chrono::steady_clock::now();
    real.copy_(sum_over_domains_f32(*communicator, real));
    if (red_dbg) {
      cudaDeviceSynchronize();
      auto t1 = std::chrono::steady_clock::now();
      fprintf(stderr, "[dist] density reduce %.2f ms\n",
              std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
  }
  sog_gpu_solve_f(local.state, static_cast<int>(count), c_f.data_ptr<double>(),
                  boxlo, lx, ly, lz, q.data_ptr<double>(), prefactor,
                  /*want_pot=*/1, /*density_ready=*/1,
                  d_force.data_ptr<double>(), d_vpot.data_ptr<double>(),
                  spline);
  TORCH_CHECK(sog_gpu_last_fft_error(local.state) == 0,
              "midtown local-spread cuFFT execution failed with status ",
              sog_gpu_last_fft_error(local.state));
  // red[0..6] comes from the k-space pass over the SUMMED density, so it is
  // already the whole frame's energy and virial; summing it again would double
  // it (it is a mode sum, not an atom sum).
  auto red_dev =
      at::from_blob(sog_gpu_red_device_ptr(local.state), {20}, double_options);

  auto f_s = d_force.reshape({count, 3});
  if (count > 0) {
    force.narrow(0, 0, count).copy_(f_s);
  }
  auto sums = at::zeros({10}, double_options);
  auto energy_f = at::empty({count}, double_options);
  const int fblocks = std::max(1, static_cast<int>((count + 255) / 256));
  if (count > 0) {
    k_midtown_finish1<<<fblocks, 256, 0, local_stream>>>(
        static_cast<int>(count), d_vpot.data_ptr<double>(),
        f_s.data_ptr<double>(), q.data_ptr<double>(), mask_f.data_ptr<bool>(),
        c_f.data_ptr<double>(), prefactor, kernel_zero,
        static_cast<int>(channel), energy_f.data_ptr<double>(),
        sums.data_ptr<double>());
  }
  // The frame sums (the constrained-channel potential sum and the nine moment
  // sums) are what finish2 shares over the charged nodes, so they are global.
  sums.copy_(sum_over_domains(*communicator, sums));
  auto red = red_dev.clone();
  auto vscale = red.narrow(0, 1, 6) * (0.5 * volume * prefactor);
  if (count > 0) {
    k_midtown_finish2<<<fblocks, 256, 0, local_stream>>>(
        static_cast<int>(count), d_vpot.data_ptr<double>(),
        q.data_ptr<double>(), mask_f.data_ptr<bool>(), prefactor, kernel_zero,
        static_cast<int>(channel), sums.data_ptr<double>(),
        count_d.data_ptr<double>(), f_s.data_ptr<double>(),
        c_f.data_ptr<double>(), red.data_ptr<double>(),
        0.5 * volume * prefactor, nullptr,
        charge_gradient.narrow(0, 0, count).data_ptr<float>(),
        atom_virial.narrow(0, 0, count).data_ptr<float>());
    atom_energy.narrow(0, 0, count).copy_(energy_f.reshape({count, 1}));
    // The frame virial is the sum of the per-node shares of this rank; the
    // ranks add up to W (ops.cc).
    // The frame virial sums one share per node. At 1.1M atoms a float32
    // reduction loses a few atm of pressure, so reduce in fp64 and cast back.
    virial.copy_(atom_virial.narrow(0, 0, count)
                     .to(torch::kFloat64)
                     .sum(0)
                     .reshape({1, 9}));
  }
  return {atom_energy, charge_gradient, force, atom_virial, virial};
}

// ── Slab (z-decomposed) distributed solve ────────────────────────────────
// Each rank holds nz/np planes of the mesh plus a ghost margin, spreads only
// its own atoms, and the transform is a two-transpose 3-D FFT: (x,y) FFT on
// the z-slab, an all-to-all into y-pencils, the z FFT, the green multiply, and
// the same two transposes back.  With NCCL every buffer between the messages
// stays on the device.  Memory is 1/np of the replicated path; the density
// never crosses a rank boundary at all (unlike the local-spread variant, which
// sums the whole mesh).
namespace {

// NCCL bring-up: rank 0 makes the unique id and every rank receives it.
// Reuse requires matching MPI communicator identity (same group and rank
// ordering via MPI_Comm_compare), rank, size, and CUDA device.
bool ensure_nccl(const torch::Tensor& communicator, int np, int me) {
  static int done_np = -1;
  static int done_me = -1;
  static int done_dev = -1;
  int cur_dev = -1;
  cudaGetDevice(&cur_dev);
  const bool local_hit =
      (done_np == np && done_me == me && done_dev == cur_dev &&
       sog_gpu_nccl_ok() != 0 &&
       deepmd::long_range::domain_comm_matches_cached(communicator));
  // Cache reuse must be a collective decision across the MPI communicator: if
  // even one rank misses (e.g. switched CUDA devices), every rank must rebuild
  // the NCCL communicator together rather than letting hit ranks skip
  // MPI_Bcast.
  if (deepmd::long_range::domain_allreduce_and(communicator, local_hit)) {
    return true;
  }
  // Invalidate cached metadata before attempting replacement so a failed init
  // after retiring an old handle can never look reusable on a later switch
  // back to the previous communicator.
  done_np = -1;
  done_me = -1;
  done_dev = -1;
  const bool tr = std::getenv("SOG_SLAB_TRACE") != nullptr;
  if (tr) {
    fprintf(stderr, "[slab] nccl: probing\n");
  }
  // Agree on NCCL availability (including SOG_NCCL=0 opt-out) across all ranks
  // before returning or entering broadcast_bytes so heterogeneous nodes never
  // hang inside MPI_Bcast or ncclCommInitRank.
  const char* nccl_env = std::getenv("SOG_NCCL");
  const bool nccl_enabled = (nccl_env == nullptr || std::atoi(nccl_env) != 0);
  const bool all_avail = deepmd::long_range::domain_allreduce_and(
      communicator, nccl_enabled && sog_gpu_nccl_available() != 0);
  if (!all_avail) {
    return false;
  }
  if (tr) {
    fprintf(stderr, "[slab] nccl: available\n");
  }
  char id[128] = {0};
  int id_ok = 1;
  if (me == 0) {
    id_ok = (sog_gpu_nccl_get_id(id) == 0) ? 1 : 0;
  }
  // Broadcast rank-0 status to all ranks before raising an error so non-root
  // ranks never deadlock waiting on the ID broadcast.
  broadcast_bytes(communicator, &id_ok, sizeof(id_ok));
  TORCH_CHECK(id_ok == 1, "midtown slab: ncclGetUniqueId failed");
  if (tr) {
    fprintf(stderr, "[slab] nccl: id made\n");
  }
  broadcast_bytes(communicator, id, 128);
  if (tr) {
    fprintf(stderr, "[slab] nccl: id broadcast\n");
  }
  // The communicator has a device-memory price and it is charged whether or not
  // the mesh is large enough to need the slab, so report it next to the mesh
  // accounting (SOG_DIST_DEBUG prints that one).
  size_t free_before = 0, total_gpu = 0;
  const bool mem = std::getenv("SOG_DIST_DEBUG") != nullptr;
  if (mem) {
    cudaMemGetInfo(&free_before, &total_gpu);
  }
  const bool init_ok = (sog_gpu_nccl_init(np, me, id) == 0);
  TORCH_CHECK(deepmd::long_range::domain_allreduce_and(communicator, init_ok),
              "midtown slab: ncclCommInitRank failed on at least one rank");
  if (mem) {
    size_t free_after = 0, t2 = 0;
    cudaMemGetInfo(&free_after, &t2);
    fprintf(stderr, "[sog-mem] nccl comm (np=%d rank=%d): %.1f MiB\n", np, me,
            (double)(free_before - free_after) / 1048576.0);
    fflush(stderr);
  }
  if (tr) {
    fprintf(stderr, "[slab] nccl: comm ready\n");
  }
  deepmd::long_range::domain_comm_record_cached(communicator);
  done_np = np;
  done_me = me;
  done_dev = cur_dev;
  return true;
}

thread_local int64_t g_slab_node_count_hint = -1;

}  // namespace

ScopedSlabNodeCountHint::ScopedSlabNodeCountHint(int64_t count)
    : prev_(g_slab_node_count_hint) {
  g_slab_node_count_hint = count;
}

ScopedSlabNodeCountHint::~ScopedSlabNodeCountHint() {
  g_slab_node_count_hint = prev_;
}

ChargeSumOutputs midtown_sum_slab(const torch::Tensor& coord,
                                  const torch::Tensor& charge,
                                  const torch::Tensor& node_mask,
                                  const torch::Tensor& n_node_per_frame,
                                  const torch::Tensor& total_charge,
                                  const torch::Tensor& box,
                                  const torch::Tensor& coefficient,
                                  int64_t kernel,
                                  int64_t channel,
                                  double prefactor,
                                  int64_t order,
                                  double spacing,
                                  const torch::Tensor* communicator,
                                  bool quads,
                                  bool bspline,
                                  int64_t force_mode) {
  TORCH_CHECK(kernel == kSog,
              "the slab midtown backend evaluates the SOG kernel only");
  TORCH_CHECK(charge.size(1) == 1,
              "the slab midtown backend supports one channel");
  TORCH_CHECK(channel == -1 || channel == 0,
              "the slab midtown backend supports a constraint on channel 0");
  TORCH_CHECK(n_node_per_frame.size(0) == 1,
              "the slab midtown backend takes one frame");
  const int64_t total_rows = coord.size(0);
  int64_t count = 0;
  // Collective branch: callers using ScopedSlabNodeCountHint MUST opt in
  // uniformly across all ranks in *communicator so every rank either skips or
  // executes domain_allreduce_and together (see charge_sum.h).
  if (g_slab_node_count_hint >= 0 && g_slab_node_count_hint == total_rows) {
    count = g_slab_node_count_hint;
  } else {
    count = n_node_per_frame.device().is_cpu()
                ? n_node_per_frame.item<int64_t>()
                : n_node_per_frame.to(at::kCPU).item<int64_t>();
    const bool local_count_ok = (count >= 0 && count <= total_rows);
    const bool all_counts_ok =
        deepmd::long_range::domain_allreduce_and(*communicator, local_count_ok);
    TORCH_CHECK(all_counts_ok,
                "midtown slab: invalid n_node_per_frame on at least one rank "
                "(this rank has count=",
                count, ", coord rows=", total_rows, ")");
  }

  torch::Tensor cells = box.detach().to(at::kCPU).to(at::kDouble).contiguous();
  const double* c = cells.data_ptr<double>();
  const bool tilted = std::fabs(c[1]) >= 1e-12 || std::fabs(c[2]) >= 1e-12 ||
                      std::fabs(c[3]) >= 1e-12 || std::fabs(c[5]) >= 1e-12 ||
                      std::fabs(c[6]) >= 1e-12 || std::fabs(c[7]) >= 1e-12;
  TORCH_CHECK(!tilted,
              "the slab midtown backend supports orthogonal cells only");
  const double lx = c[0], ly = c[4], lz = c[8];
  const double volume = lx * ly * lz;
  TORCH_CHECK(!bspline || (order == 4 || order == 5 || order == 6),
              "the slab B-spline backend supports order 4, 5 or 6, got ",
              order);
  const int spline =
      bspline ? (order == 6 ? SOG_BSPLINE_6
                            : (order == 5 ? SOG_BSPLINE_5 : SOG_BSPLINE_4))
              : midtown_spline(order, quads);

  const int np = deepmd::long_range::domain_count(*communicator);
  const int me = deepmd::long_range::domain_rank(*communicator);
  auto TR = []() { return std::getenv("SOG_SLAB_TRACE") != nullptr; };
  if (TR()) {
    fprintf(stderr, "[slab] enter np=%d me=%d\n", np, me);
  }
  // Check minimum slab thickness across all ranks identically BEFORE any
  // NCCL/MPI collective so every rank rejects a thin slab together without
  // hanging other ranks.
  const int nx = midtown_axis(lx, spacing);
  const int ny = midtown_axis(ly, spacing);
  const int nz = midtown_axis(lz, spacing);
  const int gh = bspline ? static_cast<int>(order) : ((order == 6) ? 6 : 4);
  const int min_zl = nz / np;
  TORCH_CHECK(min_zl >= gh, "midtown slab: min slab thickness nz/np = ", min_zl,
              " is thinner than the stencil (", gh,
              "); use fewer ranks or a finer grid");
  // Bind all slab CUDA kernels, cuFFT plans, and NCCL collectives to the
  // caller's current ATen CUDA stream so ATen ops, raw CUDA kernels, and NCCL
  // execute in strict order on one stream.
  cudaStream_t slab_stream = at::cuda::getCurrentCUDAStream();
  sog_gpu_set_stream(slab_stream);
  // NCCL only moves the transposed blocks BETWEEN ranks.  At np=1 both
  // all-to-alls are an identity permutation and the accumulator sum is already
  // complete, so no communicator is created and the backend runs without
  // libnccl.
  const bool use_nccl = (np > 1);
  if (use_nccl) {
    TORCH_CHECK(ensure_nccl(*communicator, np, me),
                "the slab midtown backend needs NCCL for more than one rank "
                "(libnccl.so.2, or the CUDA wheel's nvidia/nccl)");
  }

  const int zlo = me * nz / np, zhi = (me + 1) * nz / np - 1;
  const int ZL = zhi - zlo + 1;
  const int ylo = me * ny / np, YL = (me + 1) * ny / np - ylo;
  // full_brick: the atom decomposition is NOT rank == z-slab, so a rank owns
  // atoms at any z.  Every rank then spreads into a full-height brick and the
  // density/potential are made global with one device all-reduce each; the
  // transforms below still work on this rank's nz/np z-slab, so the mesh
  // memory and the collective traffic of the transposes are unchanged.  The
  // trade is the spread brick: it holds all nz planes (+ghosts) instead of
  // ZL, i.e. the full mesh rather than 1/np of it.
  //
  // Selected automatically when a single z band owns the box (np == 1), or
  // forced with SOG_MIDTOWN_FULLBRICK=1 for a processor grid that splits x
  // and/or y (the LAMMPS default).  Without the force the z-band guard below
  // rejects such a grid rather than silently spreading atoms onto the wrong
  // slab.
  const char* fb_env = std::getenv("SOG_MIDTOWN_FULLBRICK");
  const bool full_brick =
      (ZL == nz) || (fb_env != nullptr && std::atoi(fb_env) != 0);
  const int zb_lo = full_brick ? -gh : zlo - gh;
  const int zb_hi = full_brick ? nz - 1 + gh : zhi + gh;
  const int ZB = full_brick ? nz + 2 * gh : ZL + 2 * gh;
  const int zoff = zlo - zb_lo;
  const size_t plane = (size_t)nx * ny;
  const double scaleinv = 1.0 / (double)((size_t)nx * ny * nz);
  const double rho_scale = (double)((size_t)nx * ny * nz) / volume;

  const auto float_options = charge.options().dtype(at::kFloat);
  const auto double_options = coord.options().dtype(at::kDouble);

  std::lock_guard<std::mutex> lock(midtown_mutex());
  const int cur_dev = coord.device().index();
  MidtownState& local = midtown_state(cur_dev);
  if (local.state == nullptr) {
    local.state = sog_gpu_create();
    TORCH_CHECK(local.state != nullptr, "midtown: sog_gpu_create failed");
  }
  MidtownDoneEventGuard done_guard(local, slab_stream, cur_dev,
                                   /*capturing=*/false);

  // Decode SOG kernel coefficients on the host, reusing the cached host vector
  // when ``coefficient`` points to the same unmodified TensorImpl.
  {
    auto locked =
        local.coef_impl.has_value()
            ? local.coef_impl->lock()
            : c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>();
    const bool coef_hit =
        locked && locked.get() == coefficient.unsafeGetTensorImpl() &&
        local.coef_ptr == coefficient.data_ptr() &&
        local.coef_numel == coefficient.numel() &&
        local.coef_version == coefficient._version() && !local.coef_amp.empty();
    if (!coef_hit) {
      torch::Tensor coef_h =
          coefficient.device().is_cpu()
              ? coefficient.detach().flatten().contiguous()
              : coefficient.detach().flatten().to(at::kCPU).contiguous();
      const double* pk = coef_h.data_ptr<double>();
      const int64_t bands = coefficient.size(0) / 2;
      std::vector<double> amp_new(bands), bw_new(bands);
      double kz = 0.0;
      for (int64_t m = 0; m < bands; ++m) {
        const double rate = pk[bands + m];
        TORCH_CHECK(rate > 0.0,
                    "the midtown mesh backend needs positive rates");
        const double sigma_sq = 1.0 / (2.0 * rate * kLn2);
        bw_new[m] = sigma_sq;
        amp_new[m] = pk[m] * std::pow(kTwoPi * sigma_sq, 1.5);
        kz += pk[m];
      }
      local.coef_impl.emplace(coefficient.getIntrusivePtr());
      local.coef_ptr = coefficient.data_ptr();
      local.coef_numel = coefficient.numel();
      local.coef_version = coefficient._version();
      local.coef_amp = std::move(amp_new);
      local.coef_bw = std::move(bw_new);
      local.coef_kernel_zero = kz;
    }
  }
  const std::vector<double>& amp = local.coef_amp;
  const std::vector<double>& bw = local.coef_bw;
  const double kernel_zero = local.coef_kernel_zero;

  // Green tables: rebuilt whenever the cell changes, as in the replicated
  // path, and sliced to this rank's y-pencils.
  bool same_cell = local.ready;
  if (same_cell) {
    for (int k = 0; k < 9; ++k) {
      if (local.cell[k] != c[k]) {
        same_cell = false;
        break;
      }
    }
  }
  const bool is_quads = (spline == SOG_QUADS_4 || spline == SOG_QUADS_6);
  const bool is_bspline = (spline >= 200);
  const char* fa_env_slab = std::getenv("SOG_MIDTOWN_FORM_A");
  const int want_form =
      (is_quads || is_bspline ||
       (fa_env_slab != nullptr ? std::atoi(fa_env_slab) != 0 : true))
          ? 1
          : 0;
  // Only the CubeS2 Form A needs the measured window; QuadS inverts its window
  // exactly and B-spline inverts its assignment factor exactly, both inside
  // build_green_slab_half.
  const bool use_window = (!is_quads && !is_bspline && want_form == 1);
  const bool same = local.ready && local.slab && local.form == want_form &&
                    local.nx == nx && local.ny == ny && local.nz == nz &&
                    local.spline == spline && local.amp == amp &&
                    local.bw == bw && local.slab_ylo == ylo &&
                    local.slab_YL == YL && same_cell;
  if (!same) {
    local.ready = false;
    // The slab tables are the COMPACT x half-spectrum (Nh = nx/2+1) of this
    // rank's y-slice, laid out as kh + Nh*(iyl + YL*iz) -- exactly the index
    // k_green_pencil reads.  Building the full x table and slicing it with an
    // x-stride of nx instead makes the kernel read a value belonging to another
    // (kh, iy, iz) cell, which silently produces a plausible but wrong solve.
    //
    // Form A (CubeS2): measure the assignment window <|W|^2> on the full grid
    // (self-contained, temporary full-grid plan) and hand it to the builder,
    // which then divides the Form-B slice by D*<|W|^2>.  The window is a global
    // property, identical on every rank, so no communication is needed.
    std::vector<double> window;
    const double* window_ptr = nullptr;
    if (use_window) {
      const size_t nw = (size_t)(nx / 2 + 1) * ny * nz;
      window.resize(nw);
      const int nord = (spline == SOG_CUBES2_6) ? 6 : 4;
      const char* nth_env = std::getenv("SOG_MIDTOWN_FORM_A_NTH");
      const int nth = std::max(1, nth_env ? std::atoi(nth_env) : 8);
      const int rc = sog_gpu_measure_window(nx, ny, nz, nord, nth, lx, ly, lz,
                                            window.data());
      TORCH_CHECK(rc == 0,
                  "midtown slab: Form-A window measurement failed rc=", rc);
      window_ptr = window.data();
    }
    std::vector<double> sge, sgf, sgv;
    sog_green::build_green_slab_half(nx, ny, nz, lx, ly, lz, amp, bw, spline,
                                     ylo, YL, sge, sgf, sgv, window_ptr);
    const size_t gn = (size_t)(nx / 2 + 1) * YL * nz;
    TORCH_CHECK(sge.size() == gn, "midtown slab: green table size mismatch");
    sog_gpu_setup_slab(local.state, nx, ny, nz, YL, ZL, sge.data(), sgv.data(),
                       gn);
    local.has_form_a_win = false;
    local.form_a_nth = 0;
    local.graph_mutates_state = false;
    local.nx = nx;
    local.ny = ny;
    local.nz = nz;
    local.spline = spline;
    local.amp = amp;
    local.bw = bw;
    local.slab = true;
    local.form = want_form;
    local.slab_ylo = ylo;
    local.slab_YL = YL;
    for (int k = 0; k < 9; ++k) {
      local.cell[k] = c[k];
    }
    local.ready = true;
  }
  TORCH_CHECK(sog_gpu_slab_setup(local.state, nx, ny, nz, ZL, YL) == 0,
              "midtown slab: the cuFFT plans failed");

  // Charges, with the frame-wide uniform constraint.
  auto mask_f = node_mask.narrow(0, 0, count);
  auto raw = charge.narrow(0, 0, count).select(1, 0);
  auto q = at::empty({count}, double_options);
  auto csums = at::zeros({2}, double_options);
  const int qblocks = std::max(1, static_cast<int>((count + 255) / 256));
  if (count > 0) {
    k_midtown_charges1<<<qblocks, 256, 0, slab_stream>>>(
        static_cast<int>(count), raw.data_ptr<float>(), mask_f.data_ptr<bool>(),
        q.data_ptr<double>(), csums.data_ptr<double>());
  }
  if (use_nccl) {
    TORCH_CHECK(sog_gpu_nccl_allreduce_dev(csums.data_ptr<double>(), 2) == 0,
                "midtown slab: NCCL charge-sum all-reduce failed");
  } else {
    csums.copy_(sum_over_domains(*communicator, csums));
  }
  const double* qtot = total_charge.data_ptr<double>();
  if (count > 0) {
    k_midtown_charges2<<<qblocks, 256, 0, slab_stream>>>(
        static_cast<int>(count), mask_f.data_ptr<bool>(),
        csums.data_ptr<double>(), qtot, static_cast<int>(channel),
        q.data_ptr<double>());
  }

  auto c_f = coord.narrow(0, 0, count);
  const double boxlo[3] = {0.0, 0.0, 0.0};
  const int prev = (me + np - 1) % np, next = (me + 1) % np;

  // Stage timing (SOG_SLAB_TIME=1).  Events rather than wall-clock: almost
  // every stage enqueues asynchronously, so only the last one would be honest.
  const bool tim = std::getenv("SOG_SLAB_TIME") != nullptr;
  static cudaEvent_t ev[11];
  static bool ev_ready = false;
  if (tim && !ev_ready) {
    for (int i = 0; i < 11; ++i) {
      cudaEventCreate(&ev[i]);
    }
    ev_ready = true;
  }
  struct StageClock {
    bool on;
    cudaEvent_t* e;
  } clock{tim, ev};
  auto mark = [&](int i) {
    if (clock.on) {
      cudaEventRecord(clock.e[i], slab_stream);
    }
  };
  // The mesh is split by MPI rank, which is only correct when the framework's
  // atom decomposition is 1 x 1 x np (rank == z slab).  Without this check a
  // rank that owns atoms anywhere in the box spreads them onto its own slab and
  // the solve silently returns a plausible-looking wrong number.  Ghost atoms
  // carry q == 0 and are skipped: a rank's ghosts span the whole box.
  //
  // Checked once per (np, nz): the decomposition is a property of the caller,
  // not of the frame, so a per-call check only costs three device->host syncs
  // and a scalar loop over every atom -- which measured 0.25 ms of a 1.0 ms
  // call before it was hoisted.  The bounds (not the atoms) are what a
  // mis-decomposed run violates, and it violates them on its first frame.
  if (np > 1 && !full_brick) {
    static int checked_np = -1, checked_nz = -1;
    if (checked_np != np || checked_nz != nz) {
      // Device side: only two integers come back, in one sync.
      torch::Tensor sel = mask_f & (q != 0.0);
      const bool any = sel.any().item<bool>();
      if (any) {
        torch::Tensor zs = c_f.select(1, 2).masked_select(sel);
        const double zmin = zs.min().item<double>() / lz * nz;
        const double zmax = zs.max().item<double>() / lz * nz;
        // Compare against the CONTINUOUS z-subdomain [me*nz/np, (me+1)*nz/np],
        // not the mesh slab, so this only fires for a decomposition that does
        // not split z at all (one grid cell of tolerance covers the rounding).
        const double zgb = static_cast<double>(me) * nz / np;
        const double zgt = static_cast<double>(me + 1) * nz / np;
        TORCH_CHECK(zmin >= zgb - 1.0 && zmax <= zgt + 1.0,
                    "midtown slab: rank ", me, " owns atoms spanning z-grid [",
                    zmin, ", ", zmax, "] but its slab is [", zlo, ", ", zhi,
                    "]. The distributed solver needs the framework's processor "
                    "grid to be 1 x 1 x nprocs (rank == z slab).");
      }
      checked_np = np;
      checked_nz = nz;
    }
  }

  if (TR()) {
    fprintf(stderr,
            "[slab] setup done n=%d,%d,%d ZL=%d YL=%d gh=%d ZB=%d zoff=%d\n",
            nx, ny, nz, ZL, YL, gh, ZB, zoff);
  }
  mark(0);  // start: everything above is setup, charged to no stage
  sog_gpu_spread_brick_dev_ptr(local.state, static_cast<int>(count),
                               c_f.data_ptr<double>(), boxlo, lx, ly, lz,
                               q.data_ptr<double>(), rho_scale, spline, nx, ny,
                               nz, 0, nx - 1, 0, ny - 1, zb_lo, zb_hi);
  if (full_brick) {
    // No z neighbour: the ghost planes are periodic images inside this rank's
    // own full-height brick.  Fold them first, then sum the bricks across
    // ranks so every rank holds the GLOBAL density.  The 2^40 integers add
    // exactly, so the global mesh is independent of the reduction order and of
    // the atom decomposition.
    for (int j = 0; j < gh; ++j) {
      sog_gpu_brick_add_planes(local.state, plane * (size_t)j,
                               plane * (size_t)(nz + j), plane);
      sog_gpu_brick_add_planes(local.state, plane * (size_t)(nz + gh + j),
                               plane * (size_t)(gh + j), plane);
    }
    if (np > 1) {
      TORCH_CHECK(sog_gpu_brick_allreduce_fx(local.state, plane * (size_t)gh,
                                             plane * (size_t)nz) == 0,
                  "midtown slab: full-brick density all-reduce failed");
    }
  } else {
    TORCH_CHECK(sog_gpu_nccl_halo_rev(local.state, prev, next, plane, zoff, ZL,
                                      gh, gh) == 0,
                "midtown slab: NCCL reverse halo failed");
  }

  mark(1);  // spread + reverse halo
  if (TR()) {
    fprintf(stderr, "[slab] spread+halo_rev done\n");
  }
  std::vector<int> scnt(np), sdisp(np), rcnt(np), rdisp(np);
  const int Nh = nx / 2 + 1;
  for (int d = 0; d < np; ++d) {
    scnt[d] = Nh * ((d + 1) * ny / np - d * ny / np) * ZL * 2;
  }
  for (int r = 0; r < np; ++r) {
    rcnt[r] = Nh * YL * ((r + 1) * nz / np - r * nz / np) * 2;
  }
  sdisp[0] = 0;
  for (int d = 1; d < np; ++d) {
    sdisp[d] = sdisp[d - 1] + scnt[d - 1];
  }
  rdisp[0] = 0;
  for (int r = 1; r < np; ++r) {
    rdisp[r] = rdisp[r - 1] + rcnt[r - 1];
  }

  if (TR()) {
    fprintf(stderr, "[slab] counts done\n");
  }
  TORCH_CHECK(sog_gpu_slab_xyfft_pack_brick_dev(local.state, nx, ny, nz, ZL, np,
                                                zoff) == 0,
              "midtown slab: (x,y) FFT + pack failed");
  mark(2);  // (x,y) FFT + pack
  if (TR()) {
    fprintf(stderr, "[slab] xyfft pack done\n");
  }
  if (use_nccl) {
    TORCH_CHECK(
        sog_gpu_nccl_alltoall_fwd(local.state, scnt.data(), sdisp.data(),
                                  rcnt.data(), rdisp.data(), np) == 0,
        "midtown slab: NCCL forward all-to-all failed");
  } else {
    // np == 1: one block, d_pot -> d_rho, no collective.
    TORCH_CHECK(sog_gpu_slab_copy_packed(local.state, /*forward=*/1,
                                         (size_t)scnt[0]) == 0,
                "midtown slab: packed block copy failed");
  }
  mark(3);  // forward all-to-all
  if (TR()) {
    fprintf(stderr, "[slab] alltoall fwd done\n");
  }
  // The ik force mode differentiates in Fourier space: the green-multiplied
  // potential spectrum is kept (keep_spec), and every Cartesian component is
  // then pushed through the same inverse z + transpose + inverse (x,y) chain
  // that the potential takes.  That is one transpose per component -- the price
  // of the mode -- but it keeps the solve's memory at one extra pencil, one
  // extra brick, and no extra block buffers.
  const bool ik = (force_mode != 0);
  TORCH_CHECK(!ik || (!bspline),
              "the slab midtown backend implements the ik force mode for "
              "CubeS2 and QuadS only");
  TORCH_CHECK(sog_gpu_slab_unpack_green_izpack_dev(
                  local.state, nx, ny, nz, ylo, YL, lx, ly, lz, scaleinv, np,
                  /*keep_spec=*/ik ? 1 : 0) == 0,
              "midtown slab: unpack / z FFT / green failed");
  mark(4);  // unpack + z FFT + green + inverse
  if (TR()) {
    fprintf(stderr, "[slab] zfft+green done\n");
  }
  // At np=1 the accumulators this rank wrote are already the frame totals.
  if (use_nccl) {
    TORCH_CHECK(sog_gpu_nccl_allreduce_red(local.state) == 0,
                "midtown slab: NCCL accumulator reduction failed");
  }
  mark(5);  // accumulator all-reduce
  if (TR()) {
    fprintf(stderr, "[slab] red reduce done\n");
  }
  // One inverse transpose: the packed blocks of the spectrum just produced in
  // s_rho are moved to the receiving ranks' (x,y) slabs in s_pot.
  auto transpose_back = [&]() {
    if (use_nccl) {
      TORCH_CHECK(
          sog_gpu_nccl_alltoall_bwd(local.state, rcnt.data(), rdisp.data(),
                                    scnt.data(), sdisp.data(), np) == 0,
          "midtown slab: NCCL inverse all-to-all failed");
    } else {
      TORCH_CHECK(sog_gpu_slab_copy_packed(local.state, /*forward=*/0,
                                           (size_t)rcnt[0]) == 0,
                  "midtown slab: packed block copy failed");
    }
  };
  // Fill a brick's z ghost planes: a full brick sums the owned planes over the
  // ranks and wraps them periodically, a z-slab exchanges them with its two
  // neighbours.
  auto fill_ghosts = [&](float* brick) {
    if (full_brick) {
      // The inverse transform wrote this rank's own ZL planes; the rest of the
      // brick was zeroed by the unpack.  Sum across ranks to get the full
      // potential, then fill the periodic ghosts from the owned edge planes.
      if (np > 1) {
        TORCH_CHECK(
            sog_gpu_brick_allreduce_f_at(local.state, brick, plane * (size_t)gh,
                                         plane * (size_t)nz) == 0,
            "midtown slab: full-brick potential all-reduce failed");
      }
      for (int j = 0; j < gh; ++j) {
        // lower ghost <- the last gh owned planes (periodic wrap)
        sog_gpu_brick_copy_planes_at(local.state, brick,
                                     plane * (size_t)(nz + j),
                                     plane * (size_t)j, plane);
        // upper ghost <- the first gh owned planes
        sog_gpu_brick_copy_planes_at(local.state, brick,
                                     plane * (size_t)(gh + j),
                                     plane * (size_t)(nz + gh + j), plane);
      }
    } else {
      TORCH_CHECK(sog_gpu_nccl_halo_fwd_at(local.state, brick, prev, next,
                                           plane, zoff, ZL, gh, gh) == 0,
                  "midtown slab: NCCL forward halo failed");
    }
  };
  transpose_back();
  mark(6);  // inverse all-to-all
  if (TR()) {
    fprintf(stderr, "[slab] alltoall bwd done\n");
  }
  TORCH_CHECK(sog_gpu_slab_unpack_ixyfft_to_brick_dev(local.state, nx, ny, nz,
                                                      ZL, np, zoff, ZB,
                                                      /*out=*/nullptr) == 0,
              "midtown slab: unpack + inverse (x,y) FFT failed");
  mark(7);  // unpack + inverse (x,y) FFT
  fill_ghosts(sog_gpu_potential_brick(local.state));

  mark(8);  // forward halo
  if (TR()) {
    fprintf(stderr, "[slab] ixyfft done\n");
  }
  auto d_force = at::empty({3 * (int64_t)count}, coord.options());
  auto d_vpot = at::empty({(int64_t)count}, coord.options());
  if (!ik) {
    // Device-resident AD path: x/q are the caller's CUDA tensors, and the
    // gather writes force/vpot straight to device buffers.  No host round trip.
    sog_gpu_gather_brick_dev_ptr(
        local.state, static_cast<int>(count), c_f.data_ptr<double>(), boxlo, lx,
        ly, lz, q.data_ptr<double>(), prefactor, spline, nx, ny, nz, 0, nx - 1,
        0, ny - 1, zb_lo, zb_hi, d_force.data_ptr<double>(),
        d_vpot.data_ptr<double>());
  } else {
    // Device-resident ik path: gather potential directly into d_vpot, then
    // overwrite d_force component by component from the three gradient bricks
    // using device pointers (no host round-trip).
    sog_gpu_gather_brick_dev_ptr(
        local.state, static_cast<int>(count), c_f.data_ptr<double>(), boxlo, lx,
        ly, lz, q.data_ptr<double>(), prefactor, spline, nx, ny, nz, 0, nx - 1,
        0, ny - 1, zb_lo, zb_hi, d_force.data_ptr<double>(),
        d_vpot.data_ptr<double>());
    float* gbrick = sog_gpu_grad_brick(local.state, (size_t)ZB * plane);
    TORCH_CHECK(gbrick != nullptr,
                "midtown slab: gradient brick allocation failed");
    TORCH_CHECK(sog_gpu_slab_grad_izpack_dev(local.state, nx, ny, nz, ylo, YL,
                                             lx, ly, lz, np, /*axis=*/2) == 0,
                "midtown slab: z gradient pack failed");
    transpose_back();
    TORCH_CHECK(sog_gpu_slab_unpack_ixyfft_to_brick_dev(
                    local.state, nx, ny, nz, ZL, np, zoff, ZB, gbrick) == 0,
                "midtown slab: unpack + inverse (x,y) FFT failed");
    fill_ghosts(gbrick);
    sog_gpu_gather_brick_dev_ik_ptr(
        local.state, static_cast<int>(count), c_f.data_ptr<double>(), boxlo, lx,
        ly, lz, q.data_ptr<double>(), prefactor, spline, nx, ny, nz, 0, nx - 1,
        0, ny - 1, zb_lo, zb_hi, nullptr, gbrick, /*comp=*/2, /*want_pot=*/0,
        /*upload=*/0, d_force.data_ptr<double>(), d_vpot.data_ptr<double>());
    for (int axis = 0; axis < 2; ++axis) {
      TORCH_CHECK(sog_gpu_slab_grad_izpack_dev(local.state, nx, ny, nz, ylo, YL,
                                               lx, ly, lz, np, axis) == 0,
                  "midtown slab: gradient pack failed");
      transpose_back();
      TORCH_CHECK(sog_gpu_slab_unpack_ixyfft_to_brick_dev(
                      local.state, nx, ny, nz, ZL, np, zoff, ZB, gbrick) == 0,
                  "midtown slab: unpack + inverse (x,y) FFT failed");
      fill_ghosts(gbrick);
      sog_gpu_gather_brick_dev_ik_ptr(
          local.state, static_cast<int>(count), c_f.data_ptr<double>(), boxlo,
          lx, ly, lz, q.data_ptr<double>(), prefactor, spline, nx, ny, nz, 0,
          nx - 1, 0, ny - 1, zb_lo, zb_hi, sog_gpu_potential_brick(local.state),
          gbrick, axis, /*want_pot=*/0, /*upload=*/0,
          d_force.data_ptr<double>(), d_vpot.data_ptr<double>());
    }
  }
  mark(9);  // gather
  if (TR()) {
    fprintf(stderr, "[slab] gather done\n");
  }
  if (tim) {
    static const char* kNames[9] = {
        "spread+halo_rev", "xyfft+pack",    "alltoall fwd",
        "zfft+green",      "red allreduce", "alltoall bwd",
        "ixyfft",          "halo fwd",      "gather"};
    cudaEventSynchronize(ev[9]);
    float ms[9];
    for (int i = 0; i < 9; ++i) {
      cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
    }
    float tot = 0.0f;
    for (int i = 0; i < 9; ++i) {
      tot += ms[i];
    }
    fprintf(stderr, "[slab-time] rank %d np %d total %.3f ms |", me, np, tot);
    for (int i = 0; i < 9; ++i) {
      fprintf(stderr, " %s %.3f", kNames[i], ms[i]);
    }
    fprintf(stderr, "\n");
    fflush(stderr);
  }
  // Keep the 7-double k-space energy/virial reduction on device rather than
  // synchronizing the stream to download and re-upload it.
  const double* red_ptr = sog_gpu_red_device_ptr(local.state);
  TORCH_CHECK(red_ptr != nullptr,
              "midtown slab: device reduction buffer missing");

  const bool full_rows = (count == total_rows);
  auto atom_energy = full_rows ? torch::empty({total_rows, 1}, double_options)
                               : torch::zeros({total_rows, 1}, double_options);
  auto charge_gradient = full_rows
                             ? torch::empty({total_rows, 1}, float_options)
                             : torch::zeros({total_rows, 1}, float_options);
  auto fp = charge.options().dtype(at::kFloat);
  auto force_out = full_rows ? torch::empty({total_rows, 3}, fp)
                             : torch::zeros({total_rows, 3}, fp);
  auto atom_virial = full_rows ? torch::empty({total_rows, 9}, fp)
                               : torch::zeros({total_rows, 9}, fp);
  auto virial = torch::zeros({1, 9}, fp);
  if (count > 0) {
    force_out.narrow(0, 0, count).copy_(d_force.reshape({count, 3}));
  }

  auto sums = at::zeros({10}, double_options);
  const int fblocks = std::max(1, static_cast<int>((count + 255) / 256));
  if (count > 0) {
    k_midtown_finish1<<<fblocks, 256, 0, slab_stream>>>(
        static_cast<int>(count), d_vpot.data_ptr<double>(),
        d_force.data_ptr<double>(), q.data_ptr<double>(),
        mask_f.data_ptr<bool>(), c_f.data_ptr<double>(), prefactor, kernel_zero,
        static_cast<int>(channel),
        atom_energy.narrow(0, 0, count).data_ptr<double>(),
        sums.data_ptr<double>());
  }
  if (use_nccl) {
    TORCH_CHECK(sog_gpu_nccl_allreduce_dev(sums.data_ptr<double>(), 10) == 0,
                "midtown slab: NCCL finish-sums all-reduce failed");
  } else {
    sums.copy_(sum_over_domains(*communicator, sums));
  }
  auto count_d = csums.narrow(0, 0, 1).clamp_min(1.0);
  if (count > 0) {
    k_midtown_finish2<<<fblocks, 256, 0, slab_stream>>>(
        static_cast<int>(count), d_vpot.data_ptr<double>(),
        q.data_ptr<double>(), mask_f.data_ptr<bool>(), prefactor, kernel_zero,
        static_cast<int>(channel), sums.data_ptr<double>(),
        count_d.data_ptr<double>(), d_force.data_ptr<double>(),
        c_f.data_ptr<double>(), red_ptr, 0.5 * volume * prefactor, nullptr,
        charge_gradient.narrow(0, 0, count).data_ptr<float>(),
        atom_virial.narrow(0, 0, count).data_ptr<float>());
    // The frame virial is the sum of the per-node shares of this rank; the
    // ranks add up to W (ops.cc). Accumulate directly in fp64 without
    // allocating an (N, 9) float64 intermediate.
    virial.copy_(torch::sum(atom_virial.narrow(0, 0, count), 0,
                            /*keepdim=*/true, torch::kFloat64));
  }
  return {atom_energy, charge_gradient, force_out, atom_virial, virial};
}

}  // namespace long_range
}  // namespace deepmd
