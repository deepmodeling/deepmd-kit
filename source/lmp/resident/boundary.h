// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_BOUNDARY_H
#define DP_LMP_RESIDENT_BOUNDARY_H

#include "replica.h"

#if defined(LMP_KOKKOS_NH_BOUNDARY) && LMP_KOKKOS_STEP_BATCH >= 2
#define DP_LMP_AFFINE_STEP
#include <math_constants.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>

#include "compute_temp_kokkos.h"
#include "fix.h"
#include "moments.h"
#include "neighbor_kokkos.h"

namespace LAMMPS_NS::deepmd_resident {
namespace BoundaryImpl {
using namespace ResidentImpl;
using Word = std::uint64_t;
#ifdef LMP_KOKKOS_DISTANCE_SAMPLE
using DistanceSample = NeighborKokkos::DistanceSample;
#else
struct DistanceSample {
  const double* previous{};
  double* maximum{};
};
#endif

enum class SampleMode : Word { None, Cartesian, Fractional };

// An image residual after a complete drift is H2 inv0 times the old
// residual plus dt H2 inv1 times the new velocity. Bound both operators
// by 1 + ||A-I||_F, preserving the two pressure substeps in the integrator.
inline double transport_norm(const Few<double, 6>& h,
                             const Few<double, 6>& inv) {
  const double e[] = {h[0] * inv[0] - 1.,
                      h[1] * inv[1] - 1.,
                      h[2] * inv[2] - 1.,
                      h[1] * inv[3] + h[3] * inv[2],
                      h[0] * inv[4] + h[5] * inv[3] + h[4] * inv[2],
                      h[0] * inv[5] + h[5] * inv[1]};
  double sum = 0.;
  for (double x : e) {
    sum += x * x;
  }
  return 1. + std::sqrt(sum);
}

// Compute one nonnegative norm per owner. The host will apply a common
// factor after it has committed the thermostat and both cell changes.
KOKKOS_INLINE_FUNCTION
double travel_radius(
    double squared, const double* v, const double* f, double dt, double dtfm) {
  const double v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  const double f2 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
  return sqrt(squared) + fabs(dt) * (sqrt(v2) + fabs(dtfm) * sqrt(f2));
}

inline double displacement_limit(const KokkosMotion& op, double radius) {
  const auto& a = op.initial;
  const auto& d = op.drift;
  const double thermostat = std::abs(a.thermostat * op.final.thermostat);
  if (!std::isfinite(thermostat)) {
    return std::numeric_limits<double>::infinity();
  }
  if (!op.dilate) {
    const double bound = radius * std::max(1., thermostat);
    return bound * bound;
  }
  double diagonal = 0., shear = 0., scale = 1.;
  for (int k = 0; k < 3; ++k) {
    diagonal = std::max(diagonal, std::abs(a.diagonal[k]));
    shear += a.shear[k] * a.shear[k];
    scale += std::abs(d.lo0[k]) + std::abs(d.lo1[k]) + std::abs(d.lo2[k]) +
             std::abs(d.h1[k]) + std::abs(d.h2[k]);
  }
  const double pressure =
      diagonal * diagonal *
      (1. + (a.triclinic ? std::abs(a.dthalf) * std::sqrt(shear) : 0.));
  const double velocity = pressure * thermostat;
  const double drift = transport_norm(d.h2, d.inv1) * std::max(1., velocity);
  if (!std::isfinite(velocity) || !std::isfinite(drift)) {
    return std::numeric_limits<double>::infinity();
  }
  double bound = radius * std::max(transport_norm(d.h2, d.inv0), drift);
  bound += 512. * std::numeric_limits<double>::epsilon() * (scale + bound);
  return std::isfinite(bound) ? bound * bound
                              : std::numeric_limits<double>::infinity();
}

struct Packet {
  std::int64_t step;
  const double* previous;
  const double* preview;
  SampleMode sample;
  double dt, dtf, final_scale, initial_scale;
  double dthalf, diagonal[3], shear[3];
  Word triclinic, moving;
  double lo[3][3], h[4][6];

  void set(const KokkosMotion& op) {
    step = op.step;
    dt = op.drift.dt;
    dtf = op.initial.dtf;
    final_scale = op.final.thermostat;
    initial_scale = op.initial.thermostat;
    moving = op.dilate;
    dthalf = op.initial.dthalf;
    triclinic = op.initial.triclinic;
    for (int i = 0; i < 3; ++i) {
      diagonal[i] = op.initial.diagonal[i];
      shear[i] = op.initial.shear[i];
    }
    if (!op.dilate) {
      return;
    }
    for (int i = 0; i < 3; ++i) {
      lo[0][i] = op.drift.lo0[i];
      lo[1][i] = op.drift.lo1[i];
      lo[2][i] = op.drift.lo2[i];
    }
    for (int i = 0; i < 6; ++i) {
      h[0][i] = op.drift.inv0[i];
      h[1][i] = op.drift.h1[i];
      h[2][i] = op.drift.inv1[i];
      h[3][i] = op.drift.h2[i];
    }
  }
};
static_assert(std::is_trivially_copyable_v<Packet> &&
              sizeof(Packet) % sizeof(Word) == 0);
constexpr int header = offsetof(Packet, dthalf) / sizeof(Word);
constexpr int capacity = sizeof(Packet) / sizeof(Word);

struct Control {
  Word next[capacity];
  Word ready;
  NHVelocity final;

  void set(const KokkosMotion& op,
           double uniform_mass,
           DistanceSample sample,
           SampleMode mode,
           const double* preview,
           bool pressure) {
    Packet packet{};
    packet.previous = sample.maximum ? sample.previous : nullptr;
    packet.preview = preview;
    packet.sample = mode;
    packet.set(op);
    // The same rounded half-kick coefficient serves all atoms and mirrors.
    if (uniform_mass) {
      packet.dtf /= uniform_mass;
    }
    // The capture fixes the packet width. A pressure step may still leave
    // the cell unchanged, in which case the device must skip both remaps.
    std::memcpy(next, &packet, (pressure ? capacity : header) * sizeof(Word));
  }
};

struct Scratch {
  Word ticket = 0;
  unsigned arrivals = 0;
  unsigned mapped = 0;
  const double* previous = nullptr;
  const double* preview = nullptr;
  SampleMode sample = SampleMode::None;
  unsigned long long farthest = 0;
  unsigned long long radius = 0;
  KokkosMotion next;
};

__device__ inline double mass(const State& s, int i) {
  return s.uniform_mass ? s.uniform_mass
                        : (s.rmass ? s.rmass[i] : s.mass[s.type[i]]);
}

template <class Row>
struct Returns {
  const Row* groups{};
  const int* peers{};
  WireImpl::Reply reply{};
};

// Preserve v until the global decision so an owner and each of its copies
// consume the identical pre-kick state in the affine map below.
template <int N, bool Uniform>
static __global__ void kinetic(State s,
                               Returns<Incoming> owners,
                               CommKokkosWire::Signal signal,
                               MomentPanel::Gate gate,
                               double* partial,
                               const double* thermo,
                               const double* image,
                               Scratch* device) {
  using Temp = ComputeTempKokkos<LMPDeviceType>;
  __shared__ double warp[8][N];
  const int lane = threadIdx.x & 31, row = threadIdx.x >> 5;
  double sum[N] = {};
  double radius = 0.;
  const bool joint = gate.count > gate.sums && device->preview;
  // The preceding initial kick and this final kick share the same
  // barostat velocity. Only the initial kick consumes the thermostat.
  const auto& kick = device->next.initial;
  for (int base = blockIdx.x * blockDim.x; base < s.n;
       base += blockDim.x * gridDim.x) {
    const bool live = base + threadIdx.x < s.n;
    const int i = live ? base + threadIdx.x : base;
    const double m = Uniform ? s.uniform_mass : mass(s, i);
    const auto* v = s.v + i * s.row;
    double u[] = {v[0], v[s.col], v[2 * s.col]};
    double force[3] = {};
    if (live) {
      for (int k = 0; k < 3; ++k) {
        force[k] = s.f[3 * i + k];
      }
    }
    if (owners.groups) {
      const auto g = owners.groups[i];
      signal.wait(true);
      if (live && g.peers) {
        for (int k = 0; k < 3; ++k) {
          force[k] = combine(force[k], g, k, owners.peers, owners.reply.data());
          s.f[3 * i + k] = force[k];
        }
      }
    }
    if (!live) {
      continue;
    }
    kick.final(u, force, Uniform ? 1.0 : m);
#ifdef LMP_KOKKOS_SAMPLE_REFERENCE
    if (joint) {
      const auto& cell = device->next.drift;
      const auto* position = s.x + 3 * i;
      const auto* ref = device->preview + 3 * i;
      const double displacement =
          device->next.dilate
              ? DistanceSample::squared(position, ref, cell.lo2, cell.h2)
              : DistanceSample::squared(position, ref);
      double r = travel_radius(displacement, u, force, cell.dt,
                               Uniform ? kick.dtf : kick.dtf / m);
      if (!device->next.dilate) {
        r += 128. * DBL_EPSILON *
             (1. + r + fabs(position[0]) + fabs(position[1]) +
              fabs(position[2]));
      }
      radius = isfinite(r) ? fmax(radius, r) : CUDART_INF;
    }
#endif
    if constexpr (N == 1) {
      sum[0] += Temp::kinetic(m, u[0], u[1], u[2]);
    } else {
      Temp::add_tensor(sum, m, u[0], u[1], u[2]);
    }
  }
  warp_sum(sum);
  if (joint) {
    for (int j = 16; j; j /= 2) {
      radius = fmax(radius, __shfl_down_sync(0xffffffff, radius, j));
    }
    if (!lane) {
      atomicMax(&device->radius,
                static_cast<unsigned long long>(__double_as_longlong(radius)));
    }
  }
  if (!lane) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      warp[row][k] = sum[k];
    }
  }
  __syncthreads();
  bool last = false;
  if (!row) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      sum[k] = lane < 8 ? warp[lane][k] : 0;
    }
    warp_sum(sum);
    if (!lane) {
#pragma unroll
      for (int k = 0; k < N; ++k) {
        partial[blockIdx.x * N + k] = sum[k];
      }
      // Only the writing lane joins the release sequence. The final block
      // acquires every partial before reusing the counter on the next replay.
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrivals(
          device->arrivals);
      last = arrivals.fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x;
      if (last) {
        arrivals.store(0, cuda::memory_order_relaxed);
      }
    }
  }
  if (!__syncthreads_or(last)) {
    return;
  }

  // Keep the original block order regardless of which block finished last.
  __shared__ double values[13];
  const int i = threadIdx.x;
  if (image && row < 6) {
    double component = image[row * image_blocks + lane] +
                       image[row * image_blocks + lane + 32];
    for (int j = 16; j; j /= 2) {
      component += __shfl_down_sync(0xffffffff, component, j);
    }
    if (!lane) {
      if (N + row < gate.sums) {
        values[N + row] = component;
      }
      gate.tally()[1 + row] = component;
    }
  }
  if (i < N) {
    double total = 0;
    for (unsigned b = 0; b < gridDim.x; ++b) {
      total += partial[b * N + i];
    }
    values[i] = total;
  } else if (!image && i < gate.sums) {
    values[i] = thermo[i - N + 1];
  }
  if (!i && gate.count > gate.sums) {
    values[gate.sums] =
        joint ? __longlong_as_double(device->radius) : CUDART_INF;
  }
  if (thermo && i < 7) {
    gate.tally()[i] = thermo[i];
  }
  __syncthreads();
  gate.publish(values);
  if (!i) {
    ++device->ticket;
    device->mapped = 0;
  }
}

// A scheduled block consumes the host packet and publishes the coefficients
// on the device. Other blocks can load their atoms during the host reduction.
__device__ inline void receive_map(Scratch* device,
                                   Control* host,
                                   Word timeout,
                                   bool dilate) {
  const int i = threadIdx.x;
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(device->mapped);
  unsigned idle = 0;
  const bool fetch =
      !i && ready.compare_exchange_strong(idle, 1, cuda::memory_order_relaxed);
  if (!__syncthreads_or(fetch)) {
    if (!i) {
      while (ready.load(cuda::memory_order_acquire) != 2) {
      }
    }
    __syncthreads();
    return;
  }
  auto& dst = device->next;
  if (!i) {
    // The initial kick already used by kinetic is the final kick here.
    // Save it before replacing the initial coefficients for the next step.
    dst.final = dst.initial;
    const Word ticket = device->ticket;
    WireImpl::System ready(host->ready);
    const auto start = clock64();
    while (ready.load(cuda::memory_order_acquire) != ticket) {
      if (clock64() - start >= timeout) {
        asm volatile("trap;");
      }
    }
  }
  __syncthreads();
  __shared__ Packet src;
  if (i < (dilate ? capacity : header)) {
    const Word value = host->next[i];
    memcpy(reinterpret_cast<unsigned char*>(&src) + i * sizeof(Word), &value,
           sizeof(Word));
  }
  __syncthreads();
  if (!i) {
    dst.final.thermostat = src.final_scale;
    device->previous = src.previous;
    device->preview = src.preview;
    device->sample = src.sample;
    device->farthest = 0;
    device->radius = 0;
    dst.initial.thermostat = src.initial_scale;
    dst.initial.dtf = src.dtf;
    dst.step = src.step;
    dst.independent = false;
    dst.dilate = dilate && src.moving;
    dst.drift.dt = src.dt;
    if (dilate) {
      dst.initial.dthalf = src.dthalf;
      dst.initial.triclinic = src.triclinic;
    }
  }
  if (i < 3 && dilate) {
    dst.initial.diagonal[i] = src.diagonal[i];
    dst.initial.shear[i] = src.shear[i];
    dst.drift.lo0[i] = src.lo[0][i];
    dst.drift.lo1[i] = src.lo[1][i];
    dst.drift.lo2[i] = src.lo[2][i];
  }
  if (i < 6 && dilate) {
    dst.drift.h1[i] = src.h[1][i];
    dst.drift.h2[i] = src.h[3][i];
    dst.drift.inv0[i] = src.h[0][i];
    dst.drift.inv1[i] = src.h[2][i];
  }
  __syncthreads();
  if (!i) {
    ready.store(2, cuda::memory_order_release);
  }
}

template <bool Uniform>
static __global__ void apply_motion(State s,
                                    const Seed* copies,
                                    int count,
                                    Scratch* device,
                                    Cell* cell,
                                    Returns<Group> remaining,
                                    Control* host,
                                    MomentPanel::Gate distance,
                                    bool dilate) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = j < s.n + count;
  const bool owner = j < s.n;
  const int i = !live              ? 0
                : owner            ? j
                : remaining.groups ? remaining.groups[j - s.n].atom
                                   : copies[j - s.n].atom;
  double* x = !live ? nullptr : owner ? s.x + 3 * i : s.shadow[i - s.n].x;
  double* v = !live ? nullptr : owner ? s.v + i * s.row : s.shadow[i - s.n].v;
  const int stride = owner ? s.col : 1;
  double u[3], position[3], f[3];
  if (live) {
    for (int k = 0; k < 3; ++k) {
      u[k] = v[k * stride];
      position[k] = x[k];
      f[k] = s.f[3 * i + k];
    }
  }
  receive_map(device, host, distance.timeout, dilate);
  // A rank with only imported ghosts still needs the next periodic cell.
  if (!j && cell && device->next.dilate) {
    const auto& h = device->next.drift.h2;
    *cell = {{h[0], h[1], h[2]}, {h[5], h[4], h[3]}};
  }
  if (live && !owner && remaining.groups) {
    const auto g = remaining.groups[j - s.n];
    for (int k = 0; k < 3; ++k) {
      f[k] = combine(f[k], g, k, remaining.peers, remaining.reply.data());
      s.f[3 * i + k] = f[k];
    }
  }
  if (live) {
    device->next.apply(position, u, f, Uniform ? 1.0 : mass(s, i));
    for (int k = 0; k < 3; ++k) {
      x[k] = position[k];
      v[k * stride] = u[k];
    }
  }
#ifdef LMP_KOKKOS_DISTANCE_SAMPLE
  if (device->sample == SampleMode::None) {
    return;
  }
  double squared = 0;
  if (owner && device->previous) {
    const auto* ref = device->previous + 3 * i;
#ifdef LMP_KOKKOS_LAMDA_SAMPLE
    const auto& drift = device->next.drift;
    squared = device->sample == SampleMode::Fractional
                  ? DistanceSample::squared(position, ref, drift.lo2, drift.h2)
                  : DistanceSample::squared(position, ref);
#else
    squared = DistanceSample::squared(position, ref);
#endif
  }
  // fmax ignores a NaN operand. Invalidate the whole offer instead.
  if (!(squared >= 0.0)) {
    squared = CUDART_INF;
  }
  for (int k = 16; k; k /= 2) {
    squared = fmax(squared, __shfl_down_sync(0xffffffff, squared, k));
  }
  if (!(threadIdx.x & 31)) {
    atomicMax(&device->farthest,
              static_cast<unsigned long long>(__double_as_longlong(squared)));
  }
  __syncthreads();
  bool last = false;
  if (!threadIdx.x) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrivals(
        device->arrivals);
    last = arrivals.fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x;
    if (last) {
      arrivals.store(0, cuda::memory_order_relaxed);
    }
  }
  if (!__syncthreads_or(last)) {
    return;
  }
  // An unavailable reference must veto the whole sample. Every rank
  // still publishes its row, even if it has no owners.
  const double farthest =
      device->previous ? __longlong_as_double(device->farthest) : CUDART_INF;
  distance.publish(&farthest);
#endif
}
}  // namespace BoundaryImpl

// The integrator owns the extended system, including all compute schedules
// and dynamic box state. Only the uniform per-atom map is applied here.
class Boundary {
  using Control = BoundaryImpl::Control;
  using Scratch = BoundaryImpl::Scratch;
  MomentPanel local;
  MomentPanel* panel = nullptr;
  Kokkos::View<Control, LMPPinnedHostType> host;
  Control* mapped_host = nullptr;
  Kokkos::View<Scratch, LMPDeviceType> device;
  Kokkos::View<double*, LMPDeviceType> partial;
  const KokkosNH* kick = nullptr;
  int nk = 0;
  bigint last = -1;
  bool unavailable = false;
  BoundaryImpl::DistanceSample sample{};
  BoundaryImpl::SampleMode mode = BoundaryImpl::SampleMode::None;
  bool fractional_reference = false;
  int period = 0, remaining_steps = 0;
  bool scheduled = false;
  const double* preview = nullptr;
  double last_dt = 0., last_dtf = 0.;

 public:
  int words = 0, calls = 0, samples = 0, global_samples = 0, bounds = 0;
  int transmitted() const { return panel->gate().count; }

  bool begin(LAMMPS* lmp, Fix* integrator, int vflag, ReplicaStep& replica) {
    if (unavailable || !integrator) {
      return false;
    }
    int dim = 0;
    kick = static_cast<const KokkosNH*>(integrator->extract("nh/kk/v1", dim));
    const bool valid = kick && (!kick->nw || vflag) &&
                       ((kick->nk == 1 && (kick->nw == 0 || kick->nw == 3)) ||
                        (kick->nk == 6 && kick->nw == 6));
    const int width = valid ? kick->nk + kick->nw : 0;
    const bool resume = !calls || lmp->update->ntimestep != last + 1;
    // A rank with detached arrays must decline collectively. No other fix,
    // output or native force can intervene inside a consecutive window.
    if (!words) {
      panel = replica.active ? &replica.cache->moments : &local;
      bool predict = false;
#ifdef LMP_KOKKOS_SAMPLE_REFERENCE
      predict = true;
#endif
      if (!panel->bind(lmp->world, width, predict)) {
        unavailable = true;
        return false;
      }
      words = width;
      nk = kick->nk;
      host = decltype(host)("motion:host");
      mapped_host = device_alias(host.data());
      device = decltype(device)("motion:device");
      partial = decltype(partial)("motion:partial", 64 * nk);
    } else if (!resume && width != words) {
      MPI_Abort(lmp->world, 1);
    }
    if (resume) {
      if (!bind_samples(lmp, width == words && mapped_host)) {
        return false;
      }
      preview = nullptr;
      if (cudaMemsetAsync(&device.data()->preview, 0,
                          sizeof(device.data()->preview),
                          LMPDeviceType().cuda_stream()) != cudaSuccess) {
        MPI_Abort(lmp->world, 1);
      }
      const double uniform_mass = replica.state.uniform_mass;
      host().final = kick->final;
      if (uniform_mass) {
        host().final.dtf /= uniform_mass;
      }
      if (cudaMemcpyAsync(&device.data()->next.initial, &host().final,
                          sizeof(NHVelocity), cudaMemcpyHostToDevice,
                          LMPDeviceType().cuda_stream()) != cudaSuccess) {
        MPI_Abort(lmp->world, 1);
      }
    }
    last = kick->step;
    return true;
  }

  void record(cudaStream_t stream,
              const ReplicaStep& replica,
              const double* thermo,
              const double* image) {
    using namespace BoundaryImpl;
    const auto& state = replica.state;
    const int blocks = std::max(1, std::min(64, (state.n + 255) / 256));
    const auto kernel = state.uniform_mass
                            ? (nk == 1 ? kinetic<1, true> : kinetic<6, true>)
                            : (nk == 1 ? kinetic<1, false> : kinetic<6, false>);
    const auto* r = replica.active ? replica.cache.get() : nullptr;
    const int n = r ? r->targets.size() : 0;
    Returns<Incoming> owners;
    Returns<Group> remaining;
    CommKokkosWire::Signal signal{};
    if (r && replica.reverse && r->early_moments()) {
      owners = {r->owners.data(), r->peers.data(), r->wire.reply()};
      signal = r->wire.signal();
      remaining = {r->groups.data() + r->supplied, r->peers.data(),
                   r->wire.reply()};
    }
    kernel<<<blocks, 256, 0, stream>>>(state, owners, signal, panel->gate(),
                                       partial.data(), thermo, image,
                                       device.data());
    const auto apply =
        state.uniform_mass ? apply_motion<true> : apply_motion<false>;
    auto distance = panel->gate();
    distance.count = 1;
    apply<<<std::max(1, (state.n + n + 127) / 128), 128, 0, stream>>>(
        state, r ? r->targets.data() : nullptr, n, device.data(),
        replica.cell.data(), remaining, mapped_host, distance, words > nk);
  }

  // Agree once per uninterrupted window. The countdown then depends
  // only on that shared result, never on the local sample pointer.
  bool bind_samples(LAMMPS* lmp, bool ready) {
    ready = ready && kick;
    int interval = 0, offset = 0;
    int fractional = 0;
#if LMP_KOKKOS_DISTANCE_SAMPLE >= 3
    auto* neighbor = dynamic_cast<NeighborKokkos*>(lmp->neighbor);
    if (ready && neighbor && neighbor->can_sample() && neighbor->dist_check &&
        !neighbor->build_once && neighbor->every > 0 && neighbor->ago >= 0) {
      interval = neighbor->every;
      offset = interval - neighbor->ago % interval;
#ifdef LMP_KOKKOS_LAMDA_SAMPLE
      fractional = neighbor->lamda_reference() && kick->nw;
#endif
    }
#endif
    int state[] = {ready,   interval,   -interval,  offset,
                   -offset, fractional, -fractional};
    if (MPI_Allreduce(MPI_IN_PLACE, state, 7, MPI_INT, MPI_MIN, lmp->world) !=
        MPI_SUCCESS) {
      MPI_Abort(lmp->world, 1);
    }
    period =
        state[1] == -state[2] && state[3] == -state[4] && state[5] == -state[6]
            ? state[1]
            : 0;
    fractional_reference = state[5] != 0;
    remaining_steps = state[3];
    return state[0];
  }

  void offer_sample(LAMMPS* lmp) {
    sample = {};
    mode = BoundaryImpl::SampleMode::None;
    scheduled = period && --remaining_steps == 0;
    if (!scheduled) {
      return;
    }
    remaining_steps = period;
#if LMP_KOKKOS_DISTANCE_SAMPLE >= 3
    mode = BoundaryImpl::SampleMode::Cartesian;
    if (auto* neighbor = dynamic_cast<NeighborKokkos*>(lmp->neighbor)) {
#ifdef LMP_KOKKOS_LAMDA_SAMPLE
      if (fractional_reference) {
        mode = BoundaryImpl::SampleMode::Fractional;
      }
      sample =
          neighbor->sample_next(kick->step + 1, true, fractional_reference);
#else
      sample = neighbor->sample_next(kick->step + 1, true);
#endif
    }
#endif
  }

  const double* finish(LAMMPS* lmp, ReplicaStep& replica) {
    const bool offered =
        scheduled && sample.maximum && preview && preview == sample.previous &&
        last_dt == lmp->update->dt && last_dtf == kick->final.dtf;
    panel->progress(false, offered);
    const bool covered = scheduled && transmitted() > words &&
                         std::isfinite(panel->host_sum()[words]);
    // Every participating GPU has finished reading the input kick. The
    // following stream-ordered sample retires the preceding affine map.
    try {
      KokkosMotion op;
      if (!kick->advance(panel->host_sum(), op) || (op.dilate && words == nk)) {
        MPI_Abort(lmp->world, 1);
      }
#ifdef LMP_KOKKOS_LAMDA_SAMPLE
      // The agreed mode and global motion apply on every rank. Discard the
      // ticket before consuming a bound or waiting for a device sample.
      if (mode == BoundaryImpl::SampleMode::Fractional && !op.dilate) {
        if (sample.maximum) {
          static_cast<NeighborKokkos*>(lmp->neighbor)->discard_sample();
        }
        sample = {};
        mode = BoundaryImpl::SampleMode::None;
        period = 0;
        scheduled = false;
      }
#endif
      preview = nullptr;
#ifdef LMP_KOKKOS_SAMPLE_REFERENCE
      if (scheduled && covered) {
        // Every owner accepted the same ticket before the shared reduction.
        // The validated map cannot silently change the offered integrator.
        if (!offered || !sample.maximum || op.drift.dt != last_dt ||
            op.initial.dtf != last_dtf) {
          MPI_Abort(lmp->world, 1);
        }
        *sample.maximum =
            BoundaryImpl::displacement_limit(op, panel->host_sum()[words]);
        ++bounds;
        ++samples;
        global_samples += panel->gate().network;
        mode = BoundaryImpl::SampleMode::None;
      }
      if (period && remaining_steps == 1) {
        if (auto* neighbor = dynamic_cast<NeighborKokkos*>(lmp->neighbor)) {
          neighbor->sample_reference(2, op.dilate, preview);
        }
      }
      last_dt = op.drift.dt;
      last_dtf = op.initial.dtf;
#endif
      host().set(op, replica.state.uniform_mass, sample, mode, preview,
                 words > nk);
    } catch (...) {
      MPI_Abort(lmp->world, 1);
      throw;
    }
    std::atomic_ref<std::uint64_t>(host().ready)
        .store(++calls, std::memory_order_release);
    if (scheduled && !covered) {
      panel->progress(true);
      const double maximum = panel->host_sum()[0];
      if (std::isfinite(maximum)) {
        if (!sample.maximum) {
          MPI_Abort(lmp->world, 1);
        }
        *sample.maximum = maximum;
        ++samples;
        global_samples += panel->gate().network;
      } else {
#if LMP_KOKKOS_DISTANCE_SAMPLE >= 3
        if (sample.maximum) {
          static_cast<NeighborKokkos*>(lmp->neighbor)->discard_sample();
        }
#endif
        period = 0;
      }
    }
    replica.atom->modified(Device, X_MASK | V_MASK | F_MASK);
    return panel->host_tally();
  }
};
}  // namespace LAMMPS_NS::deepmd_resident
#endif
#endif
