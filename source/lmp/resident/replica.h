// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_REPLICA_H
#define DP_LMP_RESIDENT_REPLICA_H
#include <mpi.h>

#include "kokkos_type.h"
#if defined(KOKKOS_ENABLE_CUDA) && !defined(MPI_STUBS) && MPI_VERSION >= 3
#include <cooperative_groups.h>

#include "force.h"
#include "image_virial.h"
#include "kokkos.h"
#include "layout.h"
#include "pair.h"
#include "update.h"
#if __has_include("kokkos_motion.h")
#include "kokkos_motion.h"
#define DP_KOKKOS_MOTION
#else
namespace LAMMPS_NS {
struct KokkosMotion;
}
#endif

namespace LAMMPS_NS::deepmd_resident {
namespace ResidentImpl {
struct Cell {
  double period[3], tilt[3];
};

static __global__ void set_cell(Cell* dst, Cell cell) { *dst = cell; }

struct State {
  double *x, *v, *f;
  const int* type;
  const double *mass, *rmass;
  Mirror* shadow;
  int n, all, row, col;
  Cell fixed;
  const Cell* variable;
  double dt, dtf, uniform_mass;

  __device__ double kick(int i) const {
    return dtf /
           (uniform_mass ? uniform_mass : (rmass ? rmass[i] : mass[type[i]]));
  }

  __device__ double position(int i, int k) const {
    return i < n ? x[3 * i + k] : shadow[i - n].x[k];
  }

  __device__ double shifted(double value, int image, int k) const {
    int shift = ((image >> (2 * k)) & 3) - 1;
    const double y = ((image >> 2) & 3) - 1, z = ((image >> 4) & 3) - 1;
    const auto& cell = variable ? *variable : fixed;
    if (shift) {
      value += shift * cell.period[k];
    }
    if (!k) {
      return value + y * cell.tilt[0] + z * cell.tilt[1];
    }
    return k == 1 ? value + z * cell.tilt[2] : value;
  }

  __device__ double advance(int i,
                            int k,
                            double force,
                            bool linked = false) const {
    f[3 * i + k] = linked ? 0.0 : force;
    double& speed = i < n ? v[i * row + k * col] : shadow[i - n].v[k];
    double& coord = i < n ? x[3 * i + k] : shadow[i - n].x[k];
    speed = Kokkos::fma(kick(i), force, speed);
    coord = Kokkos::fma(dt, speed, coord);
    return coord;
  }
};

// CommKokkos::copy_swap_info already resolves each periodic image to its
// owner, including images made by more than one swap.
struct Images {
  const int *owner, *flag, *pbc;
  int row, col;
};

static __global__ void local_images(State s, Images map) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * s.all) {
    s.f[j] = 0.0;
  }
  if (j >= 3 * (s.all - s.n)) {
    return;
  }
  const int i = j / 3, k = j % 3;
  double x = s.x[3 * map.owner[i] + k];
  if (map.flag[i]) {
    const auto& cell = s.variable ? *s.variable : s.fixed;
    const auto* pbc = map.pbc + i * map.row;
    x += pbc[k * map.col] * cell.period[k];
    if (!k) {
      x += pbc[5 * map.col] * cell.tilt[0] + pbc[4 * map.col] * cell.tilt[1];
    }
    if (k == 1) {
      x += pbc[3 * map.col] * cell.tilt[2];
    }
  }
  s.x[3 * s.n + j] = x;
}

static __global__ void local_advance(State s) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * s.n) {
    s.advance(j / 3, j % 3, s.f[j]);
  }
}

// Native integrators provide current owner coordinates. Fused Verlet
// additionally needs the half-step velocities once per neighbor list.
static __global__ void pack_owner(State s,
                                  const Seed* rows,
                                  int n,
                                  bool velocity,
                                  CommKokkosWire::Signal signal) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * n) {
    const auto row = rows[j / 3];
    const int k = j % 3;
    signal.output()[3 * row.index + k] =
        velocity ? s.v[row.atom * s.row + k * s.col] : s.x[3 * row.atom + k];
  }
  signal.finish();
}

static __global__ void unpack_owner(
    State s, const Seed* rows, int n, bool velocity, WireImpl::Reply reply) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * n) {
    const auto row = rows[j / 3];
    auto& mirror = s.shadow[row.atom - s.n];
    (velocity ? mirror.v : mirror.x)[j % 3] =
        reply.data()[3 * row.index + j % 3];
  }
}

static __global__ void publish_x(State s,
                                 const Copy* copy,
                                 int rows,
                                 NodePanel::Gate gate) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * rows) {
    const Copy r = copy[j / 3];
    const int k = j % 3;
    const double value = s.position(r.atom, k);
    r.x[k] = r.image == 21 ? value : s.shifted(value, r.image, k);
  }
  gate.publish();
}

template <bool compact = false>
static __global__ void import_x(State s,
                                const Copy* copy,
                                const PlaneTile* tiles,
                                int ntile,
                                const Group* groups,
                                int cross,
                                NodePanel::Gate gate,
                                int cleared) {
  if (blockIdx.x < ntile) {
    const auto t = tiles[blockIdx.x];
    if (!gate.acquire(t.slot)) {
      return;
    }

    const int lane = threadIdx.x;
    if (lane < t.words) {
      const double x = t.src[lane];
      const int j = t.first + lane, k = j % 3;
      const Copy row = copy[j / 3];
      s.x[3 * row.atom + k] = s.shifted(x, row.image, k);
      if constexpr (compact) {
        s.f[3 * row.atom + k] = 0.0;
      }
    }
  } else {
    int j = (blockIdx.x - ntile) * blockDim.x + threadIdx.x;
    if (j < 3 * ((compact ? s.n : s.all) - cleared)) {
      s.f[3 * cleared + j] = 0.0;
    }
    if (j < 3 * cross) {
      const Group r = groups[j / 3];
      const int k = j % 3;
      if (r.atom >= s.n) {
        s.x[3 * r.atom + k] = s.shifted(s.position(r.atom, k), r.image, k);
        if constexpr (compact) {
          s.f[3 * r.atom + k] = 0.0;
        }
      }
    }
  }
}

__device__ inline void publish_forces(const double* f,
                                      const Copy* copy,
                                      int rows,
                                      NodePanel::Gate gate) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * rows) {
    const Copy r = copy[j / 3];
    r.f[j % 3] = f[3 * r.atom + j % 3];
  }
  gate.publish();
}

template <bool sample>
static __global__ void publish_f(const double* f,
                                 const Copy* copy,
                                 int rows,
                                 NodePanel::Gate gate,
                                 ImageVirial image) {
  publish_forces(f, copy, rows, gate);
  if constexpr (sample) {
    image.sample(f);
  }
}

// A tile with slot -1 follows the matching acquire on the same stream.
__device__ inline void fetch_force(const PlaneTile* tiles,
                                   double* partial,
                                   NodePanel::Gate gate) {
  const PlaneTile t = tiles[blockIdx.x];
  if (!gate.acquire(t.slot)) {
    return;
  }
  const int lane = threadIdx.x;
  if (lane < t.words) {
    partial[t.first + lane] = t.src[lane];
  }
}

static __global__ void plane_force(const PlaneTile* tiles,
                                   double* partial,
                                   NodePanel::Gate gate) {
  fetch_force(tiles, partial, gate);
}

__device__ inline double fold(const double* f,
                              const Group& g,
                              const Term* terms,
                              int k) {
  double partial = f[3 * g.atom + k];
  if (g.count > 0) {
    partial += g.source[0][k];
  }
  if (g.count > 1) {
    partial += g.source[1][k];
  }
  if (g.count > 2) {
    partial += g.source[2][k];
  }
  for (int t = 3; t < g.count; ++t) {
    partial += terms[g.first + t].data[k];
  }
  return partial;
}

__device__ inline void send_force(double* f,
                                  const Group& g,
                                  int k,
                                  double partial,
                                  const int* peers,
                                  CommKokkosWire::Signal signal) {
  f[3 * g.atom + k] = partial;
  auto* out = signal.output();
  if (g.peers > 0) {
    out[3 * g.target[0] + k] = partial;
  }
  if (g.peers > 1) {
    out[3 * g.target[1] + k] = partial;
  }
  if (g.peers > 2) {
    out[3 * g.target[2] + k] = partial;
  }
  for (int t = 3; t < g.peers; ++t) {
    out[3 * peers[2 * (g.remote + t) + 1] + k] = partial;
  }
}

static __global__ void aggregate(double* f,
                                 const Group* groups,
                                 int cross,
                                 const Term* terms,
                                 const int* peers,
                                 CommKokkosWire::Signal signal,
                                 bool committed) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * cross) {
    const Group g = groups[j / 3];
    send_force(f, g, j % 3, fold(f, g, terms, j % 3), peers, signal);
  }
  signal.finish(committed);
}

struct Exchange {
  double* f;
  const Copy* copy;
  int rows;
  NodePanel::Gate gate;
  const PlaneTile* urgent;
  int tiles;
  double* partial;
  const Group* groups;
  int cross;
  const Term* terms;
  const int* peers;
  CommKokkosWire::Signal signal;
  bool committed;
  ImageVirial image;
};

template <bool sample>
static __global__ void exchange_force(Exchange e) {
  const auto grid = cooperative_groups::this_grid();
  const int j = blockIdx.x * blockDim.x + threadIdx.x, k = j % 3;
  const bool active = j < 3 * e.cross;
  const Group g = active ? e.groups[j / 3] : Group{};
  double partial = active ? e.f[3 * g.atom + k] : 0.0;
  if (active && !g.count) {
    send_force(e.f, g, k, partial, e.peers, e.signal);
  }
  publish_forces(e.f, e.copy, e.rows, e.gate);
  grid.sync();
  if (!j) {
    WireImpl::System(e.signal.mail->prefix)
        .store(e.signal.state[0] + 1, cuda::memory_order_release);
  }
  // Uncombined rows are unchanged at the first grid barrier. The next
  // barrier keeps their contributions live until every sample has retired.
  if constexpr (sample) {
    e.image.sample(e.f);
  }
  if (blockIdx.x < e.tiles) {
    fetch_force(e.urgent, e.partial, e.gate);
  }
  grid.sync();
  if (active && g.count) {
    if (g.count > 0) {
      partial += g.source[0][k];
    }
    if (g.count > 1) {
      partial += g.source[1][k];
    }
    if (g.count > 2) {
      partial += g.source[2][k];
    }
    for (int t = 3; t < g.count; ++t) {
      partial += e.terms[g.first + t].data[k];
    }
    send_force(e.f, g, k, partial, e.peers, e.signal);
  }
  e.signal.finish(e.committed);
}

static __global__ void local_force(State s,
                                   const Group* groups,
                                   int count,
                                   const Term* terms,
                                   CommKokkosWire::Signal signal,
                                   bool advance) {
  if (advance && signal.state[2]) {
    return;
  }
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * count) {
    const Group g = groups[j / 3];
    const double force = fold(s.f, g, terms, j % 3);
    if (advance) {
      s.advance(g.atom, j % 3, force);
    } else {
      s.f[3 * g.atom + j % 3] = force;
    }
  }
}

template <class Row>
__device__ inline double combine(
    double local, const Row& g, int k, const int* peers, const double* rx) {
  double force = 0.0;
  if (g.peers == 1) {
    const double other = rx[3 * g.receive + k];
    return g.self ? (force + other) + local : (force + local) + other;
  }
  for (int t = 0; t <= g.peers; ++t) {
    if (t == g.self) {
      force += local;
    } else {
      force += rx[3 * peers[2 * (g.remote + t - (t > g.self))] + k];
    }
  }
  return force;
}

// Only consecutive, committed NVE steps share a coordinate publication.
// The same group owns both the force sum and all its coordinate destinations.
// Interior rows can therefore start filling the next X panel during the wire
// exchange. Boundary rows close the phase after acquiring the receipt.
template <bool boundary>
static __global__ void advance_publish(State s,
                                       const Group* groups,
                                       int count,
                                       const Term* terms,
                                       const Copy* copy,
                                       const int* peers,
                                       CommKokkosWire::Signal signal,
                                       WireImpl::Reply reply,
                                       NodePanel::Gate gate,
                                       int supplied = 0) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x, k = j % 3;
  const bool valid = j < 3 * count;
  const Group g = valid ? groups[j / 3] : Group{};
  double force = 0.0;
  if constexpr (boundary) {
    const double local = valid ? s.f[3 * g.atom + k] : 0.0;
    const int i = g.atom;
    double* x =
        valid ? (i < s.n ? s.x + 3 * i + k : &s.shadow[i - s.n].x[k]) : nullptr;
    double* v = valid ? (i < s.n ? s.v + i * s.row + k * s.col
                                 : &s.shadow[i - s.n].v[k])
                      : nullptr;
    const double old_x = valid ? *x : 0.0;
    const double old_v = valid ? *v : 0.0;
    const double kick = valid ? s.kick(i) : 0.0;
    // A rejected vote leaves the sequence at the force phase on every rank.
    if (signal.wait((blockIdx.x + 1) * blockDim.x <= 3 * supplied)) {
      return;
    }
    if (valid) {
      force = combine(local, g, k, peers, reply.data());
      const double velocity = Kokkos::fma(kick, force, old_v);
      *v = velocity;
      *x = Kokkos::fma(s.dt, velocity, old_x);
      s.f[3 * i + k] = 0.0;
    }
  } else {
    if (!valid || signal.state[2]) {
      return;
    }
    force = fold(s.f, g, terms, k);
  }
  if (valid) {
    const double coord =
        boundary ? s.position(g.atom, k) : s.advance(g.atom, k, force, true);
    for (int t = 0; t < g.count; ++t) {
      if (t < 3 && g.destination[t]) {
        g.destination[t][k] = coord;
      } else {
        const Copy dest = copy[terms[g.first + t].publication];
        dest.x[k] = s.shifted(coord, dest.image, k);
      }
    }
  }
  if constexpr (boundary) {
    gate.publish();
  }
}

enum class Finish { Force, Observe, Advance, Rebuild, Moments };

template <Finish mode>
static __global__ void integrate(State s,
                                 const Group* groups,
                                 int count,
                                 const int* peers,
                                 WireImpl::Reply reply) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= 3 * count || reply.reject()) {
    return;
  }
  const double* rx = reply.data();
  const Group g = groups[j / 3];
  const int k = j % 3;
  const double local = s.f[3 * g.atom + k];
  const double force = combine(local, g, k, peers, rx);
  if constexpr (mode == Finish::Force) {
    s.f[3 * g.atom + k] = force;
  } else if constexpr (mode == Finish::Observe) {
    // The owner takes two native half kicks across a read-only output.
    // Apply both to the private mirror in exactly that order.
    if (g.atom < s.n) {
      s.f[3 * g.atom + k] = force;
    } else {
      auto& copy = s.shadow[g.atom - s.n];
      const double half = 0.5 * s.kick(g.atom);
      const double v = Kokkos::fma(half, force, copy.v[k]);
      copy.v[k] = Kokkos::fma(half, force, v);
      copy.x[k] = Kokkos::fma(s.dt, copy.v[k], copy.x[k]);
    }
  } else {
    s.advance(g.atom, k, force);
  }
}
}  // namespace ResidentImpl

class ReplicaStep {
 public:
  std::shared_ptr<ResidentLayout>& cache;
  bool active = false, advance = false, reverse = false, pending = false;
  bool moved_copies = false;
  int cooperative_blocks = 0, early_steps = 0, whole_seeds = 0;
  const KokkosMotion* motion = nullptr;
  Update* update = nullptr;
  int steps = 0, seeds = 0;
  AtomKokkos* atom = nullptr;
  Domain* box = nullptr;
  ResidentImpl::State state{};
  ResidentImpl::Images images{};
  CommKokkos::Images self_map;
  Kokkos::View<ResidentImpl::Cell, LMPDeviceType> cell;

  void update_cell(cudaStream_t stream) {
    if (state.variable) {
      ResidentImpl::set_cell<<<1, 1, 0, stream>>>(
          cell.data(),
          {{box->xprd, box->yprd, box->zprd}, {box->xy, box->xz, box->yz}});
    }
  }

  void coordinates() {
    using namespace ResidentImpl;
    auto& r = *cache;
    const auto stream = LMPDeviceType().cuda_stream();
    if (!moved_copies || !r.seeded) {
      update_cell(stream);
    }
    const bool predict = (advance || motion) && reverse;
    if (predict && r.seeded) {
      if (advance || moved_copies) {
        return;
      }
#ifdef DP_KOKKOS_MOTION
      // Keep unshifted positions private. The preceding force is still
      // available here, before the graph clears the force array.
      if (motion->step == update->ntimestep - 1) {
        if (r.targets.size()) {
          const auto op = *motion;
          const auto s = state;
          const auto* copies = r.targets.data();
          Kokkos::parallel_for(
              "DeepMD::advance_images",
              Kokkos::RangePolicy<LMPDeviceType>(0, r.targets.size()),
              KOKKOS_LAMBDA(int j) {
                const int i = copies[j].atom;
                auto& mirror = s.shadow[i - s.n];
                op.apply(mirror.x, mirror.v, s.f + 3 * i,
                         s.rmass ? s.rmass[i] : s.mass[s.type[i]]);
              });
        }
        return;
      }
#endif
    }
    atom->sync(Device, X_MASK | (predict ? V_MASK : 0));
    if (!r.messages.empty()) {
      auto transfer = [&](bool velocity) {
        const int ns = r.sources.size(), nr = r.targets.size();
        r.wire.post(false);
        if (r.wire.uses_ucp()) {
          ++whole_seeds;
        }
        pack_owner<<<std::max(1, (3 * ns + 127) / 128), 128, 0, stream>>>(
            state, r.sources.data(), ns, velocity, r.wire.signal());
        r.wire.finish();
        if (nr) {
          unpack_owner<<<(3 * nr + 127) / 128, 128, 0, stream>>>(
              state, r.targets.data(), nr, velocity, r.wire.reply());
        }
      };
      transfer(false);
      if (predict) {
        transfer(true);
      }
    }
    if (predict && !r.messages.empty()) {
      ++seeds;
    }
    r.seeded = predict;
  }

  // On one shared-memory node the panel completes the entire reverse.
  // A distributed displacement vote still needs a ticket on sparse ranks.
  bool uses_wire() const {
    return cache->multi_node || !cache->messages.empty();
  }

  void start() {
    coordinates();
    moved_copies = false;
    if (reverse && uses_wire()) {
      cache->wire.post();
    }
    pending = true;
  }

  void complete(bool reject = false, int count = 1) {
    if (!pending) {
      return;
    }
    auto& layout = *cache;
    const int previous = layout.wire.sent_early;
    if (reverse && uses_wire()) {
      layout.wire.finish(reject, count);
    }
    if (!reject) {
      early_steps += layout.wire.sent_early - previous;
    }
    layout.panel.check_error();
    pending = false;
    if (reject) {
      layout.seeded = false;
    } else {
      atom->modified(Device, X_MASK | F_MASK | (advance ? V_MASK : 0));
      steps += count;
    }
  }

  bool prepare_self(LAMMPS* lmp, CommKokkos* comm) {
    atom = static_cast<AtomKokkos*>(lmp->atom);
    if (comm->forward_comm_legacy || comm->forward_comm_on_host ||
        !atom->avec->comm_x_only || atom->avecKK->bonus_flag || !atom->nlocal ||
        atom->avecKK->datamask_comm != X_MASK ||
        !std::is_same_v<KK_FLOAT, double> ||
        !std::is_same_v<KK_ACC_FLOAT, double> ||
        decltype(atom->k_x)::NEED_TRANSFORM ||
        decltype(atom->k_f)::NEED_TRANSFORM) {
      return false;
    }
    self_map = comm->self_images();
    if (self_map.count != atom->nghost) {
      return false;
    }
    images = {self_map.owner.data(), self_map.flag.data(), self_map.pbc.data(),
              int(self_map.pbc.stride(0)), int(self_map.pbc.stride(1))};
    bind_state(lmp, nullptr, atom->nlocal, atom->nlocal + atom->nghost);
    return true;
  }

  bool prepare(LAMMPS* lmp,
               CommKokkos* comm,
               const ResidentSpec& next,
               bool integrate) {
    using namespace ResidentImpl;
    atom = static_cast<AtomKokkos*>(lmp->atom);
    auto* halo = comm->direct_halo();
    const auto x = atom->k_x.view_device();
    const auto f = atom->k_f.view_device();
    auto* fx = reinterpret_cast<double*>(f.data());
    auto* xx = reinterpret_cast<double*>(x.data());
    const bool gpu_aware = lmp->kokkos->gpu_aware_flag;
    if (!cache) {
      cache = std::make_shared<ResidentLayout>(lmp->world);
    }
    auto& r = *cache;
    advance = integrate && next.needs_reverse;
    int reuse = r.current(next, lmp->force->pair->list, fx, xx, gpu_aware,
                          advance || (motion && next.needs_reverse), motion);
    if (MPI_Allreduce(MPI_IN_PLACE, &reuse, 1, MPI_INT, MPI_MIN, lmp->world) !=
        MPI_SUCCESS) {
      lmp->error->one(FLERR, "Could not agree on Kokkos halo reuse");
    }
    if (!reuse &&
        !r.build(*halo, *comm, next, lmp->force->pair->list, fx, xx, gpu_aware,
                 advance || (motion && next.needs_reverse), motion)) {
      r.valid = false;
      return false;
    }
    reverse = next.needs_reverse;
    cooperative_blocks = 0;
    if (reverse && r.multi_node) {
      const int width = PlaneTile::width;
      const int required =
          std::max({1, (3 * r.recv.size() + width - 1) / width,
                    (3 * r.cross + width - 1) / width, r.urgent.size()});
      int dev = 0, supported = 0, sms = 0, blocks = 0;
      const bool queried =
          cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch,
                                 dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) ==
              cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocks, exchange_force<false>, width, 0) == cudaSuccess;
      if (!queried) {
        MPI_Abort(r.world, 1);
      }
      if (motion) {
        int sampled = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &sampled, exchange_force<true>, width, 0) != cudaSuccess) {
          MPI_Abort(r.world, 1);
        }
        blocks = std::min(blocks, sampled);
      }
      int capable = supported && required <= blocks * sms;
      MPI_Allreduce(MPI_IN_PLACE, &capable, 1, MPI_INT, MPI_MIN, r.world);
      if (capable) {
        cooperative_blocks = required;
      }
    }

    if (!active || !(advance || (motion && next.needs_reverse)) || !reuse) {
      r.seeded = false;
    }
    bind_state(lmp, r.shadow.data(), r.n, r.total);
    return true;
  }

  void bind_state(LAMMPS* lmp, ResidentImpl::Mirror* shadow, int n, int total) {
    auto* xx = reinterpret_cast<double*>(atom->k_x.view_device().data());
    auto* fx = reinterpret_cast<double*>(atom->k_f.view_device().data());
    const auto v = atom->k_v.view_device();
    box = lmp->domain;
    update = lmp->update;
    if (box->box_change && !cell.data()) {
      cell = decltype(cell)("halo:cell");
    }
    double dt = lmp->update->dt;
    state = {
        xx,
        reinterpret_cast<double*>(v.data()),
        fx,
        atom->k_type.view_device().data(),
        reinterpret_cast<const double*>(atom->k_mass.view_device().data()),
        atom->rmass ? reinterpret_cast<const double*>(
                          atom->k_rmass.view_device().data())
                    : nullptr,
        shadow,
        n,
        total,
        static_cast<int>(v.stride(0)),
        static_cast<int>(v.stride(1)),
        {{box->xprd, box->yprd, box->zprd}, {box->xy, box->xz, box->yz}},
        box->box_change ? cell.data() : nullptr,
        dt,
        dt * lmp->force->ftm2v,
        !atom->rmass && atom->ntypes == 1 && atom->mass ? atom->mass[1] : 0.0};
  }

  void record(cudaStream_t stream,
              bool before,
              ResidentImpl::Finish mode,
              bool linked = false,
              bool more = false,
              bool trial = false,
              double* pressure = nullptr) {
    using namespace ResidentImpl;
    auto& r = *cache;
    auto blocks = [](int n) {
      return std::max(1, (3 * n + PlaneTile::width - 1) / PlaneTile::width);
    };
    const auto gate = r.panel.gate();
    constexpr int width = PlaneTile::width;
    const bool drift = mode == Finish::Advance && advance;
    if (before) {
      if (!linked || !drift) {
        publish_x<<<blocks(r.send.size()), width, 0, stream>>>(
            state, r.send.data(), r.send.size(), gate);
      }
      const int cleared = linked && drift ? state.n : 0;
      const bool compact = r.compact_clear;
      const int work =
          std::max((compact ? state.n : state.all) - cleared, r.cross);
      const auto gather = compact ? import_x<true> : import_x<false>;
      gather<<<r.coords.size() + blocks(work), width, 0, stream>>>(
          state, r.recv.data(), r.coords.data(), r.coords.size(),
          r.groups.data(), r.cross, gate, cleared);
      return;
    }
    if (!reverse) {
      if (r.panel.fence(stream) != cudaSuccess) {
        MPI_Abort(r.world, 1);
      }
      return;
    }

    const auto signal = r.wire.signal();
    const auto reply = r.wire.reply();
    const ImageVirial image{state.x, state.all, pressure};
    if (cooperative_blocks) {
      Exchange exchange{state.f,          r.recv.data(),
                        r.recv.size(),    gate,
                        r.urgent.data(),  r.urgent.size(),
                        r.partial.data(), r.groups.data(),
                        r.cross,          r.terms.data(),
                        r.peers.data(),   signal,
                        !trial,           image};
      const auto kernel =
          pressure ? exchange_force<true> : exchange_force<false>;
      void* args[] = {&exchange};
      if (cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
                                      dim3(cooperative_blocks), dim3(width),
                                      args, 0, stream) != cudaSuccess) {
        MPI_Abort(r.world, 1);
      }
    } else {
      const auto send = pressure ? publish_f<true> : publish_f<false>;
      send<<<blocks(r.recv.size()), width, 0, stream>>>(
          state.f, r.recv.data(), r.recv.size(), gate, image);
      if (r.urgent.size()) {
        plane_force<<<r.urgent.size(), width, 0, stream>>>(
            r.urgent.data(), r.partial.data(), gate);
      }
      if (uses_wire()) {
        aggregate<<<blocks(r.cross), width, 0, stream>>>(
            state.f, r.groups.data(), r.cross, r.terms.data(), r.peers.data(),
            signal, !trial);
      }
    }
    if (r.deferred.size()) {
      plane_force<<<r.deferred.size(), width, 0, stream>>>(
          r.deferred.data(), r.partial.data(), gate);
    }
    const int local = r.groups.size() - r.cross;
    if ((linked || more) && drift) {
      if (local) {
        advance_publish<false><<<blocks(local), width, 0, stream>>>(
            state, r.groups.data() + r.cross, local, r.terms.data(),
            r.send.data(), r.peers.data(), signal, reply, gate);
      }
      // A rank without a cross-node row still retires its wire ticket
      // and publishes the X panel to every local peer.
      advance_publish<true><<<blocks(r.cross), width, 0, stream>>>(
          state, r.groups.data(), r.cross, r.terms.data(), r.send.data(),
          r.peers.data(), signal, reply, gate, r.supplied);
      return;
    }
    if (local) {
      local_force<<<blocks(local), width, 0, stream>>>(
          state, r.groups.data() + r.cross, local, r.terms.data(), signal,
          drift);
    }
    if (mode == Finish::Moments && r.early_moments()) {
      // The kinetic kernel acquires the owner receipt after loading its
      // local half-kick inputs. The map consumes the mirror suffix.
      return;
    }
    if (uses_wire()) {
      // Uncaptured rebuilds can return forces directly to the submitting
      // thread. Do not spin on the device while the host issues transfers.
      if (mode == Finish::Rebuild) {
        r.wire.finish();
      } else {
        r.wire.capture_wait(stream);
      }
    }
    if (r.cross) {
      const auto finish = drift                     ? integrate<Finish::Advance>
                          : mode == Finish::Observe ? integrate<Finish::Observe>
                                                    : integrate<Finish::Force>;
      finish<<<blocks(r.cross), width, 0, stream>>>(
          state, r.groups.data(), r.cross, r.peers.data(), reply);
    }
  }
};
}  // namespace LAMMPS_NS::deepmd_resident
#endif
#endif
