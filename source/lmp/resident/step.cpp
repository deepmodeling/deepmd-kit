// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "step.h"

#ifdef DP_KOKKOS_GRAPH_VIEW
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "atom_kokkos.h"
#include "atom_vec.h"
#include "boundary.h"
#include "comm_kokkos.h"
#include "compute.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "integrate.h"
#include "kokkos.h"
#include "lammps.h"
#include "modify_kokkos.h"
#include "neighbor.h"
#include "neighbor_kokkos.h"
#include "output.h"
#include "pair.h"
#include "replica.h"

namespace LAMMPS_NS {
namespace deepmd_resident {

#ifdef DP_LMP_AFFINE_STEP
using ResidentImpl::image_blocks;
static __global__ void native_virial(
    const double* x, const double* f, int n, double* tensor, double scale) {
  ResidentImpl::image_moment<false>(x, f, n, tensor, scale, 0);
}

void image_tensor(void* stream,
                  const double* x,
                  const double* f,
                  int n,
                  double* tensor,
                  double scale) {
  native_virial<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      x, f, n, tensor, scale);
}
#endif

// Leave a full border list for callbacks that can inspect arbitrary
// images. A scheduled observer needs it only on a step when it runs.
bool pair_images_only(LAMMPS* lmp, Fix* integrator) {
  using namespace FixConst;
  if (!integrator || integrator->igroup ||
      integrator->execution_space != Device) {
    return false;
  }
  for (auto* fix : lmp->modify->get_fix_list()) {
    if (fix->comm_forward || fix->comm_reverse) {
      return false;
    }
    if (fix == integrator) {
      continue;
    }
    const int mask = lmp->modify->get_fix_mask(fix);
    if (mask & (INITIAL_INTEGRATE | FINAL_INTEGRATE | POST_INTEGRATE |
                PRE_EXCHANGE | PRE_NEIGHBOR | POST_NEIGHBOR | POST_FORCE_ANY)) {
      return false;
    }
  }
  for (auto* c : lmp->modify->get_compute_list()) {
    if (c->comm_forward || c->comm_reverse || c->peratom_flag ||
        c->local_flag || c->tempbias || c->pergrid_flag) {
      return false;
    }
  }
  return true;
}

#ifdef LMP_KOKKOS_STEP_BATCH
using StepDriver = PairKokkosStep::Batch;
#else
using StepDriver = PairKokkosStep::Driver;
#endif

// The last drift in a segment is conditional. Sample the same unwrapped
// positions as NeighborKokkos, before the final model evaluation. Publish a
// ticket so the host cannot mistake a previous check for this one.
static __global__ void displacement(const double* x,
                                    const KK_FLOAT* previous,
                                    int n,
                                    double limit,
                                    CommKokkosWire::Signal signal) {
  using Word = WireImpl::Word;
  using DeviceWord = cuda::atomic_ref<Word, cuda::thread_scope_device>;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool moved = false;
  if (i < n) {
#ifdef LMP_KOKKOS_DISTANCE_SAMPLE
    moved = !(NeighborKokkos::DistanceSample::squared(
                  x + 3 * i, previous + 3 * i) <= limit);
#else
    const double dx = x[3 * i] - previous[3 * i];
    const double dy = x[3 * i + 1] - previous[3 * i + 1];
    const double dz = x[3 * i + 2] - previous[3 * i + 2];
    moved = !(dx * dx + dy * dy + dz * dz <= limit);
#endif
  }
  const int any = __syncthreads_or(moved);
  if (threadIdx.x) {
    return;
  }
  DeviceWord hits(signal.state[4]), blocks(signal.state[1]);
  if (any) {
    hits.store(1, cuda::memory_order_relaxed);
  }
  if (blocks.fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x) {
    blocks.store(0, cuda::memory_order_relaxed);
    const Word flag = hits.exchange(0, cuda::memory_order_relaxed);
    WireImpl::System(signal.mail->moved)
        .store(((signal.state[0] + 1) << 1) | flag, cuda::memory_order_release);
  }
}

class ResidentStep final : public StepDriver {
 public:
  ResidentStep(LAMMPS* lmp,
               PairKokkosResident* pair,
               bool integrate,
               bool prune,
               const KokkosMotion* motion,
               Fix* integrator,
               std::shared_ptr<ResidentLayout>& layout)
      : replica{layout},
        lmp(lmp),
        provider(pair),
        integrate(integrate),
        prune(prune),
        integrator(integrator) {
    replica.motion = motion;
    if (prune) {
      for (auto* fix : lmp->modify->get_fix_list()) {
        if (lmp->modify->get_fix_mask(fix) & FixConst::END_OF_STEP) {
          observers.push_back(fix);
        }
      }
    }
    if (layout) {
      for (size_t i = 0; i < layout->saved.size(); ++i) {
        graphs[i].exec = std::exchange(layout->saved[i], nullptr);
      }
      layout->valid = layout->seeded = false;
    }
    provider->resident_enable(true);
    provider->reverse_rebuilt = [this](int eflag, int vflag) {
      if (!replica.active || (eflag & ~1) || (vflag & ~3)) {
        return false;
      }
      // The pair has published fresh graph handles. Rebind after borders
      // before folding forces and keep the same routes for the next replay.
      computed(eflag, vflag, true);
      refreshed = true;
      if (!replica.active || !spec.needs_reverse) {
        return false;
      }
      auto& routes = *replica.cache;
      if (replica.uses_wire()) {
        routes.wire.post();
      }
      // Only the next replay seeds the new mirror positions and velocities.
      replica.record(LMPDeviceType().cuda_stream(), false,
                     ResidentImpl::Finish::Rebuild);
      routes.panel.check_error();
      return true;
    };
  }

  ~ResidentStep() override {
    provider->reverse_rebuilt = {};
    retire_stream(lmp->world);
    if (!std::uncaught_exceptions()) {
      if (replica.cache) {
        replica.cache->wire.retire();
      }
      if (replica.active) {
        replica.cache->panel.check_error();
      }
      if (replica.cache) {
        auto& saved = replica.cache->saved;
        saved.resize(NGRAPHS);
        for (int i = 0; i < NGRAPHS; ++i) {
          saved[i] = std::exchange(graphs[i].exec, nullptr);
        }
      }
      report();
    }
    for (auto& g : graphs) {
      if (g.exec) {
        cudaGraphExecDestroy(g.exec);
      }
    }
    if (capture) {
      cudaStreamDestroy(capture);
    }
    provider->resident_enable(false);
  }
  ResidentStep(const ResidentStep&) = delete;
  ResidentStep& operator=(const ResidentStep&) = delete;

  Result forward(int eflag, int vflag, bool can_fuse) override {
    full = eflag || vflag;
    const bool pressure_only =
        !eflag && vflag && replica.motion && spec.needs_reverse;
    if ((eflag & ~1) || (vflag & ~3) || !ready ||
        (full && !spec.graph && !(pressure_only && spec.force_graph))) {
      return NATIVE;
    }
    // A new producer key takes an eager evaluation and a capture. If
    // either is unavailable, the full graph can still serve later steps.
    if ((!full || pressure_only) && !spec.force_graph && force_probes < 2) {
      ++force_probes;
      return NATIVE;
    }
    bind_halo();
    const bool advance =
        can_fuse && integrate && (self || (replica.active && replica.advance));
    const bool observe = !advance && integrate && prune && replica.active &&
                         replica.advance && read_only_output();
    affine = false;
    bool can_moment = false;
#ifdef DP_LMP_AFFINE_STEP
    can_moment =
        consecutive && pressure_only && spec.force_graph && replica.active;
    if (full && !spec.graph && !can_moment) {
      return NATIVE;
    }
    if (consecutive && replica.motion && (self || replica.active)) {
      affine = boundary.begin(lmp, integrator, vflag, replica);
    }
#endif
    moment = affine && can_moment;
    if (full && !spec.graph && !moment) {
      return NATIVE;
    }
    auto& g = graphs[moment    ? IMAGE
                     : affine  ? AFFINE + full
                     : observe ? OBSERVE + full
                               : 2 * full + advance];
    prepare(g, advance, 1, nullptr, 0, false, false, observe);
    const auto stream = LMPDeviceType().cuda_stream();
    prepare_exchange(stream);
    launch(g.exec, stream);
#ifdef DP_LMP_AFFINE_STEP
    if (affine) {
      boundary.offer_sample(lmp);
    }
#endif
    ++launches;
    finish_exchange(advance, observe);
    ++calls;
    if (full && !moment) {
      ++full_calls;
    } else if (spec.force_graph) {
      ++force_calls;
      image_steps += moment;
    }
    const double* values = nullptr;
#ifdef DP_LMP_AFFINE_STEP
    if (affine) {
      values = boundary.finish(lmp, replica);
      replica.moved_copies = true;
      ++affine_steps;
      moment_words = boundary.transmitted();
      bound_samples = boundary.bounds;
      distance_samples = boundary.samples;
      global_samples = boundary.global_samples;
    }
#endif
    tally(eflag, vflag, values);
    return (advance || affine) ? FUSED : PAIR;
  }

#ifdef LMP_KOKKOS_STEP_BATCH
  int fused_steps(int available,
                  int period,
                  const KK_FLOAT* previous,
                  double limit,
                  bool& rebuild) override {
    // Every segment needs a nonempty prefix before its last exchange.
    // Bound the number of copies of the child model in an executable.
    rebuild = false;
    if (!ready || !integrate || !spec.trial || !spec.force_graph ||
        period < 2 || period > 20 || available < std::max(2, period - 1)) {
      return 0;
    }
    bind_halo();
    if (!replica.active || !replica.advance || !replica.cache->multi_node) {
      return 0;
    }
    full = false;
    affine = false;
    const int length = std::min(available, period);
    const int repeats = std::max(1, available / period);
    const bool vote = length == period;
    const bool chain = repeats > 1;
    auto& first = graphs[chain ? START : vote ? SINGLE : PREFIX];
    // Capture and instantiate before any kernel starts waiting for progress.
    prepare(first, true, length, vote ? previous : nullptr, limit, false,
            chain);
    if (chain) {
      if (repeats > 2) {
        prepare(graphs[MIDDLE], true, length, previous, limit, true, true);
      }
      prepare(graphs[LAST], true, length, previous, limit, true, false);
    }
    const auto stream = LMPDeviceType().cuda_stream();
    auto& wire = replica.cache->wire;
    auto& panel = replica.cache->panel;
    if (vote) {
      panel.prepare_votes(lmp->world);
    }
    replica.start();
    launch(first.exec, stream);
    int touched = 0;
    for (int k = 0; k < repeats; ++k) {
      if (k) {
        wire.post();
        replica.pending = true;
      }
      ++launches;
      ++segments;
      touched += length;
      segment_steps += length;
      longest = std::max(longest, length);
      replica.complete(false, length - 1);
      wire.post();
      replica.pending = true;
      if (vote) {
        ++votes;
        rebuild = panel.any_moved(wire.displacement());
      }
      if (!rebuild && k + 1 < repeats) {
        // Stream order keeps the next graph behind the accepted trial. Its
        // receive slot becomes reusable when the host retires this exchange.
        auto& next = graphs[k + 2 < repeats ? MIDDLE : LAST];
        launch(next.exec, stream);
        ++pipelined;
      }
      replica.complete(rebuild);
      if (rebuild) {
        ++rejected;
        LMPDeviceType().fence();
        break;
      }
    }
    calls += touched - int(rebuild);
    force_calls += touched - int(rebuild);
    return touched;
  }
#endif

  void computed(int eflag, int vflag, bool rebuilt) override {
    if (refreshed) {
      refreshed = false;
      return;
    }
    full = eflag || vflag;
    const bool scalar = !(eflag & ~1) && !(vflag & ~3);
    if (replica.cache) {
      replica.cache->seeded = false;
      replica.moved_copies = false;
      if (rebuilt) {
        replica.cache->valid = false;
      }
    }
    ++native;
    refresh(rebuilt, scalar);
  }

 private:
  ReplicaStep replica;

  void bind_halo() {
    if (first_halo) {
      replica.active = replica.prepare(lmp, first_halo, spec, integrate);
      first_halo = nullptr;
    }
  }

  bool read_only_output() const {
#if LMP_KOKKOS_STEP_BATCH >= 2
    return thermo_only && !observer_due();
#else
    return false;
#endif
  }

  bool needs_borders() const {
    const auto step = lmp->update->ntimestep;
    // Thermo fields, dumps and restarts can depend on arbitrary computes,
    // including neighbor lists with a larger cutoff than this pair.
    if (step == lmp->output->next) {
      return !read_only_output();
    }
    return observer_due();
  }

  bool observer_due() const {
    const auto step = lmp->update->ntimestep;
    for (const auto* fix : observers) {
      if (fix->nevery <= 0 || step % fix->nevery == 0) {
        return true;
      }
    }
    return false;
  }

  void prepare_exchange(cudaStream_t stream) {
    if (replica.active) {
      replica.start();
    } else if (self) {
      replica.atom->sync(Device,
                         X_MASK | V_MASK | TYPE_MASK | MASS_MASK | RMASS_MASK);
      replica.update_cell(stream);
    } else {
      lmp->comm->forward_comm();
      lmp->update->integrate->force_clear();
      static_cast<AtomKokkos*>(lmp->atom)->sync(
          Device, lmp->force->pair->datamask_read);
    }
  }

  void finish_exchange(bool advance, bool observe) {
    if (replica.active) {
      replica.complete();
      if (integrate && !advance && !observe) {
        replica.cache->seeded = false;
      }
      if (spec.prunable_ghosts && needs_borders()) {
        lmp->comm->forward_comm();
      }
    } else if (self) {
      replica.atom->modified(Device, X_MASK | F_MASK | (advance ? V_MASK : 0));
      ++self_calls;
    } else {
      static_cast<AtomKokkos*>(lmp->atom)->modified(Device, F_MASK);
      if (spec.needs_reverse) {
        lmp->comm->reverse_comm();
      }
      ++native_comm;
    }
  }

  void tally(int eflag, int vflag, const double* values) {
    if (!full) {
      return;
    }
    double local[7];
    if (!values) {
      auto stream = LMPDeviceType().cuda_stream();
      if (!mapped) {
        check(cudaMemcpyAsync(local, thermo, sizeof(local),
                              cudaMemcpyDeviceToHost, stream));
      }
      check(cudaStreamSynchronize(stream));
      if (replica.active) {
        replica.cache->panel.check_error();
      }
      values = mapped ? mapped : local;
    }
    auto* pair = lmp->force->pair;
    if (eflag) {
      pair->eng_vdwl = values[0];
      pair->eng_coul = 0;
    }
    if (vflag) {
      std::copy_n(values + 1, 6, pair->virial);
    }
  }

  void refresh(bool rebuild, bool scalar) {
    if (rebuild) {
      ++rebuilds;
      force_probes = 0;
    }
    if (!scalar && rebuild) {
      finish_panel();
      self = ready = replica.active = false;
      first_halo = nullptr;
      return;
    }

    ResidentSpec next{};
    int valid = provider->resident_graph(next);
    int dim = 0;
    const double* values =
        valid && next.graph
            ? static_cast<const double*>(
                  lmp->force->pair->extract("resident_thermo", dim))
            : nullptr;
    if (dim != 1 || !values) {
      next.graph = nullptr;
    }
    // Other fixes may inspect ghosts outside the pair's own neighbor list.
    next.prunable_ghosts &= prune;
    auto* comm = dynamic_cast<CommKokkos*>(lmp->comm);
    auto* halo = comm ? comm->direct_halo() : nullptr;
    const int can_group = halo && provider->resident_capable();
    auto* atom = static_cast<AtomKokkos*>(lmp->atom);
    const int reusable =
        !rebuild && valid && ready && spec.graph == next.graph &&
        spec.force_graph == next.force_graph &&
        spec.generation == next.generation &&
        spec.completion == next.completion &&
        spec.needs_reverse == next.needs_reverse &&
        spec.prunable_ghosts == next.prunable_ghosts &&
        bool(can_group) == replica.active &&
        (!replica.active ||
         (replica.cache &&
          replica.cache->current(
              next, lmp->force->pair->list,
              reinterpret_cast<const double*>(atom->k_f.view_device().data()),
              reinterpret_cast<const double*>(atom->k_x.view_device().data()),
              lmp->kokkos->gpu_aware_flag,
              (integrate || replica.motion) && next.needs_reverse,
              replica.motion)));
    int state[] = {valid,
                   valid && next.needs_reverse,
                   valid && !next.needs_reverse,
                   can_group,
                   reusable,
                   next.prunable_ghosts,
                   next.force_graph != nullptr,
                   next.graph != nullptr,
                   valid && next.trial};
    if (MPI_Allreduce(MPI_IN_PLACE, state, 9, MPI_INT, MPI_MIN, lmp->world) !=
        MPI_SUCCESS) {
      lmp->error->one(FLERR, "Could not agree on Kokkos graph availability");
    }
    if (!state[6]) {
      next.force_graph = nullptr;
    }
    if (!state[7]) {
      next.graph = nullptr;
    }
    next.trial = state[8];
    ready = state[0] && (state[1] || state[2]) && (state[6] || state[7]);
    if (thermo != values) {
      thermo = values;
      mapped = nullptr;
      if (thermo) {
        // Resolve the output memory space only when the provider changes it.
        cudaPointerAttributes attr{};
        check(cudaPointerGetAttributes(&attr, thermo));
        if (attr.type == cudaMemoryTypeHost) {
          mapped = static_cast<const double*>(attr.hostPointer);
        }
      }
    }
    if (state[4]) {
      spec.trial = next.trial;
      return;
    }
    finish_panel();
    // Native energy or virial evaluations can use the same exchange even
    // when the pair has not yet exported a force-only graph.
    if (!ready) {
      self = false;
      // A new neighbor list may need one native evaluation before its
      // graph is available. Build its routes once, from the new spec.
      if (rebuild || !state[3]) {
        replica.active = false;
      }
      return;
    }
    next.prunable_ghosts = state[5];
    self = !next.needs_reverse && comm && comm->nprocs == 1 &&
           replica.prepare_self(lmp, comm);
    first_halo = state[3] && !replica.cache ? comm : nullptr;
    replica.active =
        state[3] && !first_halo && replica.prepare(lmp, comm, next, integrate);
    spec = next;
    for (auto& g : graphs) {
      g.dirty = true;
    }
  }

 private:
  void finish_panel() {
    if (!replica.active) {
      return;
    }
    LMPDeviceType().fence();
    replica.cache->wire.retire();
    replica.cache->panel.check_error();
  }

  enum {
    OBSERVE = 4,
    AFFINE = 6,
    SINGLE = 8,
    PREFIX,
    START,
    MIDDLE,
    LAST,
    IMAGE,
    NGRAPHS
  };
  struct Graph {
    cudaGraphExec_t exec{};
    double dt = 0;
    const KK_FLOAT* previous{};
    double limit{};
    int length{};
    bool dirty = true;
  } graphs[NGRAPHS];
  cudaStream_t capture{};

  void prepare(Graph& g,
               bool advance,
               int length = 1,
               const KK_FLOAT* previous = nullptr,
               double limit = 0,
               bool carried = false,
               bool more = false,
               bool observe = false) {
    if (!g.dirty && (!(advance || observe) || g.dt == lmp->update->dt) &&
        g.previous == previous && g.limit == limit && g.length == length) {
      return;
    }
    g.previous = previous;
    g.limit = limit;
    g.length = length;
    if (advance || observe) {
      g.dt = lmp->update->dt;
      replica.state.dt = g.dt;
      replica.state.dtf = g.dt * lmp->force->ftm2v;
    }
    struct TemporaryGraph {
      cudaGraph_t handle{};
      ~TemporaryGraph() {
        if (handle) {
          cudaGraphDestroy(handle);
        }
      }
    } outer;
    auto& exec = g.exec;
    auto& graph = outer.handle;
    cudaGraphNode_t child{};
    check(cudaGraphCreate(&graph, 0));
    auto append = [&](cudaGraph_t subgraph) {
      cudaGraphNode_t old = child;
      check(cudaGraphAddChildGraphNode(&child, graph, old ? &old : nullptr,
                                       old ? 1 : 0, subgraph));
    };
    auto phase = [&](bool before, bool linked, bool trial) {
      check(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal));
      if (before && trial) {
        const auto& s = replica.state;
        displacement<<<std::max(1, (s.n + 255) / 256), 256, 0, capture>>>(
            s.x, previous, s.n, limit, replica.cache->wire.signal());
      }
      if (self) {
        const auto& s = replica.state;
        if (before) {
          ResidentImpl::
              local_images<<<(3 * s.all + 191) / 192, 192, 0, capture>>>(
                  s, replica.images);
        } else if (advance) {
          ResidentImpl::
              local_advance<<<(3 * s.n + 191) / 192, 192, 0, capture>>>(s);
        }
      } else {
        using ResidentImpl::Finish;
        const auto finish = affine    ? Finish::Moments
                            : advance ? Finish::Advance
                            : observe ? Finish::Observe
                                      : Finish::Force;
        double* image = nullptr;
#ifdef DP_LMP_AFFINE_STEP
        if (moment && !before) image = pressure.data();
#endif
        replica.record(capture, before, finish, linked, more, trial, image);
      }
#ifdef DP_LMP_AFFINE_STEP
      if (affine && !before) {
        boundary.record(capture, replica, full && !moment ? thermo : nullptr,
                        moment ? pressure.data() : nullptr);
      }
#endif
      auto status = cudaGetLastError();
      TemporaryGraph part;
      check(cudaStreamEndCapture(capture, &part.handle));
      check(status);
      append(part.handle);
    };
    if ((self || replica.active) && !capture) {
      check(cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking));
    }
#ifdef DP_LMP_AFFINE_STEP
    if (moment && !pressure.data()) {
      pressure = decltype(pressure)("motion:pressure", 6 * image_blocks);
    }
#endif
    for (int i = 0; i < length; ++i) {
      const bool trial = previous && i + 1 == length;
      if (self || replica.active) {
        phase(true, carried || i > 0, trial);
      }
      append(static_cast<cudaGraph_t>((full && !moment) || !spec.force_graph
                                          ? spec.graph
                                          : spec.force_graph));
      if (replica.active || (self && (advance || affine))) {
        phase(false, i + 1 < length, trial);
      }
    }
    if (exec) {
      cudaGraphExecUpdateResult result;
#if CUDART_VERSION >= 12000
      cudaGraphExecUpdateResultInfo info{};
      cudaError_t rc = cudaGraphExecUpdate(exec, graph, &info);
      result = info.result;
#else
      cudaGraphNode_t bad{};
      cudaError_t rc = cudaGraphExecUpdate(exec, graph, &bad, &result);
#endif
      if (rc == cudaSuccess && result == cudaGraphExecUpdateSuccess) {
        ++updates;
      } else {
        if (rc != cudaSuccess && rc != cudaErrorGraphExecUpdateFailure) {
          check(rc);
        }
        cudaGetLastError();
        ++failed_updates;
        check(cudaGraphExecDestroy(exec));
        exec = nullptr;
      }
    }
    if (!exec) {
      check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      ++instances;
    }
    g.dirty = false;
  }

 public:
  void report() {
    if (calls && !lmp->comm->me) {
      utils::logmesg(
          lmp,
          "ResidentStep steps={} full={} force_only={} instances={} updates={} "
          "update_failed={} native={} rebuilds={} panel_steps={} seeds={} "
          "self_steps={} "
          "pair_steps={} transport={} force_row_bytes={} launches={} "
          "segments={} segment_steps={} max_length={} segment_votes={} "
          "vote_rejected={} pipelined={} early_steps={} wire_binds={} "
          "wire_retargets={} cooperative_blocks={} affine_steps={} "
          "moment_bytes={} direct_sum={} distance_samples={} image_steps={} "
          "global_samples={} leader_ucp_steps={} bound_samples={}\n",
          calls, full_calls, force_calls, instances, updates, failed_updates,
          native, rebuilds, replica.steps, replica.seeds, self_calls,
          native_comm,
          replica.active ? replica.cache->wire.transport()
                         : (self ? "self" : "native"),
          3 * sizeof(double), launches, segments, segment_steps, longest, votes,
          rejected, pipelined, replica.early_steps,
          replica.cache ? replica.cache->wire.connections : 0,
          replica.cache ? replica.cache->wire.retargets : 0,
          replica.cooperative_blocks, affine_steps,
          moment_words * sizeof(double),
          int(affine_steps && replica.cache &&
              replica.cache->moments.direct_sum()),
          distance_samples, image_steps, global_samples,
          replica.cache ? replica.cache->moments.ucp_count[0] : 0,
          bound_samples);
    }
    if (replica.cache) {
      auto& m = replica.cache->moments;
      if (m.ucp_count[0] || m.mpi_count[0]) {
        std::fprintf(
            stderr,
            "LeaderStats rank=%d steps=%d affine=%d samples=%d ucp_sum=%d "
            "ucp_max=%d mpi_sum=%d mpi_max=%d\n",
            lmp->comm->me, calls + native, affine_steps, global_samples,
            m.ucp_count[0], m.ucp_count[1], m.mpi_count[0], m.mpi_count[1]);
        for (int i = 0; i < 2; ++i) {
          m.ucp_count[i] = m.mpi_count[i] = 0;
        }
      }
    }
  }

 private:
  void launch(cudaGraphExec_t exec, cudaStream_t stream) {
    // Serialize every use of the model's storage, even across caller streams.
    auto done = static_cast<cudaEvent_t>(spec.completion);
    check(cudaStreamWaitEvent(stream, done, 0));
    check(cudaGraphLaunch(exec, stream));
    // An untracked launch cannot safely unwind or retire its storage.
    if (cudaEventRecord(done, stream) != cudaSuccess) {
      MPI_Abort(lmp->world, 1);
      std::abort();
    }
  }

  void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
      // A graph may already be waiting for our decision and other ranks
      // may have posted receives. Neither a stream fence nor unwinding can
      // make progress after a failed launch in this interval.
      if (replica.pending) {
        std::fprintf(stderr, "Kokkos halo graph launch failed: %s\n",
                     cudaGetErrorString(rc));
        MPI_Abort(lmp->world, 1);
        std::abort();
      }
      lmp->error->one(FLERR, "Kokkos step graph failed: {}",
                      cudaGetErrorString(rc));
    }
  }
  LAMMPS* lmp;
  PairKokkosResident* provider{};
  std::vector<Fix*> observers;
  ResidentSpec spec{};
  const double *thermo{}, *mapped{};
  CommKokkos* first_halo{};
  bool full{}, refreshed{};
  int force_probes{};
  int full_calls{}, force_calls{}, calls{}, instances{}, updates{}, native{},
      rebuilds{}, failed_updates{};
  int self_calls{}, native_comm{};
  int launches{}, segments{}, segment_steps{}, longest = 1, votes{}, rejected{},
                                               pipelined{};
  bool ready{}, integrate{}, prune{}, self{};
  Fix* integrator{};
  bool affine{};
  bool moment{};
  int image_steps{}, global_samples{}, bound_samples{};
  int affine_steps{}, moment_words{}, distance_samples{};
#ifdef DP_LMP_AFFINE_STEP
  Boundary boundary;
  Kokkos::View<double*, LMPDeviceType> pressure;
#endif
};
}  // namespace deepmd_resident

std::unique_ptr<PairKokkosStep::Driver> PairKokkosResident::make_step_driver(
    LAMMPS* lmp) {
  auto* atom = static_cast<AtomKokkos*>(lmp->atom);
  auto* modify = static_cast<ModifyKokkos*>(lmp->modify);
  auto* pair = lmp->force->pair;
  int allowed = resident_capable() && pair->execution_space == Device &&
                atom->avec->comm_f_only && atom->avec->size_reverse == 3 &&
                std::is_same_v<KK_FLOAT, double> &&
                std::is_same_v<KK_ACC_FLOAT, double> &&
                !decltype(atom->k_x)::NEED_TRANSFORM &&
                !decltype(atom->k_f)::NEED_TRANSFORM;

  // An independent kick can be recorded with the force graph. Integrators
  // that need global observables instead update their copies with the owners.
  bool independent = false;
  const KokkosMotion* motion = nullptr;
  Fix* integrator = nullptr;
  for (auto* fix : modify->get_fix_list()) {
    if (!fix->time_integrate) {
      continue;
    }
    if (integrator) {
      integrator = nullptr;
      break;
    }
    integrator = fix;
  }
  bool prune = false;
#ifdef DP_KOKKOS_MOTION
  const bool masses = !atom->rmass || lmp->comm->nprocs == 1 ||
                      (atom->avecKK->datamask_border & RMASS_MASK);
  if (integrator && !integrator->igroup &&
      integrator->execution_space == Device && masses) {
    int dim = 0;
    motion = static_cast<const KokkosMotion*>(
        integrator->extract("kick_drift/kk/v1", dim));
    prune = motion && deepmd_resident::pair_images_only(lmp, integrator);
    independent = motion && motion->independent && !lmp->domain->box_change &&
                  modify->check_fuse_integrate();
    if (!prune || (motion && motion->independent)) {
      motion = nullptr;
    }
  }
#endif
  int state[] = {allowed, independent, prune, motion != nullptr};
  if (MPI_Allreduce(MPI_IN_PLACE, state, 4, MPI_INT, MPI_MIN, lmp->world) !=
      MPI_SUCCESS) {
    lmp->error->one(FLERR, "Could not agree on the Kokkos step driver");
  }
  if (!state[0]) {
    return {};
  }
  return std::make_unique<deepmd_resident::ResidentStep>(
      lmp, this, state[1], state[2], state[3] ? motion : nullptr, integrator,
      layout_);
}
}  // namespace LAMMPS_NS
#endif
