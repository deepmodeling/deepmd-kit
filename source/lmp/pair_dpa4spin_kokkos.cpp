// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef LMP_KOKKOS
#include "pair_dpa4spin_kokkos.h"

#include <algorithm>
#include <type_traits>
#include <vector>

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

using namespace LAMMPS_NS;

namespace {
// Reduced Planck constant in eV.ps, which scales the stored magnetic force.
constexpr double kHBar = 6.5821191e-04;
}  // namespace

template <class DeviceType>
PairDPA4SpinKokkos<DeviceType>::PairDPA4SpinKokkos(LAMMPS* lmp)
    : PairDPA4Spin(lmp),
      compact_graph(lmp),
      multi_rank(false),
      canonical_source_csr(false),
      canonical_halo(false),
      reverse_used_host(false) {
  respa_enable = 0;
  kokkosable = 1;
  atomKK = (AtomKokkos*)atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | TYPE_MASK | SP_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | FM_MASK | ENERGY_MASK | VIRIAL_MASK;
  reverse_comm_device = 1;
}

template <class DeviceType>
int PairDPA4SpinKokkos<DeviceType>::model_device() {
  return kokkos_model_device<DeviceType>(error);
}

template <class DeviceType>
int PairDPA4SpinKokkos<DeviceType>::pack_reverse_comm(int n,
                                                      int first,
                                                      double* buf) {
  if (ghost_fold.folds_rows()) {
    return ghost_fold.pack_rows(n, first, buf);
  }
  reverse_used_host = true;
  atomKK->sync(Host, F_MASK | FM_MASK);
  double** f = atom->f;
  double** fm = atom->fm;
  int m = 0;
  const int last = first + n;
  for (int i = first; i < last; ++i) {
    buf[m++] = f[i][0];
    buf[m++] = f[i][1];
    buf[m++] = f[i][2];
    buf[m++] = fm[i][0];
    buf[m++] = fm[i][1];
    buf[m++] = fm[i][2];
  }
  return m;
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::unpack_reverse_comm(int n,
                                                         int* list,
                                                         double* buf) {
  if (ghost_fold.folds_rows()) {
    ghost_fold.unpack_rows(n, list, buf);
    return;
  }
  reverse_used_host = true;
  atomKK->sync(Host, F_MASK | FM_MASK);
  double** f = atom->f;
  double** fm = atom->fm;
  int m = 0;
  for (int i = 0; i < n; ++i) {
    const int j = list[i];
    f[j][0] += buf[m++];
    f[j][1] += buf[m++];
    f[j][2] += buf[m++];
    fm[j][0] += buf[m++];
    fm[j][1] += buf[m++];
    fm[j][2] += buf[m++];
  }
  atomKK->modified(Host, F_MASK | FM_MASK);
}

template <class DeviceType>
int PairDPA4SpinKokkos<DeviceType>::pack_reverse_comm_kokkos(
    int n, int first, DPA4SpinKokkosCommBuffer& buf) {
  if (ghost_fold.folds_rows()) {
    return ghost_fold.pack_rows(n, first, buf);
  }
  auto d_buf = buf.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  auto fm = atomKK->k_fm.template view<DeviceType>();
  const int first_i = first;
  Kokkos::parallel_for(
      "dpa4spin/kk:pack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
      KOKKOS_LAMBDA(const int i) {
        d_buf(6 * i + 0) = f(first_i + i, 0);
        d_buf(6 * i + 1) = f(first_i + i, 1);
        d_buf(6 * i + 2) = f(first_i + i, 2);
        d_buf(6 * i + 3) = fm(first_i + i, 0);
        d_buf(6 * i + 4) = fm(first_i + i, 1);
        d_buf(6 * i + 5) = fm(first_i + i, 2);
      });
  return n * 6;
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::unpack_reverse_comm_kokkos(
    int n, DAT::tdual_int_1d list, DPA4SpinKokkosCommBuffer& buf) {
  if (ghost_fold.folds_rows()) {
    ghost_fold.unpack_rows(n, list, buf);
    return;
  }
  auto d_buf = buf.template view<DeviceType>();
  auto d_list = list.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  auto fm = atomKK->k_fm.template view<DeviceType>();
  Kokkos::parallel_for(
      "dpa4spin/kk:unpack_rev", Kokkos::RangePolicy<DeviceType>(0, n),
      KOKKOS_LAMBDA(const int i) {
        const int j = d_list(i);
        f(j, 0) += d_buf(6 * i + 0);
        f(j, 1) += d_buf(6 * i + 1);
        f(j, 2) += d_buf(6 * i + 2);
        fm(j, 0) += d_buf(6 * i + 3);
        fm(j, 1) += d_buf(6 * i + 4);
        fm(j, 2) += d_buf(6 * i + 5);
      });
}

template <class DeviceType>
double PairDPA4SpinKokkos<DeviceType>::memory_usage() {
  double bytes = PairDPA4Spin::memory_usage() + compact_graph.memory_usage() +
                 ghost_fold.memory_usage() + halo_exchange.memory_usage();
  bytes +=
      compact_view_bytes(d_moment) + compact_view_bytes(d_atom_energy) +
      compact_view_bytes(d_out_force) + compact_view_bytes(d_out_force_mag) +
      compact_view_bytes(d_atom_virial) + compact_view_bytes(d_graph_virial) +
      compact_view_bytes(h_graph_virial_) +
      compact_view_bytes(compact_graph.force_target) +
      compact_view_bytes(d_magnetic_target_) +
      step_layout_.capacity() * sizeof(std::int64_t);
  return bytes;
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::init_style() {
  // Full neighbor-list request and the shared native-spin contract.
  PairDPA4Spin::init_style();

  // Spatial and spin fields must have independent DualView ownership flags.
  // Otherwise clearing magnetic forces can discard migrated atom velocities.
  if (((X_MASK | V_MASK | F_MASK) & (SP_MASK | FM_MASK | FML_MASK)) != 0) {
    error->all(FLERR,
               "pair style dpa4spin/kk requires distinct spatial and spin "
               "data masks; use LAMMPS 4 Jul 2026 or newer and rebuild the "
               "DeePMD-kit plugin against that LAMMPS build.");
  }

  // The constructor runs before LAMMPS confirms that KOKKOS is enabled, so
  // the virial of the graph is allocated here, once: its address stays fixed
  // from run to run, as the replay of a graph without halo nodes keys on it.
  if (!d_graph_virial.is_allocated()) {
    d_graph_virial =
        Kokkos::View<double[9], DeviceType>("dpa4spin/kk:graph_virial");
  }
  // Device residency is what the compact canonical ABI exists for: it is the
  // only schema whose inputs this style can hand over without a host round
  // trip.
  const auto canonical = [](const deepmd_compat::DeepSpin& model) {
    return model.uses_canonical_graph_inference();
  };
  if (!canonical(deep_spin) ||
      !std::all_of(ensemble.begin(), ensemble.end(), canonical)) {
    error->all(FLERR,
               "pair style dpa4spin/kk requires models frozen with the "
               "compact canonical graph lower; a model frozen with the graph "
               "lower is served by pair style dpa4spin.");
  }
  // Domain decomposition uses the extended (local + ghost) node set: the model
  // computes per-node force and magnetic force and the reverse communication
  // folds the ghost contributions onto their owners. A single rank uses the
  // folded minimum-image node set.
  multi_rank = (comm->nprocs > 1);

  // Route the base full request to the Kokkos device neighbor build.
  auto request = neighbor->find_request(this);
  request->set_kokkos_device(std::is_same<DeviceType, LMPDeviceType>::value);
  request->set_kokkos_host(false);
  request->enable_full();
  // Force and magnetic force exchange three values each per atom. Centroid
  // per-atom virial uses nine values, and the outputs of an ensemble six per
  // model, even though the Kokkos full-list request runs newton off, so
  // comm_reverse_off reserves the classic host buffer for the wider modes.
  comm_reverse = 6;
  comm_reverse_off = std::max(9, model_deviation.width());

  // The further models of an ensemble evaluate the graph of the first one,
  // so they take its cutoff; the graph carries the source CSR, and the halo
  // exchange is planned, when any of them reads it.
  canonical_source_csr = deep_spin.canonical_graph_requires_source_csr();
  canonical_halo = deep_spin.canonical_graph_requires_halo();
  for (auto& model : ensemble) {
    if (model.cutoff() != deep_spin.cutoff()) {
      error->all(FLERR,
                 "pair style dpa4spin/kk evaluates the models of an ensemble "
                 "on the graph of the first one, so they must share its "
                 "cutoff.");
    }
    canonical_source_csr =
        canonical_source_csr || model.canonical_graph_requires_source_csr();
    canonical_halo = canonical_halo || model.canonical_graph_requires_halo();
  }
  // The model node set is shared with the graph builder; type_idx_map is
  // populated by the base coeff().
  compact_graph.setup(type_idx_map, multi_rank);
}

// The trial and the official path share the same graph, denominator and
// projected halo. Every rank refreshes these before any empty-rank return.
template <class DeviceType>
int PairDPA4SpinKokkos<DeviceType>::build_model_graph(
    const bool source_csr,
    const bool defer,
    const bool rebuild_halo,
    const DP_HaloExchange*& halo) {
  auto* device_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  compact_graph.prepare(
      device_list,
      multi_rank && (canonical_halo || global_atoms.needs_membership()));
  const int rows = compact_graph.materialize(
      device_list, cutoff, dist_unit_cvt_factor, source_csr,
      multi_rank && !canonical_halo, defer && !domain->box_change);
  const bool refreshed = compact_graph.nodes_refreshed_last_build;
  global_atoms.update(deep_spin, ensemble, atom->natoms,
                      compact_graph.nloc_model, world, multi_rank, refreshed);
  halo = canonical_halo && multi_rank
             ? halo_exchange.plan(
                   comm, error,
                   rebuild_halo || (compact_graph.has_null_types && refreshed),
                   halo_exchange.plan_communicator(neighbor, world), list,
                   atom->nlocal, atom->nghost, compact_graph.halo_mapping())
             : nullptr;
  return rows;
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::gather_moment_device(int rows) {
  const int nnode_model = compact_graph.nnode_model;
  if (d_moment.extent(0) < 3 * static_cast<std::size_t>(rows)) {
    d_moment = Kokkos::View<float*, DeviceType>(
        "dpa4spin/kk:moment", 3 * static_cast<std::size_t>(rows));
  }
  // LAMMPS stores the moment as a unit direction and its magnitude; the
  // artifact consumes the product. Ghost rows repeat their owner's value,
  // which the ``sp`` forward communication has already refreshed, so the
  // moment needs no exchange of its own.
  atomKK->sync(execution_space, SP_MASK);
  auto sp = atomKK->k_sp.template view<DeviceType>();
  auto moment = d_moment;
  auto model2loc = compact_graph.d_model2loc;
  Kokkos::parallel_for(
      "dpa4spin/kk:moment", Kokkos::RangePolicy<DeviceType>(0, rows),
      KOKKOS_LAMBDA(const int m) {
        if (m >= nnode_model) {
          for (int d = 0; d < 3; ++d) {
            moment(3 * m + d) = 0;
          }
          return;
        }
        const int i = model2loc(m);
        const auto norm = sp(i, 3);
        moment(3 * m + 0) = static_cast<float>(sp(i, 0) * norm);
        moment(3 * m + 1) = static_cast<float>(sp(i, 1) * norm);
        moment(3 * m + 2) = static_cast<float>(sp(i, 2) * norm);
      });
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::bind_magnetic_target() {
  const auto fm = atomKK->k_fm.template view<DeviceType>();
  const auto sp = atomKK->k_sp.template view<DeviceType>();
  const MagneticTarget next{
      {fm.data(), fm.stride(0), fm.stride(1), compact_graph.nnode_model},
      sp.data(),
      sp.stride(0),
      sp.stride(1)};
  if (d_magnetic_target_.is_allocated() &&
      magnetic_target_.fm.data == next.fm.data &&
      magnetic_target_.fm.nodes == next.fm.nodes &&
      magnetic_target_.fm.row_stride == next.fm.row_stride &&
      magnetic_target_.fm.column_stride == next.fm.column_stride &&
      magnetic_target_.spin == next.spin &&
      magnetic_target_.row_stride == next.row_stride &&
      magnetic_target_.column_stride == next.column_stride) {
    return;
  }
  if (!d_magnetic_target_.is_allocated()) {
    d_magnetic_target_ = decltype(d_magnetic_target_)("dpa4spin/kk:fm_target");
  }
  const auto destination = d_magnetic_target_;
  Kokkos::parallel_for(
      "dpa4spin/kk:bind_fm", Kokkos::RangePolicy<DeviceType>(0, 1),
      KOKKOS_LAMBDA(const int) { destination() = next; });
  magnetic_target_ = next;
}

template <class DeviceType>
template <class Force, class MagneticForce>
void PairDPA4SpinKokkos<DeviceType>::scatter_force(
    const Force* force, const MagneticForce* force_mag, const bool owned_fm) {
  const auto* model2loc =
      compact_graph.has_null_types ? compact_graph.d_model2loc.data() : nullptr;
  const auto destination = compact_graph.force_target;
  const auto magnetic = d_magnetic_target_;
  const double fscale = scale[1][1] * force_unit_cvt_factor;
  // SPIN uses the energy gradient multiplied by the moment magnitude / hbar.
  const double fmscale = fscale / kHBar;
  Kokkos::parallel_for(
      "dpa4spin/kk:scatter_f",
      Kokkos::RangePolicy<DeviceType>(compact_graph.step_space(), 0,
                                      scatter_rows),
      KOKKOS_LAMBDA(const int m) {
        const auto f = destination();
        if (m >= f.nodes) {
          return;
        }
        const int i = model2loc ? model2loc[m] : m;
        for (int d = 0; d < 3; ++d) {
          f(i, d) += fscale * force[3 * m + d];
        }
        if (!owned_fm) {
          const auto target = magnetic();
          const double magnitude =
              target.spin[i * target.row_stride + 3 * target.column_stride];
          for (int d = 0; d < 3; ++d) {
            target.fm(i, d) += fmscale * magnitude * force_mag[3 * m + d];
          }
        }
      });
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::compute(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "6-element atomic virial is not supported. Use compute "
               "centroid/stress/atom command for 9-element atomic virial.");
  }

  const int nlocal = atom->nlocal;
  // The source CSR feeds the source-attributed per-atom virial, and every
  // force assembly of an artifact that groups edges by source.
  const bool source_csr = canonical_source_csr || cvflag_atom;
  const bool deviation = model_deviation.due();
  // Ensemble comparisons consume the unscaled model vectors after the
  // evaluation and must retain their staging buffers.
  const bool direct = !deviation && compact_canonical_stream(
                                        typename DeviceType::execution_space());
  const DP_HaloExchange* halo = nullptr;
  const int rows =
      build_model_graph(source_csr, direct, neighbor->ago == 0, halo);
  scatter_rows = rows;
  const int nloc_m = compact_graph.nloc_model;
  gather_moment_device(rows);

  const int nall = atom->nlocal + atom->nghost;
  reverse_used_host = false;
  // The KOKKOS package runs 'newton off', so the integrator's force_clear only
  // zeros the local force and magnetic force (indices [0, nlocal)); the ghost
  // slots [nlocal, nall) are left untouched. The extended scatter writes ghost
  // slots and folds them onto their owners by reverse communication, so those
  // slots must be zeroed first, or their contribution accumulates across steps.
  atomKK->sync(execution_space, F_MASK | FM_MASK | SP_MASK);
  auto f = atomKK->k_f.template view<DeviceType>();
  auto fm = atomKK->k_fm.template view<DeviceType>();
  compact_graph.bind_force(f);
  bind_magnetic_target();
  if (multi_rank) {
    Kokkos::parallel_for(
        "dpa4spin/kk:clear_ghost_f",
        Kokkos::RangePolicy<DeviceType>(nlocal, nall),
        KOKKOS_LAMBDA(const int m) {
          f(m, 0) = 0.0;
          f(m, 1) = 0.0;
          f(m, 2) = 0.0;
          fm(m, 0) = 0.0;
          fm(m, 1) = 0.0;
          fm(m, 2) = 0.0;
        });
  }
  DP_CanonicalStep step{};
  if (direct) {
    step.context = this;
    step.bind_stream = [](void* context, void* stream) {
      static_cast<PairDPA4SpinKokkos*>(context)->compact_graph.bind_stream(
          stream);
    };
    compact_graph.prepare_step(step, step_layout_,
                               scale[1][1] * force_unit_cvt_factor);
    compact_graph.append(step_layout_, d_magnetic_target_.data());
    step.layout = step_layout_.data();
    step.layout_size = step_layout_.size();
    if (compact_graph.deferred) {
      step.fill = [](void* context) {
        static_cast<PairDPA4SpinKokkos*>(context)->compact_graph.launch_fill();
      };
    }
    step.consume = [](void* context, const DP_DeviceField* fields, int count) {
      auto* pair = static_cast<PairDPA4SpinKokkos*>(context);
      if (count != 2) {
        pair->error->one(FLERR, "dpa4spin/kk requires two force fields.");
      }
      const auto scatter = [&](const auto* force) {
        if (fields[1].item_size == sizeof(float)) {
          pair->scatter_force(force, static_cast<const float*>(fields[1].data),
                              false);
        } else {
          pair->scatter_force(force, static_cast<const double*>(fields[1].data),
                              false);
        }
      };
      if (fields[0].item_size == sizeof(float)) {
        scatter(static_cast<const float*>(fields[0].data));
      } else {
        scatter(static_cast<const double*>(fields[0].data));
      }
    };
  }
  evaluate_model_device(deep_spin, source_csr, halo, cvflag_atom, rows,
                        direct ? &step : nullptr);
  if (!direct) {
    scatter_force(d_out_force.data(), d_out_force_mag.data(), false);
  }
  atomKK->modified(execution_space, F_MASK | FM_MASK);
  if (multi_rank) {
    ghost_fold.fold(comm, world, this, 6);
    if (reverse_used_host) {
      atomKK->sync(execution_space, F_MASK | FM_MASK);
    }
  }

  if (eflag_global) {
    auto atom_energy = d_atom_energy;
    double e_sum = 0.0;
    Kokkos::parallel_reduce(
        "dpa4spin/kk:esum", Kokkos::RangePolicy<DeviceType>(0, nloc_m),
        KOKKOS_LAMBDA(const int m, double& acc) { acc += atom_energy(m); },
        e_sum);
    eng_vdwl += scale[1][1] * e_sum * ener_unit_cvt_factor;
  }

  if (vflag_global) {
    // Map the 9-component virial of the graph to the LAMMPS global 6 (xx, yy,
    // zz, xy, xz, yz), matching the standalone pair's index map.
    const std::vector<double> model_virial = output_virial();
    const int comp[6] = {0, 4, 8, 3, 6, 7};
    for (int k = 0; k < 6; ++k) {
      virial[k] += scale[1][1] * model_virial[comp[k]] * ener_unit_cvt_factor;
    }
  }

  if (eflag_atom) {
    compact_graph.copy_local_energies(
        d_atom_energy, scale[1][1] * ener_unit_cvt_factor, eatom);
  }

  if (cvflag_atom) {
    compact_graph.add_atom_virials(d_atom_virial,
                                   scale[1][1] * ener_unit_cvt_factor, cvatom,
                                   ghost_fold, this);
  }

  // === Evaluate the further models of an ensemble ===
  // At a step that writes the model deviation the further models evaluate the
  // graph and the moment of the first one, once its outputs are consumed,
  // into the same buffers; the rows of the ghost atoms of an extended node set
  // are folded onto their owners.
  if (deviation) {
    store_outputs(0);
    for (std::size_t kk = 0; kk < ensemble.size(); ++kk) {
      evaluate_model_device(ensemble[kk], source_csr, halo, false, rows);
      store_outputs(static_cast<int>(kk) + 1);
    }
    if (multi_rank) {
      ghost_fold.fold(comm, world, this, model_deviation.rows(),
                      model_deviation.width());
    }
    model_deviation.write();
  }
}

template <class DeviceType>
std::vector<double> PairDPA4SpinKokkos<DeviceType>::output_virial() const {
  auto h_virial = Kokkos::create_mirror_view(d_graph_virial);
  Kokkos::deep_copy(h_virial, d_graph_virial);
  return std::vector<double>(h_virial.data(), h_virial.data() + 9);
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::store_outputs(const int model) {
  const int nnode_model = compact_graph.nnode_model;
  using HostRows =
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  const auto node_rows = Kokkos::make_pair(0, 3 * nnode_model);
  std::vector<double> node_force(static_cast<std::size_t>(3) * nnode_model);
  std::vector<double> node_force_mag(node_force.size());
  Kokkos::deep_copy(HostRows(node_force.data(), node_force.size()),
                    Kokkos::subview(d_out_force, node_rows));
  Kokkos::deep_copy(HostRows(node_force_mag.data(), node_force_mag.size()),
                    Kokkos::subview(d_out_force_mag, node_rows));
  // The rows span every local and ghost atom; an atom without a model node
  // keeps zero outputs.
  auto h_m2l = compact_graph.k_model2loc.view_host();
  const std::size_t nall = atom->nlocal + atom->nghost;
  std::vector<double> force(3 * nall, 0.0);
  std::vector<double> force_mag(3 * nall, 0.0);
  for (int m = 0; m < nnode_model; ++m) {
    std::copy_n(node_force.begin() + 3 * m, 3, force.begin() + 3 * h_m2l(m));
    std::copy_n(node_force_mag.begin() + 3 * m, 3,
                force_mag.begin() + 3 * h_m2l(m));
  }
  model_deviation.store(model, force, output_virial(), force_mag);
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::evaluate_model_device(
    deepmd_compat::DeepSpin& model,
    const bool source_csr,
    const DP_HaloExchange* const halo,
    const bool need_atom_virial,
    const int rows,
    const DP_CanonicalStep* const step) {
  const int nlocal = atom->nlocal;
  const int nloc_m = compact_graph.nloc_model;
  const int nnode_m = compact_graph.nnode_model;

  // Domain captures keep their output addresses across thermo steps.
  const bool staged = step == nullptr;
  const bool fixed_tallies =
      staged || canonical_source_csr || (multi_rank && !canonical_halo);
  const bool energy = fixed_tallies || eflag_global || eflag_atom;
  const bool global = fixed_tallies || vflag_global;
  if (energy && static_cast<int>(d_atom_energy.extent(0)) < nlocal) {
    d_atom_energy =
        Kokkos::View<double*, DeviceType>("dpa4spin/kk:atom_energy", nlocal);
  }
  if (staged && d_out_force.extent(0) < 3 * static_cast<std::size_t>(rows)) {
    d_out_force = Kokkos::View<double*, DeviceType>(
        "dpa4spin/kk:out_force", 3 * static_cast<std::size_t>(rows));
    d_out_force_mag = Kokkos::View<double*, DeviceType>(
        "dpa4spin/kk:out_force_mag", 3 * static_cast<std::size_t>(rows));
  }
  if (need_atom_virial &&
      d_atom_virial.extent(0) < 9 * static_cast<std::size_t>(rows)) {
    d_atom_virial = Kokkos::View<double*, DeviceType>(
        "dpa4spin/kk:atom_virial", 9 * static_cast<std::size_t>(rows));
  }

  if (nnode_m == 0) {
    if (staged) {
      Kokkos::deep_copy(d_out_force, 0.0);
      Kokkos::deep_copy(d_out_force_mag, 0.0);
    }
    if (energy) {
      Kokkos::deep_copy(d_atom_energy, 0.0);
    }
    if (need_atom_virial) {
      Kokkos::deep_copy(d_atom_virial, 0.0);
    }
    if (global) {
      Kokkos::deep_copy(d_graph_virial, 0.0);
    }
    return;
  }

  void* const model_stream =
      compact_canonical_stream(typename DeviceType::execution_space());
  if (model_stream == nullptr) {
    Kokkos::fence();
  }
  const DP_HaloExchange* const model_halo =
      halo != nullptr && model.canonical_graph_requires_halo() ? halo : nullptr;
  void* const world_ptr =
      model_halo != nullptr ? static_cast<void*>(&world) : nullptr;
  DP_CanonicalStep mapping{};
  if (staged) {
    compact_graph.bind_types(mapping);
  }
  try {
    model.compute_canonical_graph_gpu(
        energy ? d_atom_energy.data() : nullptr,
        staged ? d_out_force.data() : nullptr,
        staged ? d_out_force_mag.data() : nullptr,
        global ? d_graph_virial.data() : nullptr,
        need_atom_virial ? d_atom_virial.data() : nullptr,
        compact_graph.d_model_type.data(), compact_graph.d_source.data(),
        DP_CANONICAL_INDEX32, compact_graph.d_edge_vec.data(),
        compact_graph.d_destination_row_ptr.data(),
        source_csr ? compact_graph.d_source_row_ptr.data() : nullptr,
        source_csr ? compact_graph.d_source_order.data() : nullptr,
        d_moment.data(), world_ptr, model_halo, nloc_m, rows,
        compact_graph.storage_count, model_stream, staged ? &mapping : step);
  } catch (deepmd_compat::deepmd_exception& e) {
    error->one(FLERR, e.what());
  }
}
namespace LAMMPS_NS {
template class PairDPA4SpinKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairDPA4SpinKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
