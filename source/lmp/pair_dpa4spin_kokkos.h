// SPDX-License-Identifier: LGPL-3.0-or-later
// The device pair style is available when the LAMMPS Kokkos package is enabled.
#ifdef PAIR_CLASS
#ifdef LMP_KOKKOS
// clang-format off
PairStyle(dpa4spin/kk,PairDPA4SpinKokkos<LMPDeviceType>);
PairStyle(dpa4spin/kk/device,PairDPA4SpinKokkos<LMPDeviceType>);
PairStyle(dpa4spin/kk/host,PairDPA4SpinKokkos<LMPHostType>);
// clang-format on
#endif
#else

#ifdef LMP_KOKKOS

#ifndef LAMMPS_VERSION_NUMBER
#error Please define LAMMPS_VERSION_NUMBER to yyyymmdd
#endif

#ifndef LMP_PAIR_DPA4SPIN_KOKKOS_H
#define LMP_PAIR_DPA4SPIN_KOKKOS_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compact_canonical_graph_kokkos.h"
#include "kokkos_base.h"
#include "kokkos_type.h"
#include "neigh_list_kokkos.h"
#include "pair_dpa4spin.h"

namespace LAMMPS_NS {

// LAMMPS 22Jul2025 exposes reverse-communication buffers as X_FLOAT; starting
// with 10Sep2025, Kokkos pair styles use a fixed double buffer.
#if LAMMPS_VERSION_NUMBER < 20250910
using DPA4SpinKokkosCommBuffer = DAT::tdual_xfloat_1d;
#else
using DPA4SpinKokkosCommBuffer = DAT::tdual_double_1d;
#endif

// GPU-resident inference for exported native-spin ``.pt2`` models whose forward
// consumes the compact canonical graph: a dual-CSR neighbor topology with
// 32-bit source indices, int64 row pointers and positions, and float32 edge
// vectors, plus the per-node magnetic moment.
// It is dispatched through ``DeepSpin::compute_canonical_graph_gpu``.
//
// The neighbor list, the compact graph, the moment and the model outputs all
// stay on the device: the graph is built from the Kokkos device neighbor list,
// the moment is gathered from the Kokkos ``sp`` array, both are handed to
// ``compute_canonical_graph_gpu`` as raw device pointers, and the returned
// per-atom force, magnetic force, energy and virial are scattered back into the
// Kokkos atom arrays without any host round-trip. This removes the per-step
// host coordinate and moment marshaling of the ``dpa4spin`` path.
//
// A single rank uses the folded minimum-image node set (box thickness
// > 2 * cutoff along every periodic direction); domain decomposition uses the
// extended local-plus-ghost node set and folds ghost force and magnetic force
// onto their owners through reverse communication.
//
// The further models of an ensemble evaluate the graph and the moment of the
// first one, at the steps that write the model deviation, so they share its
// cutoff.
template <class DeviceType>
class PairDPA4SpinKokkos : public PairDPA4Spin, public KokkosBase {
 public:
  typedef DeviceType device_type;

  PairDPA4SpinKokkos(class LAMMPS*);

  void compute(int, int) override;
  void init_style() override;
  double memory_usage() override;
  // Fold extended (ghost) node outputs onto their owners. The KOKKOS package
  // forces 'newton off' with a full neighbor list, disabling the integrator's
  // automatic reverse communication, so the extended multi-domain path drives
  // it explicitly for the force, the magnetic force, the centroid per-atom
  // virial and the outputs of the models of an ensemble. The Kokkos overrides
  // pack and unpack on the device, in the device path of the KOKKOS package
  // and in the fold that replaces its host path (CompactCanonicalGhostFold);
  // the plain overrides serve communication styles other than the Kokkos
  // brick communication.
  int pack_reverse_comm(int, int, double*) override;
  void unpack_reverse_comm(int, int*, double*) override;
  int pack_reverse_comm_kokkos(int, int, DPA4SpinKokkosCommBuffer&) override;
  void unpack_reverse_comm_kokkos(int,
                                  DAT::tdual_int_1d,
                                  DPA4SpinKokkosCommBuffer&) override;

  // Gather the per-node magnetic moment from the Kokkos ``sp`` array. Public
  // because it launches an extended device lambda, which CUDA forbids inside
  // non-public members.
  void gather_moment_device(int rows);

  // The captured scatter reads both LAMMPS views through a stable record.
  // The moment magnitude retains the precision of the SPIN atom storage.
  struct MagneticTarget {
    typename CompactCanonicalGraphKokkos<DeviceType>::ForceTarget fm;
    const KK_FLOAT* spin;
    std::size_t row_stride, column_stride;
  };

  // Device lambdas must be launched by public members. The magnetic field
  // and the spatial force can have independent floating-point widths.
  void bind_magnetic_target();
  template <class Force, class MagneticForce>
  void scatter_force(const Force* force,
                     const MagneticForce* force_mag,
                     bool owned_fm);

 protected:
  int model_device() override;
  // Model node set and the compact canonical graph over it.
  CompactCanonicalGraphKokkos<DeviceType> compact_graph;
  int scatter_rows = 0;
  int build_model_graph(bool source_csr,
                        bool defer,
                        bool rebuild_halo,
                        const DP_HaloExchange*& halo);
  bool multi_rank;  // domain-decomposed run -> extended (local+ghost) node set
  // A model of the ensemble reads the source CSR on every evaluation.
  bool canonical_source_csr;
  // A model of the ensemble reads features of the ghost nodes of an extended
  // node set from their owners through its halo exchange.
  bool canonical_halo;
  // (3 * nall) per-node magnetic moment in the ABI's float32 layout, the
  // LAMMPS unit direction scaled by its magnitude.
  Kokkos::View<float*, DeviceType> d_moment;

  // Model outputs on the device. Energy is per local atom; force, magnetic
  // force and virial span the model node set (up to ``nall`` under domain
  // decomposition).
  Kokkos::View<double*, DeviceType> d_atom_energy;    // (nlocal)
  Kokkos::View<double*, DeviceType> d_out_force;      // (3 * nnode_model)
  Kokkos::View<double*, DeviceType> d_out_force_mag;  // (3 * nnode_model)
  Kokkos::View<double*, DeviceType> d_atom_virial;    // (9 * nnode_model)
  // Virial of the whole compact canonical graph.
  Kokkos::View<double[9], DeviceType> d_graph_virial;

  mutable Kokkos::View<double[9], Kokkos::HostSpace> h_graph_virial_;
  MagneticTarget magnetic_target_{};
  Kokkos::View<MagneticTarget, DeviceType> d_magnetic_target_;
  std::vector<std::int64_t> step_layout_;
  bool reverse_used_host;  // the host pack/unpack overrides ran
  // Device-packed fold that replaces the host reverse communication.
  CompactCanonicalGhostFold<DeviceType, DPA4SpinKokkosCommBuffer> ghost_fold;
  // Halo exchange of the extended node set for ``canonical_halo``.
  CompactCanonicalHalo<DeviceType> halo_exchange;

  // Virial of the graph of the model evaluated last, in its units, with
  // shape (9).
  std::vector<double> output_virial() const;
  // Store the outputs of the model evaluated last as those of model
  // ``model`` of the ensemble.
  void store_outputs(int model);
  // Deviation evaluations retain their outputs for later consumers.
  // An ordinary evaluation can instead deliver both vector fields directly.
  void evaluate_model_device(deepmd_compat::DeepSpin& model,
                             bool source_csr,
                             const DP_HaloExchange* halo,
                             bool need_atom_virial,
                             int rows,
                             const DP_CanonicalStep* step = nullptr);
};

}  // namespace LAMMPS_NS

#endif
#endif  // LMP_KOKKOS

#endif
