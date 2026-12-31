// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <memory>

#include "DeepBaseModel.h"
#include "atomic_outputs.h"
#include "canonical_graph.h"
#include "common.h"
#include "neighbor_list.h"

namespace deepmd {
/** Execution interface for DeepSpin. */
class DeepSpinBackend : public DeepBaseModelBackend {
 public:
  /// Evaluate frames using the layouts and units described by DeepBaseModel.
  virtual void computew(std::vector<double>& ener,
                        std::vector<double>& force,
                        std::vector<double>& force_mag,
                        std::vector<double>& virial,
                        AtomicOutputs<double> atomic,
                        const std::vector<double>& coord,
                        const std::vector<double>& spin,
                        const std::vector<int>& atype,
                        const std::vector<double>& box,
                        const std::vector<double>& fparam,
                        const std::vector<double>& aparam,
                        const std::vector<double>& charge_spin) = 0;
  virtual void computew(std::vector<double>& ener,
                        std::vector<float>& force,
                        std::vector<float>& force_mag,
                        std::vector<float>& virial,
                        AtomicOutputs<float> atomic,
                        const std::vector<float>& coord,
                        const std::vector<float>& spin,
                        const std::vector<int>& atype,
                        const std::vector<float>& box,
                        const std::vector<float>& fparam,
                        const std::vector<float>& aparam,
                        const std::vector<double>& charge_spin) = 0;

  virtual void computew(std::vector<double>& ener,
                        std::vector<double>& force,
                        std::vector<double>& force_mag,
                        std::vector<double>& virial,
                        AtomicOutputs<double> atomic,
                        const std::vector<double>& coord,
                        const std::vector<double>& spin,
                        const std::vector<int>& atype,
                        const std::vector<double>& box,
                        const int nghost,
                        const InputNlist& inlist,
                        const int& ago,
                        const std::vector<double>& fparam,
                        const std::vector<double>& aparam,
                        const std::vector<double>& charge_spin) = 0;
  virtual void computew(std::vector<double>& ener,
                        std::vector<float>& force,
                        std::vector<float>& force_mag,
                        std::vector<float>& virial,
                        AtomicOutputs<float> atomic,
                        const std::vector<float>& coord,
                        const std::vector<float>& spin,
                        const std::vector<int>& atype,
                        const std::vector<float>& box,
                        const int nghost,
                        const InputNlist& inlist,
                        const int& ago,
                        const std::vector<float>& fparam,
                        const std::vector<float>& aparam,
                        const std::vector<double>& charge_spin) = 0;

  virtual std::vector<bool> get_use_spin() const = 0;

  virtual void compute_canonical_graph_gpu(
      double* d_atom_energy,
      double* d_force,
      double* d_force_mag,
      double* d_virial,
      double* d_atom_virial,
      const std::int64_t* d_atype,
      const void* d_source,
      DP_CanonicalIndexWidth index_width,
      const float* d_edge_vec,
      const std::int64_t* d_destination_row_ptr,
      const std::int64_t* d_source_row_ptr,
      const std::int64_t* d_source_order,
      const float* d_spin,
      void* world,
      const DP_HaloExchange* halo,
      const std::int64_t nloc,
      const std::int64_t nall_nodes,
      const std::int64_t edge_storage,
      void* stream,
      const DP_CanonicalStep* step = nullptr);
  /// Report the graph layout and required arrays described in
  /// canonical_graph.h.
  virtual bool uses_canonical_graph_inference() const;
  virtual bool canonical_graph_requires_source_csr() const;
  virtual bool canonical_graph_requires_halo() const;

  virtual bool uses_native_spin_scheme() const;
  virtual const std::vector<double>& virtual_scale() const noexcept = 0;
};

/**
 * @brief Evaluate a spin model. Supply spin vectors (F, N, 3) in Bohr
 * magnetons, with zero vectors for nonmagnetic sites. Magnetic forces
 * have the same shape and use eV per Bohr magneton.
 * @see DeepBaseModel for loading, frame layouts and conditions.
 * @see AtomicOutputs for external lists and ghost contributions.
 */
class DeepSpin : public DeepBaseModel {
 public:
  /// Call init before querying or evaluating this model.
  DeepSpin();
  DeepSpin(const DeepSpin&) = default;
  DeepSpin& operator=(const DeepSpin&) = default;
  virtual ~DeepSpin();
  DeepSpin(const std::string& model,
           const int& gpu_rank = 0,
           const std::string& file_content = "");
  /// Pass a .pt2 path and leave file_content empty. See DeepBaseModel.
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "");

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
            atype, box, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
            atype, box, fparam, aparam, charge_spin);
  }

  /// Select per-atom results for one frame with shared types.
  template <typename T>
  void compute(ENERGYTYPE& ener,
               std::vector<T>& force,
               std::vector<T>& force_mag,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<T>& spin,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    check_scalar_energy(coord.size(), atype.size(), box.size());
    std::vector<ENERGYTYPE> energies;
    compute(energies, force, force_mag, virial, atomic, coord, spin, atype, box,
            fparam, aparam, charge_spin);
    ener = energies.front();
  }

  /// Select per-atom results for shared atom types.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<T>& force,
               std::vector<T>& force_mag,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<T>& spin,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    model().computew(ener, force, force_mag, virial, atomic, coord, spin, atype,
                     box, fparam, aparam, charge_spin);
  }

  /// Select per-atom results for one frame with an external list.
  template <typename T>
  void compute(ENERGYTYPE& ener,
               std::vector<T>& force,
               std::vector<T>& force_mag,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<T>& spin,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& inlist,
               int ago,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    // The external-list backend validates the single frame collectively
    // before any rank enters a feature or long-range exchange.
    std::vector<ENERGYTYPE> energies;
    compute(energies, force, force_mag, virial, atomic, coord, spin, atype, box,
            nghost, inlist, ago, fparam, aparam, charge_spin);
    ener = energies.front();
  }

  /// Select per-atom results for one external neighbor list.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<T>& force,
               std::vector<T>& force_mag,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<T>& spin,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& inlist,
               int ago,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    model().computew(ener, force, force_mag, virial, atomic, coord, spin, atype,
                     box, nghost, inlist, ago, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& inlist,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
            atype, box, nghost, inlist, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& inlist,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
            atype, box, nghost, inlist, ago, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {&atom_energy, &atom_virial}, coord,
            spin, atype, box, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {&atom_energy, &atom_virial}, coord,
            spin, atype, box, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {&atom_energy, &atom_virial}, coord,
            spin, atype, box, nghost, lmp_list, ago, fparam, aparam,
            charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {&atom_energy, &atom_virial}, coord,
            spin, atype, box, nghost, lmp_list, ago, fparam, aparam,
            charge_spin);
  }

  /// Number of charge and spin values per frame, or zero if unconditioned.
  int dim_chg_spin() const;

  /// Set the current condition for subsequent calls without an explicit one.
  void set_charge_spin(const std::vector<double>& charge_spin);

  /// Magnetic-type flags in model type order, empty when unavailable.
  std::vector<bool> get_use_spin() const;

  /// Return true if the model requires a compact canonical graph on the GPU.
  bool uses_canonical_graph_inference() const;

  /// Return true if even calls without atomic virials require the source CSR.
  bool canonical_graph_requires_source_csr() const;

  /// Return true if halo nodes require a feature exchange with their owners.
  bool canonical_graph_requires_halo() const;

  /// Return true when the model takes moments directly as physical inputs.
  bool uses_native_spin_scheme() const;

  /** Per-type virtual displacement multipliers, empty for native spin. */
  const std::vector<double>& virtual_scale() const noexcept;

  /**
   * @brief Evaluate a compact canonical graph on the GPU.
   * See canonical_graph.h for array shapes, host descriptors, stream
   * ordering, distributed calls, source CSR and force ownership.
   * Supply FP32 d_spin (nall_nodes, 3) in Bohr magnetons, including the
   * owner's moment on each halo node. d_force_mag has the same shape.
   * @see DP_CanonicalStep for engine callbacks.
   */
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_force_mag,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const std::int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const std::int64_t* d_destination_row_ptr,
                                   const std::int64_t* d_source_row_ptr,
                                   const std::int64_t* d_source_order,
                                   const float* d_spin,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const std::int64_t nloc,
                                   const std::int64_t nall_nodes,
                                   const std::int64_t edge_storage,
                                   void* stream = nullptr);

  /// Supply an engine step to consume spatial and magnetic forces.
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_force_mag,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const std::int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const std::int64_t* d_destination_row_ptr,
                                   const std::int64_t* d_source_row_ptr,
                                   const std::int64_t* d_source_order,
                                   const float* d_spin,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const std::int64_t nloc,
                                   const std::int64_t nall_nodes,
                                   const std::int64_t edge_storage,
                                   void* stream,
                                   const DP_CanonicalStep* step);

 protected:
  DeepSpinBackend& model() const;
};

/**
 * @brief Evaluate one frame with each model in the order of the .pt2 paths.
 * Leave file_contents empty. Call init before use. Further calls after
 * successful initialization are ignored.
 * Each member also returns 3N magnetic force components.
 * @see DeepBaseModelDevi for input compatibility and result shapes.
 * @see DeepSpin for model-specific inputs.
 * @see AtomicOutputs for external lists and ghost contributions.
 */
class DeepSpinModelDevi : public DeepBaseModelDevi {
 public:
  DeepSpinModelDevi();
  DeepSpinModelDevi(const DeepSpinModelDevi&) = default;
  DeepSpinModelDevi& operator=(const DeepSpinModelDevi&) = default;
  virtual ~DeepSpinModelDevi();
  DeepSpinModelDevi(const std::vector<std::string>& models,
                    const int& gpu_rank = 0,
                    const std::vector<std::string>& file_contents =
                        std::vector<std::string>());
  void init(const std::vector<std::string>& models,
            const int& gpu_rank = 0,
            const std::vector<std::string>& file_contents =
                std::vector<std::string>());

  /// Condition width of the first member, or zero for an empty ensemble.
  /// An explicit condition must be valid for every member.
  int dim_chg_spin() const {
    return dpbases.empty() ? 0 : member(0).dim_chg_spin();
  }

  /// Set the current condition for subsequent calls without an explicit one.
  void set_charge_spin(const std::vector<double>& charge_spin) {
    set_member_conditions<DeepSpinBackend>(charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_force_mag, all_virial, {nullptr, nullptr},
            coord, spin, atype, box, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               std::vector<std::vector<VALUETYPE>>& all_atom_energy,
               std::vector<std::vector<VALUETYPE>>& all_atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_force_mag, all_virial,
            {&all_atom_energy, &all_atom_virial}, coord, spin, atype, box,
            fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_force_mag, all_virial, {nullptr, nullptr},
            coord, spin, atype, box, nghost, lmp_list, ago, fparam, aparam,
            charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               std::vector<std::vector<VALUETYPE>>& all_atom_energy,
               std::vector<std::vector<VALUETYPE>>& all_atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_force_mag, all_virial,
            {&all_atom_energy, &all_atom_virial}, coord, spin, atype, box,
            nghost, lmp_list, ago, fparam, aparam, charge_spin);
  }

  /// Magnetic-type flags in model type order, empty when unavailable.
  std::vector<bool> get_use_spin() const;

  /// Request per-atom fields for each model on one standalone frame.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<std::vector<T>>& force,
               std::vector<std::vector<T>>& force_mag,
               std::vector<std::vector<T>>& virial,
               AtomicOutputs<std::vector<T>> atomic,
               const std::vector<T>& coord,
               const std::vector<T>& spin,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> outputs) {
      member(i).compute(ener[i], force[i], force_mag[i], virial[i], outputs,
                        coord, spin, atype, box, fparam, aparam, charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate, &force_mag);
  }

  /// Request per-atom fields for each model with one external list.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<std::vector<T>>& force,
               std::vector<std::vector<T>>& force_mag,
               std::vector<std::vector<T>>& virial,
               AtomicOutputs<std::vector<T>> atomic,
               const std::vector<T>& coord,
               const std::vector<T>& spin,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& inlist,
               int ago,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> outputs) {
      member(i).compute(ener[i], force[i], force_mag[i], virial[i], outputs,
                        coord, spin, atype, box, nghost, inlist, ago, fparam,
                        aparam, charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate, &force_mag, &inlist);
  }

 protected:
  DeepSpin& member(std::size_t index) const;
};
}  // namespace deepmd
