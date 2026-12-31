// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>

#include "DeepBaseModel.h"
#include "atomic_outputs.h"
#include "canonical_graph.h"
#include "common.h"
#include "neighbor_list.h"

namespace deepmd {
/** Execution interface for DeepPot. */
class DeepPotBackend : public DeepBaseModelBackend {
 public:
  /// Evaluate frames using the layouts and units described by DeepBaseModel.
  virtual void computew(std::vector<double>& ener,
                        std::vector<double>& force,
                        std::vector<double>& virial,
                        AtomicOutputs<double> atomic,
                        const std::vector<double>& coord,
                        const std::vector<int>& atype,
                        const std::vector<double>& box,
                        const std::vector<double>& fparam,
                        const std::vector<double>& aparam,
                        const std::vector<double>& charge_spin) = 0;
  virtual void computew(std::vector<double>& ener,
                        std::vector<float>& force,
                        std::vector<float>& virial,
                        AtomicOutputs<float> atomic,
                        const std::vector<float>& coord,
                        const std::vector<int>& atype,
                        const std::vector<float>& box,
                        const std::vector<float>& fparam,
                        const std::vector<float>& aparam,
                        const std::vector<double>& charge_spin) = 0;
  virtual void computew(std::vector<double>& ener,
                        std::vector<double>& force,
                        std::vector<double>& virial,
                        AtomicOutputs<double> atomic,
                        const std::vector<double>& coord,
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
                        std::vector<float>& virial,
                        AtomicOutputs<float> atomic,
                        const std::vector<float>& coord,
                        const std::vector<int>& atype,
                        const std::vector<float>& box,
                        const int nghost,
                        const InputNlist& inlist,
                        const int& ago,
                        const std::vector<float>& fparam,
                        const std::vector<float>& aparam,
                        const std::vector<double>& charge_spin) = 0;

  /// Evaluate frames with separate arrays of atom types.
  virtual void computew_mixed_type(std::vector<double>& ener,
                                   std::vector<double>& force,
                                   std::vector<double>& virial,
                                   AtomicOutputs<double> atomic,
                                   const int& nframes,
                                   const std::vector<double>& coord,
                                   const std::vector<int>& atype,
                                   const std::vector<double>& box,
                                   const std::vector<double>& fparam,
                                   const std::vector<double>& aparam,
                                   const std::vector<double>& charge_spin) = 0;
  virtual void computew_mixed_type(std::vector<double>& ener,
                                   std::vector<float>& force,
                                   std::vector<float>& virial,
                                   AtomicOutputs<float> atomic,
                                   const int& nframes,
                                   const std::vector<float>& coord,
                                   const std::vector<int>& atype,
                                   const std::vector<float>& box,
                                   const std::vector<float>& fparam,
                                   const std::vector<float>& aparam,
                                   const std::vector<double>& charge_spin) = 0;

  /// Evaluate a complete graph as described by DeepPot::compute_edges_gpu.
  virtual void compute_edges_gpu(double* d_atom_energy,
                                 double* d_force,
                                 double* d_atom_virial,
                                 const double* d_coord,
                                 const int* d_atype,
                                 const int* d_edge_index,
                                 const double* d_edge_vec,
                                 const int nloc,
                                 const int nedge) = 0;
  virtual void compute_edges_gpu(double* d_atom_energy,
                                 double* d_force,
                                 double* d_atom_virial,
                                 const double* d_coord,
                                 const int* d_atype,
                                 const int* d_edge_index,
                                 const double* d_edge_vec,
                                 const int nloc,
                                 const int nedge,
                                 const std::vector<double>& fparam,
                                 const std::vector<double>& aparam,
                                 const int nall_nodes,
                                 const InputNlist* comm_nlist) = 0;
  virtual void compute_edges_gpu(double* d_atom_energy,
                                 double* d_force,
                                 double* d_atom_virial,
                                 const double* d_coord,
                                 const int* d_atype,
                                 const int* d_edge_index,
                                 const float* d_edge_vec,
                                 const int nloc,
                                 const int nedge,
                                 const std::vector<double>& fparam,
                                 const std::vector<double>& aparam,
                                 const int nall_nodes,
                                 const InputNlist* comm_nlist) = 0;
  virtual void compute_canonical_graph_gpu(
      double* d_atom_energy,
      double* d_force,
      double* d_virial,
      double* d_atom_virial,
      const std::int64_t* d_atype,
      const void* d_source,
      DP_CanonicalIndexWidth index_width,
      const float* d_edge_vec,
      const std::int64_t* d_destination_row_ptr,
      const std::int64_t* d_source_row_ptr,
      const std::int64_t* d_source_order,
      const double* d_coord,
      void* world,
      const DP_HaloExchange* halo,
      const double* box,
      const std::int64_t nloc,
      const std::int64_t nall_nodes,
      const std::int64_t edge_storage,
      void* stream,
      const DP_CanonicalStep* step = nullptr) = 0;
  virtual bool supports_device_edge_inference() const = 0;
  virtual bool uses_fp32_edge_vectors() const = 0;
  /// Report the graph layout and required arrays described in
  /// canonical_graph.h.
  virtual bool uses_canonical_graph_inference() const = 0;
  virtual bool canonical_graph_requires_source_csr() const = 0;
  virtual bool canonical_graph_requires_halo() const = 0;
  virtual bool has_long_range() const = 0;
  virtual DP_CanonicalSlab canonical_slab() const noexcept = 0;
  /// Override when the model rounds frame parameters to single precision.
  virtual bool uses_fp32_fparam() const { return false; }
};

/**
 * @brief Evaluate a potential. Shared-type batches use one list of N types.
 * For compute_mixed_type, supply a separate type array for each frame,
 * with the same number of atoms in every frame. Both accept per-frame
 * charge_spin subject to the model's condition restrictions.
 * @see DeepBaseModel for loading, frame layouts and conditions.
 * @see AtomicOutputs for external lists and ghost contributions.
 */
class DeepPot : public DeepBaseModel {
 public:
  /// Call init before querying or evaluating this model.
  DeepPot();
  DeepPot(const DeepPot&) = default;
  DeepPot& operator=(const DeepPot&) = default;
  virtual ~DeepPot();
  DeepPot(const std::string& model,
          const int& gpu_rank = 0,
          const std::string& file_content = "");
  /// Pass a .pt2 path and leave file_content empty. See DeepBaseModel.
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "");

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {nullptr, nullptr}, coord, atype, box, fparam,
            aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {nullptr, nullptr}, coord, atype, box, fparam,
            aparam, charge_spin);
  }

  /// Select per-atom results for one frame with shared types.
  template <typename T>
  void compute(ENERGYTYPE& ener,
               std::vector<T>& force,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    check_scalar_energy(coord.size(), atype.size(), box.size());
    std::vector<ENERGYTYPE> energies;
    compute(energies, force, virial, atomic, coord, atype, box, fparam, aparam,
            charge_spin);
    ener = energies.front();
  }

  /// Select per-atom results for shared atom types.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<T>& force,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    model().computew(ener, force, virial, atomic, coord, atype, box, fparam,
                     aparam, charge_spin);
  }

  /// Select per-atom results for one frame with an external list.
  template <typename T>
  void compute(ENERGYTYPE& ener,
               std::vector<T>& force,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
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
    compute(energies, force, virial, atomic, coord, atype, box, nghost, inlist,
            ago, fparam, aparam, charge_spin);
    ener = energies.front();
  }

  /// Select per-atom results for one external neighbor list.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<T>& force,
               std::vector<T>& virial,
               AtomicOutputs<T> atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& inlist,
               int ago,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    model().computew(ener, force, virial, atomic, coord, atype, box, nghost,
                     inlist, ago, fparam, aparam, charge_spin);
  }

  /// Select per-atom results for one frame with mixed atom types.
  template <typename T>
  void compute_mixed_type(ENERGYTYPE& ener,
                          std::vector<T>& force,
                          std::vector<T>& virial,
                          AtomicOutputs<T> atomic,
                          int nframes,
                          const std::vector<T>& coord,
                          const std::vector<int>& atype,
                          const std::vector<T>& box,
                          const std::vector<T>& fparam = {},
                          const std::vector<T>& aparam = {},
                          const std::vector<double>& charge_spin = {}) {
    check_scalar_energy(coord.size(), atype.size(), box.size(), nframes);
    std::vector<ENERGYTYPE> energies;
    compute_mixed_type(energies, force, virial, atomic, nframes, coord, atype,
                       box, fparam, aparam, charge_spin);
    ener = energies.front();
  }

  /// Select per-atom results for mixed atom types.
  template <typename T>
  void compute_mixed_type(std::vector<ENERGYTYPE>& ener,
                          std::vector<T>& force,
                          std::vector<T>& virial,
                          AtomicOutputs<T> atomic,
                          int nframes,
                          const std::vector<T>& coord,
                          const std::vector<int>& atype,
                          const std::vector<T>& box,
                          const std::vector<T>& fparam = {},
                          const std::vector<T>& aparam = {},
                          const std::vector<double>& charge_spin = {}) {
    model().computew_mixed_type(ener, force, virial, atomic, nframes, coord,
                                atype, box, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& inlist,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {nullptr, nullptr}, coord, atype, box, nghost,
            inlist, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& inlist,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {nullptr, nullptr}, coord, atype, box, nghost,
            inlist, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
            box, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
            box, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
            box, nghost, lmp_list, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
            box, nghost, lmp_list, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute_mixed_type(ENERGYTYPE& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {},
                          const std::vector<double>& charge_spin = {}) {
    compute_mixed_type(ener, force, virial, {nullptr, nullptr}, nframes, coord,
                       atype, box, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute_mixed_type(std::vector<ENERGYTYPE>& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {},
                          const std::vector<double>& charge_spin = {}) {
    compute_mixed_type(ener, force, virial, {nullptr, nullptr}, nframes, coord,
                       atype, box, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute_mixed_type(ENERGYTYPE& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          std::vector<VALUETYPE>& atom_energy,
                          std::vector<VALUETYPE>& atom_virial,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {},
                          const std::vector<double>& charge_spin = {}) {
    compute_mixed_type(ener, force, virial, {&atom_energy, &atom_virial},
                       nframes, coord, atype, box, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute_mixed_type(std::vector<ENERGYTYPE>& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          std::vector<VALUETYPE>& atom_energy,
                          std::vector<VALUETYPE>& atom_virial,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {},
                          const std::vector<double>& charge_spin = {}) {
    compute_mixed_type(ener, force, virial, {&atom_energy, &atom_virial},
                       nframes, coord, atype, box, fparam, aparam, charge_spin);
  }

  /**
   * @brief Evaluate a complete edge graph. Supply device arrays d_atype and
   * d_force with one type and three force components per node. Supply
   * d_atom_energy for nloc owners and optionally d_atom_virial with nine
   * components per node. Supply edges in nondecreasing order of destination
   * index, with sources and destinations as rows of d_edge_index (2, nedge).
   * Keep the displacement vectors in the same order. Each vector in
   * d_edge_vec (nedge, 3) points from the destination to the chosen source
   * image in angstroms. Choose the overload with uses_fp32_edge_vectors().
   *
   * For a folded graph use nall_nodes = 0 or nloc. For an extended graph
   * include ghosts in nall_nodes and return their forces and atomic virial
   * contributions to their owners.
   * Distributed message passing requires a communication-capable model
   * and comm_nlist on all ranks, even those without ghosts. Long-range
   * models require a single rank, a complete nonperiodic frame, positions
   * d_coord (nloc, 3) and no communication list.
   *
   * Host fparam has dim_fparam() values unless the model supplies a default.
   * Host aparam has nloc * dim_aparam() values. The short overload supplies
   * neither parameter and uses a folded graph.
   * @{
   */
  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const double* d_edge_vec,
                         const int nloc,
                         const int nedge);

  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const double* d_edge_vec,
                         const int nloc,
                         const int nedge,
                         const std::vector<double>& fparam,
                         const std::vector<double>& aparam,
                         const int nall_nodes = 0,
                         const InputNlist* comm_nlist = nullptr);

  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const float* d_edge_vec,
                         const int nloc,
                         const int nedge,
                         const std::vector<double>& fparam,
                         const std::vector<double>& aparam,
                         const int nall_nodes = 0,
                         const InputNlist* comm_nlist = nullptr);

  /** @} */

  /// Use host inference if false. Otherwise choose compute_canonical_graph_gpu
  /// for canonical graphs, or compute_edges_gpu with the edge precision
  /// indicated by uses_fp32_edge_vectors().
  bool supports_device_edge_inference() const;

  /// Return true if the compiled model receives frame parameters in FP32.
  /// Models without frame parameters return false.
  bool uses_fp32_fparam() const;

  /// Return true if ordinary device edge vectors must use FP32.
  bool uses_fp32_edge_vectors() const;

  /// Return true if the model requires a compact canonical graph on the GPU.
  bool uses_canonical_graph_inference() const;

  /// Return true if even calls without atomic virials require the source CSR.
  bool canonical_graph_requires_source_csr() const;

  /// Return true if halo nodes require a feature exchange with their owners.
  bool canonical_graph_requires_halo() const;

  /** Canonical subdivision plan, with zero hops when unavailable. */
  DP_CanonicalSlab canonical_slab() const noexcept;

  /// A model with a long-range module requires a complete system.
  bool has_long_range() const;

  /**
   * @brief Evaluate a compact canonical graph on the GPU.
   * See canonical_graph.h for array shapes, host descriptors, stream
   * ordering, distributed calls, source CSR and force ownership.
   * A long-range module requires positions d_coord (nall_nodes, 3) in
   * angstroms. Supply a host cell for periodic systems and null otherwise.
   * Models without a long-range module ignore both arrays.
   * @see DP_CanonicalStep for engine callbacks.
   */
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const std::int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const std::int64_t* d_destination_row_ptr,
                                   const std::int64_t* d_source_row_ptr,
                                   const std::int64_t* d_source_order,
                                   const double* d_coord,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const double* box,
                                   const std::int64_t nloc,
                                   const std::int64_t nall_nodes,
                                   const std::int64_t edge_storage,
                                   void* stream = nullptr,
                                   const DP_CanonicalStep* step = nullptr);

  /// Number of charge and spin values per frame, or zero if unconditioned.
  int dim_chg_spin() const;

  /// Set the current condition for subsequent calls without an explicit one.
  void set_charge_spin(const std::vector<double>& charge_spin);

 protected:
  DeepPotBackend& model() const;
};

/**
 * @brief Evaluate one frame with each model in the order of the .pt2 paths.
 * Leave file_contents empty. Call init before use. Further calls after
 * successful initialization are ignored.
 * With an external neighbor list and an empty cell, use long-range
 * interactions in every ensemble model or in none.
 * @see DeepBaseModelDevi for input compatibility and result shapes.
 * @see DeepPot for model-specific inputs.
 * @see AtomicOutputs for external lists and ghost contributions.
 */
class DeepPotModelDevi : public DeepBaseModelDevi {
 public:
  DeepPotModelDevi();
  DeepPotModelDevi(const DeepPotModelDevi&) = default;
  DeepPotModelDevi& operator=(const DeepPotModelDevi&) = default;
  virtual ~DeepPotModelDevi();
  DeepPotModelDevi(const std::vector<std::string>& models,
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

  /// Return true if any member includes a long-range module.
  bool has_long_range() const {
    for (std::size_t i = 0; i < dpbases.size(); ++i) {
      if (member(i).has_long_range()) {
        return true;
      }
    }
    return false;
  }

  /// Set the current condition for subsequent calls without an explicit one.
  void set_charge_spin(const std::vector<double>& charge_spin) {
    set_member_conditions<DeepPotBackend>(charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_virial, {nullptr, nullptr}, coord, atype,
            box, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               std::vector<std::vector<VALUETYPE>>& all_atom_energy,
               std::vector<std::vector<VALUETYPE>>& all_atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_virial,
            {&all_atom_energy, &all_atom_virial}, coord, atype, box, fparam,
            aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_virial, {nullptr, nullptr}, coord, atype,
            box, nghost, lmp_list, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               std::vector<std::vector<VALUETYPE>>& all_atom_energy,
               std::vector<std::vector<VALUETYPE>>& all_atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    compute(all_ener, all_force, all_virial,
            {&all_atom_energy, &all_atom_virial}, coord, atype, box, nghost,
            lmp_list, ago, fparam, aparam, charge_spin);
  }

  /// Request per-atom fields for each model on one standalone frame.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<std::vector<T>>& force,
               std::vector<std::vector<T>>& virial,
               AtomicOutputs<std::vector<T>> atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> outputs) {
      member(i).compute(ener[i], force[i], virial[i], outputs, coord, atype,
                        box, fparam, aparam, charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate);
  }

  /// Request per-atom fields for each model with one external list.
  template <typename T>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<std::vector<T>>& force,
               std::vector<std::vector<T>>& virial,
               AtomicOutputs<std::vector<T>> atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& inlist,
               int ago,
               const std::vector<T>& fparam = {},
               const std::vector<T>& aparam = {},
               const std::vector<double>& charge_spin = {}) {
    try {
      check_ensemble_box(box);
    } catch (const deepmd_exception&) {
      reject_input(inlist, 0);
      throw;
    }
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> outputs) {
      member(i).compute(ener[i], force[i], virial[i], outputs, coord, atype,
                        box, nghost, inlist, ago, fparam, aparam, charge_spin);
    };
    compute_models<T>(ener, force, virial, atomic, evaluate, nullptr, &inlist);
  }

 protected:
  DeepPot& member(std::size_t index) const;

 private:
  template <typename VALUETYPE>
  void check_ensemble_box(const std::vector<VALUETYPE>& dbox) const;
};
}  // namespace deepmd
