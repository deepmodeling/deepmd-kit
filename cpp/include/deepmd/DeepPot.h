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
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP.
   * @note The double precision interface is used by i-PI, ABACUS, and
   *CP2k.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atomic Requested per-atom fields.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin Charge and multiplicity, empty for the model
   * default.
   * @{
   **/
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
  /** @} */
  /**
   * @brief Evaluate one frame with an external neighbor list.
   * @note The double precision interface is used by LAMMPS and AMBER.
   * @param[out] ener A vector containing one system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atomic Requested per-atom fields.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] nghost Number of ghost atoms included in natoms.
   * @param[in] inlist The external neighbor list.
   * @param[in] ago Set to zero when the list is rebuilt.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size nsites x dim_aparam.
   * nsites is natoms if is_aparam_nall() is true and natoms - nghost otherwise.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   * @{
   **/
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
  /** @} */

  /**
   * @brief Evaluate the energy, force, and virial with the mixed type
   *by using this DP.
   * @note At this time, no external program uses this interface.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atomic Requested per-atom fields.
   * @param[in] nframes The number of frames.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The array should be of size nframes x
   *natoms.
   * @param[in] box The cell of the region. The array should be of size nframes
   *x 9.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin Charge and multiplicity, empty for the model
   * default.
   * @{
   **/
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
  /** @} */

  /**
   * @brief Get dimension of charge/spin condition inputs.
   * Returns 0 for models without charge/spin conditioning.
   **/
  virtual int dim_chg_spin() const = 0;

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   *
   * @param[in] charge_spin The condition, of length ``dim_chg_spin()``.
   **/
  virtual void set_charge_spin(const std::vector<double>& charge_spin) = 0;

  /**
   * @brief Evaluate device-resident edges and write the outputs on the GPU.
   * See DeepPot::compute_edges_gpu for the device pointer, graph and
   * communication contracts.
   */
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
  virtual bool uses_canonical_graph_inference() const = 0;
  virtual bool canonical_graph_requires_source_csr() const = 0;
  virtual bool canonical_graph_requires_halo() const = 0;
  virtual bool has_long_range() const = 0;
  virtual DP_CanonicalSlab canonical_slab() const noexcept = 0;
};

/**
 * @brief Potential inference from an exported .pt2 model.
 **/
class DeepPot : public DeepBaseModel {
 public:
  /**
   * @brief DP constructor without initialization.
   **/
  DeepPot();
  virtual ~DeepPot();
  /**
   * @brief DP constructor with initialization.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_content Must be empty. The runtime reads the .pt2 file.
   **/
  DeepPot(const std::string& model,
          const int& gpu_rank = 0,
          const std::string& file_content = "");
  /**
   * @brief Initialize the DP.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_content Must be empty. The runtime reads the .pt2 file.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "");

  /**
   * @brief Evaluate the energy, force and virial by using this DP.
   * @param[out] ener System energy. A scalar requires exactly one frame.
   * A vector receives one energy per frame.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box Cell vectors of size nframes x 9, or empty for a
   * nonperiodic system.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin parameter. The array can be of size
   *nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @{
   **/
  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */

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
    dp->computew(ener, force, virial, atomic, coord, atype, box, fparam, aparam,
                 charge_spin);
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
    check_scalar_energy(coord.size(), atype.size(), box.size());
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
    dp->computew(ener, force, virial, atomic, coord, atype, box, nghost, inlist,
                 ago, fparam, aparam, charge_spin);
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
    dp->computew_mixed_type(ener, force, virial, atomic, nframes, coord, atype,
                            box, fparam, aparam, charge_spin);
  }

  /**
   * @brief Evaluate one frame with an external neighbor list.
   * @param[out] ener System energy as a scalar or a one-element vector.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] nghost Number of ghost atoms included in natoms.
   * @param[in] inlist The external neighbor list.
   * @param[in] ago Set to zero when the list is rebuilt.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size nsites x dim_aparam.
   * nsites is natoms if is_aparam_nall() is true and natoms - nghost otherwise.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   * @{
   **/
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using this DP.
   * @param[out] ener System energy. A scalar requires exactly one frame.
   * A vector receives one energy per frame.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The list should contain natoms ints.
   * @param[in] box Cell vectors of size nframes x 9, or empty for a
   * nonperiodic system.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin parameter. The array can be of size
   *nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @{
   **/
  template <typename VALUETYPE>
  void compute(ENERGYTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */

  /**
   * @brief Evaluate one frame with an external neighbor list.
   * @param[out] ener System energy as a scalar or a one-element vector.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] nghost Number of ghost atoms included in natoms.
   * @param[in] lmp_list The external neighbor list.
   * @param[in] ago Set to zero when the list is rebuilt.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size nsites x dim_aparam.
   * nsites is natoms if is_aparam_nall() is true and natoms - nghost otherwise.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   * @{
   **/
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */
  /**
   * @brief Evaluate the energy, force, and virial with the mixed type
   *by using this DP.
   * @param[out] ener System energy. A scalar requires exactly one frame.
   * A vector receives one energy per frame.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[in] nframes The number of frames.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The array should be of size nframes x
   *natoms.
   * @param[in] box Cell vectors of size nframes x 9, or empty for a
   * nonperiodic system.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin parameter. The array can be of size
   *nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @{
   **/
  template <typename VALUETYPE>
  void compute_mixed_type(
      ENERGYTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      const int& nframes,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<double>& charge_spin = std::vector<double>());
  template <typename VALUETYPE>
  void compute_mixed_type(
      std::vector<ENERGYTYPE>& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      const int& nframes,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */
  /**
   * @brief Evaluate the energy, force, and virial with the mixed type
   *by using this DP.
   * @param[out] ener System energy. A scalar requires exactly one frame.
   * A vector receives one energy per frame.
   * @param[out] force The force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] nframes The number of frames.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] atype The atom types. The array should be of size nframes x
   *natoms.
   * @param[in] box Cell vectors of size nframes x 9, or empty for a
   * nonperiodic system.
   * @param[in] fparam The frame parameter. The array can be of size :
   * nframes x dim_fparam.
   * dim_fparam. Then all frames are assumed to be provided with the same
   *fparam.
   * @param[in] aparam The atomic parameter The array can be of size :
   * nframes x natoms x dim_aparam.
   * natoms x dim_aparam. Then all frames are assumed to be provided with the
   *same aparam.
   * @param[in] charge_spin The charge/spin parameter. The array can be of size
   *nframes x dim_chg_spin.
   * dim_chg_spin. Then all frames are assumed to be provided with the same
   *charge_spin. Leave it empty to use the model's stored default_chg_spin.
   * @{
   **/
  template <typename VALUETYPE>
  void compute_mixed_type(
      ENERGYTYPE& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const int& nframes,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<double>& charge_spin = std::vector<double>());
  template <typename VALUETYPE>
  void compute_mixed_type(
      std::vector<ENERGYTYPE>& ener,
      std::vector<VALUETYPE>& force,
      std::vector<VALUETYPE>& virial,
      std::vector<VALUETYPE>& atom_energy,
      std::vector<VALUETYPE>& atom_virial,
      const int& nframes,
      const std::vector<VALUETYPE>& coord,
      const std::vector<int>& atype,
      const std::vector<VALUETYPE>& box,
      const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
      const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
      const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */

  /**
   * @brief Fully device-resident inference for complete neighbor graphs.
   *
   * All pointers reference GPU memory on the model's device.
   *
   * @param[out] d_atom_energy Per-atom energy, GPU [nloc].
   * @param[out] d_force Per-atom force, GPU [nloc * 3] row-major.
   * @param[out] d_atom_virial Per-atom virial, GPU [nloc * 9] row-major.
   * @param[in] d_coord Local coordinates, GPU [nloc * 3] row-major.
   * @param[in] d_atype Local atom types, GPU [nloc].
   * @param[in] d_edge_index Destination-major local edge graph, GPU
   *   [2 * nedge].
   * @param[in] d_edge_vec Minimum-image bond vectors, GPU [nedge * 3].
   * @param[in] nloc Number of local atoms.
   * @param[in] nedge Number of physical edges.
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

  /**
   * @brief GPU-resident edge inference with runtime frame / atomic parameters.
   *
   * The node axis includes all local and ghost rows for an extended graph.
   * Pass a frame parameter when the model requires one and has no default.
   *
   * @param[out] d_atom_energy Energy for each of the nloc owned atoms.
   * @param[out] d_force Cartesian forces with three components per node.
   * @param[out] d_atom_virial Virials with nine components per node, or null.
   * @param[in] d_coord Local coordinates for long-range models, or null.
   * @param[in] d_atype Model type index for each node.
   * @param[in] d_edge_index Destination-major edges with shape (2, nedge).
   * @param[in] d_edge_vec Bond vectors with shape (nedge, 3).
   * @param[in] nloc Number of owned atoms.
   * @param[in] nedge Number of physical edges.
   * @param[in] fparam Host-resident runtime frame parameters, or empty for the
   *   model default.
   * @param[in] aparam Host-resident runtime per-atom parameters (row-major
   *   [nloc, daparam]), or empty for none.
   * @param[in] nall_nodes Total graph node count; 0 (or nloc) folds ghosts onto
   *   local owners (single domain), while nall_nodes > nloc keeps the extended
   *   (local + ghost) node set for a domain-decomposed run.
   * @param[in] comm_nlist Communication neighbor list (send/recv swaps) for the
   *   extended node set. Required for a message-passing model under domain
   *   decomposition, where ghost features are exchanged across ranks inside the
   *   forward pass; nullptr otherwise.
   */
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

  /**
   * @brief Device-edge inference with FP32 edge vectors.
   *
   * Call this overload only when ``uses_fp32_edge_vectors()`` is true.
   */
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

  /**
   * @brief Whether the loaded artifact supports device-edge inference.
   */
  bool supports_device_edge_inference() const;

  /**
   * @brief Whether the loaded artifact expects FP32 device edge vectors.
   */
  bool uses_fp32_edge_vectors() const;

  /**
   * @brief Whether the loaded artifact uses the compact canonical graph ABI.
   */
  bool uses_canonical_graph_inference() const;

  /**
   * @brief Whether every compact canonical evaluation needs the source CSR.
   *
   * An artifact whose force assembly groups edges by source reads the source
   * CSR on every call. Any other artifact reads it only for the per-atom
   * virial and accepts null source CSR pointers when that is not requested.
   */
  bool canonical_graph_requires_source_csr() const;

  /**
   * @brief Whether a compact canonical evaluation of a node set with halo
   * nodes requires its halo exchange.
   *
   * A model with further message-passing blocks reads features of the sources
   * of its edges, which compute_canonical_graph_gpu() refreshes on the halo
   * nodes from their owners through the halo exchange of the node set.
   */
  bool canonical_graph_requires_halo() const;

  /** Canonical subdivision plan, with zero hops when unavailable. */
  DP_CanonicalSlab canonical_slab() const noexcept;

  /**
   * @brief Whether the model carries a long-range module.
   *
   * Such a module sums its interaction over every pair of atoms of the
   * system, and over the images of the cell of a periodic system when it
   * serves periodic systems, so the model evaluates complete systems, and
   * compute_canonical_graph_gpu() passes it the positions of the nodes, the
   * cell and, on several ranks, the communicator.
   */
  bool has_long_range() const;

  /**
   * @brief Evaluate a compact canonical graph from device-resident buffers.
   *
   * Every pointer resides on the model device.
   *
   * @param[out] d_atom_energy Per-local-node energy, shape ``(nloc)``.
   * @param[out] d_force Per-node force, shape ``(nall_nodes, 3)``.
   * @param[out] d_virial Virial of the graph, nine components, or null when
   * it is not requested.
   * @param[out] d_atom_virial Per-node virial, shape ``(nall_nodes, 9)``, or
   * null when the per-atom virial is not requested.
   * @param[in] d_atype Per-node atom types, shape ``(nall_nodes)``.
   * @param[in] d_source Source node per edge storage slot.
   * @param[in] index_width Width of each source index, four or eight bytes.
   * @param[in] d_edge_vec FP32 edge vectors, shape ``(edge_storage, 3)``.
   * @param[in] d_destination_row_ptr Destination CSR offsets.
   * @param[in] d_source_row_ptr Source CSR offsets. May be null together with
   * ``d_source_order`` and ``d_atom_virial`` unless
   * canonical_graph_requires_source_csr().
   * @param[in] d_source_order Source-grouped int64 edge storage positions.
   * @param[in] d_coord Node positions in the length unit of the model, shape
   * ``(nall_nodes, 3)``, in the order of ``d_atype``, or null. Only a model
   * with a long-range module (has_long_range()) reads them, and it requires
   * them; every other model ignores them.
   * @param[in] world Pointer to the MPI communicator of the caller (an
   * ``MPI_Comm``), as InputNlist::world, when the system spans several
   * ranks, or null on a single rank. A model with a long-range module
   * evaluates a complete system: a single rank holds every node of a
   * non-periodic system (``nall_nodes == nloc``), and the halo nodes of a
   * periodic one are images of its owned nodes; on several ranks it requires
   * the communicator, reads the positions of the nodes each rank owns, and
   * is evaluated on every rank at every step, a rank without nodes included
   * (``nall_nodes``, ``nloc`` and ``edge_storage`` zero), whose buffers
   * sized by the nodes or by the edge storage may then be null. A model with
   * further message-passing blocks (canonical_graph_requires_halo())
   * exchanges the features of halo nodes through it with the ranks of
   * ``halo``. A collective force return uses the same communicator.
   * @param[in] halo The halo exchange of the node set, in host memory with
   * its send list on the model device, or null for a node set without halo
   * nodes. A model with further message-passing blocks reads features of the
   * sources of its edges, so a node set with halo nodes requires it: the
   * model refreshes the halo nodes from their owners before every block that
   * reads them and evaluates the owned nodes alone, that is the energies of
   * the owned nodes, the virial of the edges they own and the force of these
   * edges on both of their nodes, so that the forces on the halo nodes are
   * the contributions of this rank, which the caller folds onto their
   * owners. Every rank of the decomposition then calls the model at every
   * step, a rank without owned nodes included, and the messages travel on
   * ``world``. A collective border plan permits coordinated replay on
   * the partition with NCCL when every rank has nodes. MPI exchanges run
   * eagerly, with a stream wait per group of independent transfers.
   * A local model accepts a halo
   * only for a collective engine step explicitly bound to return forces
   * to their owners. The consumer then reads the owned prefix.
   * @param[in] box The cell of a periodic system in host memory, nine values
   * in the length unit of the model, row-major with the lattice vectors as
   * rows, or null for a non-periodic system. A model with a long-range
   * module that serves periodic systems evaluates the system over the images
   * of the cell, one whose module serves none rejects a cell, and every
   * other model ignores it.
   * @param[in] nloc Number of owned local nodes.
   * @param[in] nall_nodes Total local-plus-halo node count.
   * @param[in] edge_storage Number of edge storage slots.
   * @param[in] stream Accelerator stream (``cudaStream_t``) of the model device
   * on which the inputs were produced and the outputs will be consumed.
   * A non-null stream requires a CUDA build. The evaluation is ordered on
   * that stream and may still be in flight on return. A null stream selects
   * the calling thread's current stream for the model device and waits for
   * it before returning. Complete all work on the caller stream before
   * releasing the input and output buffers or destroying the model.
   *
   * Eligible evaluations without halo exchange can be captured on the second
   * consecutive call with the same stream, buffers and extents and replayed
   * while they stay the same. A periodic long-range model keeps a copy of
   * the cell for replay. Changing the cell waits for prior evaluations to
   * finish reading it. Evaluations on different streams run in call order.
   * A mesh change suspends single-domain replay for 64 calls. With a
   * collective border plan, ranks agree on replay for each mesh size.
   * Before capture the host waits for the submitting stream. Releasing a
   * graph after a change of buffers or extents waits only for work on this
   * model. set_charge_spin waits for previous evaluations of this model
   * before replacing its constants and completes the update before return.
   * Models in different threads of one process evaluate concurrently.
   * A device-wide wait outside DeePMD-kit during capture can invalidate
   * the capture. The model then evaluates without replay.
   * @param[in] step Optional engine callbacks that enqueue the input fill
   * and consume the force on the same stream as the evaluation. With this
   * argument the force, energy and virial output pointers may be null.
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

  int dim_chg_spin() const;

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * @param[in] charge_spin The condition, of length ``dim_chg_spin()``.
   **/
  void set_charge_spin(const std::vector<double>& charge_spin);

 protected:
  std::shared_ptr<deepmd::DeepPotBackend> dp;
};

class DeepPotModelDevi : public DeepBaseModelDevi {
 public:
  /**
   * @brief DP model deviation constructor without initialization.
   **/
  DeepPotModelDevi();
  virtual ~DeepPotModelDevi();
  /**
   * @brief DP model deviation constructor with initialization.
   * @param[in] models The names of the frozen model files.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_contents Each entry must be empty. The runtime reads
   * the .pt2 files from disk.
   **/
  DeepPotModelDevi(const std::vector<std::string>& models,
                   const int& gpu_rank = 0,
                   const std::vector<std::string>& file_contents =
                       std::vector<std::string>());
  /**
   * @brief Initialize the DP model deviation contrcutor.
   * @param[in] models The names of the frozen model files.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_contents Each entry must be empty. The runtime reads
   * the .pt2 files from disk.
   **/
  void init(const std::vector<std::string>& models,
            const int& gpu_rank = 0,
            const std::vector<std::string>& file_contents =
                std::vector<std::string>());

  /**
   * @brief Get the dimension of the charge/spin input.
   * @return The dimension of the charge/spin input (0 if the models have no
   *charge/spin embedding). Taken from the first model; all models are assumed
   *to share the same value.
   **/
  int dim_chg_spin() const {
    return numb_models > 0 ? dps[0]->dim_chg_spin() : 0;
  };

  /**
   * @brief Whether any of the models carries a long-range module; see
   * DeepPot::has_long_range().
   **/
  bool has_long_range() const {
    return std::any_of(dps.begin(), dps.end(),
                       [](const std::shared_ptr<DeepPot>& model) {
                         return model->has_long_range();
                       });
  };

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * Applied to every model, so that the deviation is taken between models
   * under the same condition.
   * @param[in] charge_spin The condition, of length ``dim_chg_spin()``.
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) {
    for (unsigned ii = 0; ii < dps.size(); ++ii) {
      dps[ii]->set_charge_spin(charge_spin);
    }
  };

  /**
   * @brief Evaluate the energy, force and virial by using these DP models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size natoms x dim_aparam.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using these DP models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[out] all_atom_energy The atomic energies of all models.
   * @param[out] all_atom_virial The atomic virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size natoms x dim_aparam.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& all_ener,
               std::vector<std::vector<VALUETYPE>>& all_force,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               std::vector<std::vector<VALUETYPE>>& all_atom_energy,
               std::vector<std::vector<VALUETYPE>>& all_atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /**
   * @brief Evaluate the energy, force and virial by using these DP models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] nghost Number of ghost atoms included in natoms.
   * @param[in] lmp_list The input neighbour list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size nsites x dim_aparam.
   * nsites is natoms if is_aparam_nall() is true and natoms - nghost otherwise.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   **/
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using these DP models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[out] all_atom_energy The atomic energies of all models.
   * @param[out] all_atom_virial The atomic virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] atype Atom types of size natoms.
   * @param[in] box Nine cell components, or empty for a nonperiodic system.
   * @param[in] nghost Number of ghost atoms included in natoms.
   * @param[in] lmp_list The input neighbour list.
   * @param[in] ago Update the internal neighbour list if ago is 0.
   * @param[in] fparam Frame parameters of size dim_fparam.
   * @param[in] aparam Atomic parameters of size nsites x dim_aparam.
   * nsites is natoms if is_aparam_nall() is true and natoms - nghost otherwise.
   * @param[in] charge_spin Charge/spin input of size dim_chg_spin. Leave it
   * empty to use the stored default_chg_spin.
   **/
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /// Select per-atom results for each model with one standalone frame.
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
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> member) {
      dps[i]->compute(ener[i], force[i], virial[i], member, coord, atype, box,
                      fparam, aparam, charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate);
  }

  /// Select per-atom results for each model with an external neighbor list.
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
    check_ensemble_box(box);
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> member) {
      dps[i]->compute(ener[i], force[i], virial[i], member, coord, atype, box,
                      nghost, inlist, ago, fparam, aparam, charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate);
  }

 protected:
  std::vector<std::shared_ptr<deepmd::DeepPot>> dps;

 private:
  /**
   * @brief Check that every model accepts the cell handed to the ensemble.
   * In non-periodic long-range inference the ensemble receives an empty
   * cell and requires a long-range module in every model.
   **/
  template <typename VALUETYPE>
  void check_ensemble_box(const std::vector<VALUETYPE>& dbox) const;
};
}  // namespace deepmd
