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
  /**
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   *and atomic virial by using this DP with spin input.
   * @note The double precision interface is used by i-PI, ABACUS, and
   *CP2k.
   * @param[out] ener The system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atomic Requested per-atom fields.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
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
  /** @} */

  /**
   * @brief Evaluate one frame with an external neighbor list.
   * @note The double precision interface is used by LAMMPS and AMBER.
   * @param[out] ener A vector containing one system energy.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atomic Requested per-atom fields.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
   * @brief Get the per-type use_spin flags.
   * @return A vector of booleans indicating which atom types have spin enabled.
   **/
  virtual std::vector<bool> get_use_spin() const = 0;

  /**
   * @brief Evaluate a device-resident compact graph with per-node moments.
   * The virtual-site spin model requires a physical neighbor list.
   * See DeepSpin::compute_canonical_graph_gpu for the device pointer and
   * graph contracts.
   */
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
  virtual bool uses_canonical_graph_inference() const;
  virtual bool canonical_graph_requires_source_csr() const;
  virtual bool canonical_graph_requires_halo() const;

  /**
   * @brief Whether the model uses native spin.
   * Native-spin models take the magnetic moment as a per-node descriptor
   * input and carry no virtual atoms.
   */
  virtual bool uses_native_spin_scheme() const;
  virtual const std::vector<double>& virtual_scale() const noexcept = 0;
};

/**
 * @brief Spin potential inference from an exported .pt2 model.
 **/
class DeepSpin : public DeepBaseModel {
 public:
  /**
   * @brief DP constructor without initialization.
   **/
  DeepSpin();
  virtual ~DeepSpin();
  /**
   * @brief DP constructor with initialization.
   * @param[in] model The name of the frozen model file.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_content Must be empty. The runtime reads the .pt2 file.
   **/
  DeepSpin(const std::string& model,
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
   * @brief Evaluate the energy, force, magnetic force and virial by using this
   *DP with spin input.
   * @param[out] ener System energy. A scalar requires exactly one frame.
   * A vector receives one energy per frame.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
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
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  template <typename VALUETYPE>
  void compute(std::vector<ENERGYTYPE>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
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
    dp->computew(ener, force, force_mag, virial, atomic, coord, spin, atype,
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
    check_scalar_energy(coord.size(), atype.size(), box.size());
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
    dp->computew(ener, force, force_mag, virial, atomic, coord, spin, atype,
                 box, nghost, inlist, ago, fparam, aparam, charge_spin);
  }

  /**
   * @brief Evaluate one frame with an external neighbor list.
   * @param[out] ener System energy as a scalar or a one-element vector.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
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
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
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
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   *and atomic virial by using this DP with spin input.
   * @param[out] ener System energy. A scalar requires exactly one frame.
   * A vector receives one energy per frame.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord The coordinates of atoms. The array should be of size
   *nframes x natoms x 3.
   * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should
   *be of size nframes x natoms x 3.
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
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */

  /**
   * @brief Evaluate one frame with an external neighbor list.
   * @param[out] ener System energy as a scalar or a one-element vector.
   * @param[out] force The force on each atom.
   * @param[out] force_mag The magnetic force on each atom.
   * @param[out] virial The virial.
   * @param[out] atom_energy The atomic energy.
   * @param[out] atom_virial The atomic virial.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());
  /** @} */

  /**
   * @brief Get dimension of the charge/spin condition inputs.
   * @return The dimension of charge_spin; 0 when the model does not support
   *charge/spin conditioning.
   **/
  int dim_chg_spin() const;

  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   * @param[in] charge_spin The condition, of length ``dim_chg_spin()``.
   **/
  void set_charge_spin(const std::vector<double>& charge_spin);

  /**
   * @brief Get the per-type use_spin flags.
   * @return A vector of booleans indicating which atom types have spin enabled.
   **/
  std::vector<bool> get_use_spin() const;

  /**
   * @brief Whether the loaded artifact uses the compact canonical graph ABI.
   */
  bool uses_canonical_graph_inference() const;

  /**
   * @brief Whether every compact canonical evaluation reads the source CSR,
   * rather than only an evaluation that requests the per-atom virial, as
   * DeepPot::canonical_graph_requires_source_csr reports for a model without
   * spin.
   */
  bool canonical_graph_requires_source_csr() const;

  /**
   * @brief Whether a compact canonical evaluation of a node set with halo
   * nodes requires its halo exchange, as DeepPot::canonical_graph_requires_halo
   * reports for a model without spin.
   */
  bool canonical_graph_requires_halo() const;

  /**
   * @brief Whether the loaded artifact is served under the native spin
   * scheme rather than the virtual-atom scheme.
   */
  bool uses_native_spin_scheme() const;

  /** Per-type virtual displacement multipliers, empty for native spin. */
  const std::vector<double>& virtual_scale() const noexcept;

  /**
   * @brief Fully device-resident inference for a compact canonical native-spin
   *artifact.
   *
   * The native-spin twin of DeepPot::compute_canonical_graph_gpu: the same
   *dual-CSR compact schema plus the per-node moment, and the magnetic force
   *among the outputs. All pointers reference accelerator memory on the model
   *device and every output is written device-to-device. ``edge_storage`` is
   *the allocated edge capacity; the physical edge count is the last entry of
   *``d_destination_row_ptr`` and the tail beyond it is ignored.
   *
   * @param[out] d_atom_energy Per-atom energy, [nloc].
   * @param[out] d_force Per-node force, [nall_nodes * 3] row-major.
   * @param[out] d_force_mag Per-node magnetic force, [nall_nodes * 3]
   *row-major.
   * @param[out] d_virial Virial of the graph, [9], or null when it is not
   *requested.
   * @param[out] d_atom_virial Per-node virial, [nall_nodes * 9] row-major, or
   *null when the per-atom virial is not requested.
   * @param[in] d_atype Per-node atom types, [nall_nodes].
   * @param[in] d_source Source-node index per edge, [edge_storage].
   * @param[in] index_width Width of each source index, four or eight bytes.
   * @param[in] d_edge_vec Destination-major edge vectors, [edge_storage * 3].
   * @param[in] d_destination_row_ptr Destination CSR offsets, [nall_nodes + 1].
   * @param[in] d_source_row_ptr Source CSR offsets, [nall_nodes + 1]. The
   *source CSR is read only for the per-atom virial and may be null, together
   *with ``d_source_order``, when ``d_atom_virial`` is null.
   * @param[in] d_source_order Source-grouped edge positions, [edge_storage].
   * @param[in] d_spin Per-node magnetic moment, [nall_nodes * 3] row-major;
   *ghost rows carry their owner's moment.
   * @param[in] world Pointer to the MPI communicator of the caller (an
   *``MPI_Comm``) when the system spans several ranks, or null on a single
   *rank, with the semantics of DeepPot::compute_canonical_graph_gpu.
   * @param[in] halo The halo exchange of the node set, or null for a node set
   *without halo nodes, with the semantics of
   *DeepPot::compute_canonical_graph_gpu; canonical_graph_requires_halo()
   *reports whether the model reads it.
   * @param[in] nloc Number of local atoms.
   * @param[in] nall_nodes Graph node count (local + ghost).
   * @param[in] edge_storage Allocated edge capacity.
   * @param[in] stream Accelerator stream (``cudaStream_t``) of the model
   *device on which the inputs were produced and the outputs will be consumed,
   *with the semantics of DeepPot::compute_canonical_graph_gpu.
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

  /**
   * @brief Evaluate a canonical step with engine callbacks.
   *
   * The graph and stream follow the pointer-output overload. When ``step``
   * supplies a consumer, it receives the spatial force followed by the
   * magnetic force on the bound stream. The corresponding output pointers
   * can be null.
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
                                   void* stream,
                                   const DP_CanonicalStep* step);

 protected:
  std::shared_ptr<deepmd::DeepSpinBackend> dp;
};

class DeepSpinModelDevi : public DeepBaseModelDevi {
 public:
  /**
   * @brief DP model deviation constructor without initialization.
   **/
  DeepSpinModelDevi();
  virtual ~DeepSpinModelDevi();
  /**
   * @brief DP model deviation constructor with initialization.
   * @param[in] models The names of the frozen model files.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_contents Each entry must be empty. The runtime reads
   * the .pt2 files from disk.
   **/
  DeepSpinModelDevi(const std::vector<std::string>& models,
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
   * @brief Evaluate the energy, force and virial by using these DP spin models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_force_mag The magnetic forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /**
   * @brief Evaluate the energy, force, virial, atomic energy, and atomic virial
   *by using these DP spin models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_force_mag The magnetic forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[out] all_atom_energy The atomic energies of all models.
   * @param[out] all_atom_virial The atomic virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               std::vector<std::vector<VALUETYPE>>& all_atom_energy,
               std::vector<std::vector<VALUETYPE>>& all_atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /**
   * @brief Evaluate the energy, force, magnetic force and virial by using these
   *DP spin models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_force_mag The magnetic forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
               std::vector<std::vector<VALUETYPE>>& all_force_mag,
               std::vector<std::vector<VALUETYPE>>& all_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /**
   * @brief Evaluate the energy, force, magnetic force, virial, atomic energy,
   *and atomic virial by using these DP spin models.
   * @param[out] all_ener One system energy per model for a single frame.
   * @param[out] all_force The forces on each atom of all models.
   * @param[out] all_force_mag The magnetic forces on each atom of all models.
   * @param[out] all_virial The virials of all models.
   * @param[out] all_atom_energy The atomic energies of all models.
   * @param[out] all_atom_virial The atomic virials of all models.
   * @param[in] coord Atomic coordinates of size natoms x 3.
   * @param[in] spin Atomic spins of size natoms x 3. Use a zero vector
   * for each nonmagnetic atom.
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
               const std::vector<VALUETYPE>& fparam = std::vector<VALUETYPE>(),
               const std::vector<VALUETYPE>& aparam = std::vector<VALUETYPE>(),
               const std::vector<double>& charge_spin = std::vector<double>());

  /**
   * @brief Get the per-type use_spin flags from the first model.
   * @return A vector of booleans indicating which atom types have spin enabled.
   **/
  std::vector<bool> get_use_spin() const;

  /// Select per-atom results for each model with one standalone frame.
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
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> member) {
      dps[i]->compute(ener[i], force[i], force_mag[i], virial[i], member, coord,
                      spin, atype, box, fparam, aparam, charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate, &force_mag);
  }

  /// Select per-atom results for each model with an external neighbor list.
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
    const auto evaluate = [&](unsigned i, AtomicOutputs<T> member) {
      dps[i]->compute(ener[i], force[i], force_mag[i], virial[i], member, coord,
                      spin, atype, box, nghost, inlist, ago, fparam, aparam,
                      charge_spin);
    };
    compute_models(ener, force, virial, atomic, evaluate, &force_mag);
  }

 protected:
  std::vector<std::shared_ptr<deepmd::DeepSpin>> dps;
};
}  // namespace deepmd
