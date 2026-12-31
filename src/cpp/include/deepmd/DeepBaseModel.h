// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "atomic_outputs.h"
#include "common.h"
#include "neighbor_list.h"

namespace deepmd {

namespace detail {
struct DomainFailure;
}

/**
 * @brief Model state shared by the potential and spin runtimes.
 *
 * Both energy backends report the per-frame condition width and accept
 * the current condition through set_charge_spin. Canonical graph queries
 * select the GPU layout, indicate whether it always requires source CSR
 * and whether halo nodes need owner features. See canonical_graph.h.
 */
class DeepBaseModelBackend {
 public:
  virtual ~DeepBaseModelBackend() = default;

  const std::vector<std::string>& get_citation_keys() const {
    return citation_keys_;
  }

  /// Cutoff radius in angstroms.
  virtual double cutoff() const = 0;
  /// Number of atom types.
  virtual int numb_types() const = 0;
  /// Number of magnetic atom types.
  virtual int numb_types_spin() const = 0;
  /// Number of parameter values per frame.
  virtual int dim_fparam() const = 0;
  /// Number of parameter values per atom.
  virtual int dim_aparam() const = 0;
  /// Space-separated type names in model order.
  virtual void get_type_map(std::string& type_map) = 0;

  /// Return true if aparam includes ghost atoms.
  virtual bool is_aparam_nall() const = 0;
  /// Return true if the model supplies default frame parameters.
  virtual bool has_default_fparam() const = 0;

  /// Number of charge and spin values per frame, or zero if unconditioned.
  virtual int dim_chg_spin() const = 0;

  /// Validate a proposed condition without modifying the model.
  virtual void check_charge_spin(
      const std::vector<double>& charge_spin) const = 0;

  /// Replace the condition used when a frame omits charge_spin.
  virtual void set_charge_spin(const std::vector<double>& charge_spin) = 0;

  /** Whether the model's current state needs a whole-system atom count. */
  virtual bool requires_global_natoms() const { return false; }

  /** Set the global model-atom count for single-frame domain evaluations. */
  virtual void set_global_natoms(std::int64_t) {}

  /// Invalidate missed neighbor updates and report whether the model votes.
  virtual bool discard_input(const InputNlist&, bool) { return false; }

  /// Reject the pending frame on all ranks participating in its exchange.
  virtual void reject_input(const InputNlist&) const {}

 protected:
  std::vector<std::string> citation_keys_;
};

/**
 * @brief Metadata and state shared by DeepPot and DeepSpin.
 *
 * To load a .pt2 model, pass its path and leave file_content empty. The model
 * runs on its compiled target. CUDA requires a nonnegative gpu_rank (default
 * zero) and selects gpu_rank modulo the visible device count. CPU models
 * ignore gpu_rank. Call init before evaluation or metadata queries. Failed
 * initialization can be retried. Further calls after success are ignored.
 * Copies share the model and its current charge and spin condition.
 *
 * Standalone batches contain at least one atom per frame. For F frames of
 * N atoms, supply row-major coordinates (F, N, 3) in angstroms and N type
 * indices in model order. Supply a cell (F, 9) with lattice vectors as rows
 * or an empty vector for nonperiodic frames. The outputs are F double
 * energies in eV, forces (F, N, 3) in eV per angstrom and virials (F, 9)
 * in eV. Scalar energy requires a single frame. See AtomicOutputs for
 * per-atom results and external neighbor lists.
 *
 * Supply dim_fparam() values per frame unless a default is available, and
 * dim_aparam() values per atom. Each parameter and charge_spin may contain
 * one frame to broadcast or the complete batch. A two-value condition gives
 * total charge in elementary charge units followed by spin multiplicity.
 * Omit charge_spin when dim_chg_spin() is zero. Native calls reject a
 * nonempty condition in that case. Omission selects the current condition,
 * initially the archive default if present. Without a default, supply the
 * condition or install it with set_charge_spin(). For a model restricted
 * to one condition per call, every explicit row must match the current one.
 */
class DeepBaseModel {
 public:
  DeepBaseModel();
  DeepBaseModel(const DeepBaseModel&) = default;
  DeepBaseModel& operator=(const DeepBaseModel& other);
  virtual ~DeepBaseModel();

  /// Print the SDK summary with a prefix on each line.
  void print_summary(const std::string& pre) const;

  /// Cutoff radius in angstroms.
  double cutoff() const;
  /// Number of atom types.
  int numb_types() const;
  /// Number of magnetic atom types.
  int numb_types_spin() const;
  /// Number of parameter values per frame.
  int dim_fparam() const;
  /// Number of parameter values per atom.
  int dim_aparam() const;
  /// Space-separated type names in model order.
  void get_type_map(std::string& type_map);

  /// Method citation keys in archive order. Empty before initialization
  /// or when the archive provides no citations.
  const std::vector<std::string>& get_citation_keys() const;

  /// Return true if aparam includes ghost atoms.
  bool is_aparam_nall() const;
  /// Return true if the model supplies default frame parameters.
  bool has_default_fparam() const;

  /**
   * Whether the current charge or multiplicity needs global normalization.
   * For a distributed frame, install the condition with set_charge_spin()
   * before this query. A per-call condition leaves the query unchanged.
   * If required, pass the total number of mapped physical atoms to
   * set_global_natoms() on every rank. Pass zero to resume per-frame
   * counting for complete systems.
   */
  bool requires_global_natoms() const;

  /** Set the number of physical model atoms across all domains. A nonpositive
   * value restores the per-frame fallback. Local ownership is unchanged. */
  void set_global_natoms(std::int64_t count);

 protected:
  friend struct detail::DomainFailure;
  friend class DeepBaseModelDevi;
  DeepBaseModelBackend& backend() const;

  // Base assignment may replace a potential with a spin model or vice versa.
  template <class Backend>
  Backend& typed_backend() const {
    if (auto* typed = dynamic_cast<Backend*>(&backend())) {
      return *typed;
    }
    throw deepmd_exception("The assigned model has a different type.");
  }

  // The atom count includes ghosts. An empty domain is one frame.
  static void check_scalar_energy(std::size_t coord_size,
                                  std::size_t natoms,
                                  std::size_t box_size,
                                  int nframes = 1) {
    if (nframes != 1 || coord_size != 3 * natoms ||
        (box_size != 0 && box_size != 9)) {
      throw deepmd_exception(
          "Scalar energy requires one frame with 3 * natoms coordinates and "
          "zero or nine cell values. Use a vector of energies for a batch.");
    }
  }

  std::shared_ptr<deepmd::DeepBaseModelBackend> dpbase;
};

/**
 * @brief Predictions for one frame in model order.
 *
 * Supply one complete frame or one external list, with 3N coordinates and
 * zero or nine cell values. Each member returns an energy, 3N force
 * components and nine virial components, with optional per-atom fields.
 * Input type indices must have the same meaning in every member. Metadata
 * describes the first member. The cutoff is the maximum across members,
 * and a potential ensemble reports long range if any member uses it.
 * Explicit inputs must match every member's widths and ghost layout.
 * Omit a frame parameter only if every member that needs it provides
 * its own default.
 * set_charge_spin() validates the condition against every member before
 * applying it. An unsupported condition leaves all members unchanged.
 *
 * For a domain decomposition that requires a global atom count, evaluate
 * the members individually and set the total number of mapped physical
 * atoms on each model before evaluation.
 * @see DeepBaseModel
 * @see AtomicOutputs
 */
class DeepBaseModelDevi {
 public:
  DeepBaseModelDevi();
  DeepBaseModelDevi(const DeepBaseModelDevi&) = default;
  DeepBaseModelDevi& operator=(const DeepBaseModelDevi& other);
  virtual ~DeepBaseModelDevi();

  /// Largest member cutoff in angstroms.
  double cutoff() const {
    require_members();
    double radius = 0.0;
    for (const auto& model : dpbases) {
      radius = std::max(radius, model->cutoff());
    }
    return radius;
  }
  /// Number of atom types.
  int numb_types() const { return first().numb_types(); }
  /// Number of magnetic atom types.
  int numb_types_spin() const { return first().numb_types_spin(); }
  /// Number of parameter values per frame.
  int dim_fparam() const { return first().dim_fparam(); }
  /// Number of parameter values per atom.
  int dim_aparam() const { return first().dim_aparam(); }
  /// Mean energy across all models.
  template <typename VALUETYPE>
  void compute_avg(VALUETYPE& dener, const std::vector<VALUETYPE>& all_energy);
  /// Component-wise mean across model rows.
  template <typename VALUETYPE>
  void compute_avg(std::vector<VALUETYPE>& avg,
                   const std::vector<std::vector<VALUETYPE>>& xx);
  /// One RMS Euclidean distance from the mean per group of stride components.
  template <typename VALUETYPE>
  void compute_std(std::vector<VALUETYPE>& std,
                   const std::vector<VALUETYPE>& avg,
                   const std::vector<std::vector<VALUETYPE>>& xx,
                   const int& stride);
  /// Divide each deviation from compute_std in place by the norm of its
  /// group mean plus eps.
  template <typename VALUETYPE>
  void compute_relative_std(std::vector<VALUETYPE>& std,
                            const std::vector<VALUETYPE>& avg,
                            const VALUETYPE eps,
                            const int& stride);
  /// One deviation per atomic energy.
  template <typename VALUETYPE>
  void compute_std_e(std::vector<VALUETYPE>& std,
                     const std::vector<VALUETYPE>& avg,
                     const std::vector<std::vector<VALUETYPE>>& xx);
  /// One deviation per three-component force.
  template <typename VALUETYPE>
  void compute_std_f(std::vector<VALUETYPE>& std,
                     const std::vector<VALUETYPE>& avg,
                     const std::vector<std::vector<VALUETYPE>>& xx);
  /// Normalize each force deviation in place by the mean force norm plus eps.
  template <typename VALUETYPE>
  void compute_relative_std_f(std::vector<VALUETYPE>& std,
                              const std::vector<VALUETYPE>& avg,
                              const VALUETYPE eps);
  /// Return true if the first member uses atomic parameters on ghosts.
  bool is_aparam_nall() const { return first().is_aparam_nall(); }
  /// Return true if the first member supplies default frame parameters.
  bool has_default_fparam() const { return first().has_default_fparam(); }

 protected:
  friend struct detail::DomainFailure;

  void require_members() const {
    if (dpbases.empty()) {
      throw deepmd_exception(
          "Initialize the ensemble with at least one model first.");
    }
  }

  template <class Member>
  Member& checked_member(std::size_t index) const {
    if (index >= dpbases.size() || !dpbases[index]) {
      throw deepmd_exception(
          "Initialize the ensemble with at least one model first.");
    }
    if (auto* model = dynamic_cast<Member*>(dpbases[index].get())) {
      return *model;
    }
    throw deepmd_exception("The assigned model has a different type.");
  }

  const DeepBaseModel& first() const {
    return checked_member<DeepBaseModel>(0);
  }

  template <class Model>
  void load_members(const std::vector<std::string>& paths,
                    int gpu_rank,
                    const std::vector<std::string>& contents) {
    if (!dpbases.empty()) {
      std::cerr << "WARNING: The model is already initialized. "
                   "Ignoring this call to init.\n";
      return;
    }
    if (paths.empty()) {
      throw deepmd_exception("Provide at least one model path.");
    }
    std::vector<std::shared_ptr<DeepBaseModel>> bases;
    bases.reserve(paths.size());
    for (std::size_t i = 0; i < paths.size(); ++i) {
      bases.push_back(std::make_shared<Model>(
          paths[i], gpu_rank, i < contents.size() ? contents[i] : ""));
    }
    dpbases.swap(bases);
  }

  // Members may have different embedding ranges or no condition at all.
  // Validate every proposed row before replacing any member's constants.
  template <class Backend>
  void set_member_conditions(const std::vector<double>& condition) {
    require_members();
    for (const auto& model : dpbases) {
      model->typed_backend<Backend>().check_charge_spin(condition);
    }
    for (const auto& model : dpbases) {
      model->backend().set_charge_spin(condition);
    }
  }

  // Report the active exception before any remaining member exchanges data.
  void reject_input(const InputNlist& list, std::size_t submitted) const;

  // Each member owns one contiguous block in every requested field.
  template <typename T, typename Evaluate>
  void compute_models(std::vector<ENERGYTYPE>& energy,
                      std::vector<std::vector<T>>& force,
                      std::vector<std::vector<T>>& virial,
                      AtomicOutputs<std::vector<T>> atomic,
                      Evaluate evaluate,
                      std::vector<std::vector<T>>* magnetic = nullptr,
                      const InputNlist* list = nullptr) {
    require_members();
    const std::size_t count = dpbases.size();
    std::size_t submitted = 0;
    try {
      energy.resize(count);
      force.resize(count);
      virial.resize(count);
      if (magnetic) {
        magnetic->resize(count);
      }
      if (atomic.energy) {
        atomic.energy->resize(count);
      }
      if (atomic.virial) {
        atomic.virial->resize(count);
      }
      while (submitted < count) {
        const auto i = submitted++;
        evaluate(static_cast<unsigned>(i),
                 {atomic.energy ? &(*atomic.energy)[i] : nullptr,
                  atomic.virial ? &(*atomic.virial)[i] : nullptr});
      }
    } catch (const std::exception&) {
      if (list) {
        reject_input(*list, submitted);
      }
      throw;
    }
  }

  std::vector<std::shared_ptr<DeepBaseModel>> dpbases;
};
}  // namespace deepmd
