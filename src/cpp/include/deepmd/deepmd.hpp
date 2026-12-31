// SPDX-License-Identifier: LGPL-3.0-or-later
/**
 * @file
 * @brief C++11 interface to libdeepmd_c.
 *
 * Use this header with the matching libdeepmd_c. External neighbor lists
 * require C API version 34 or later to report input errors to other ranks.
 * Call init before querying or evaluating a default-constructed model.
 * A failed initialization may be retried. Further calls after success
 * are ignored for potentials, spin models and ensembles. DeepTensor
 * rejects repeated initialization. Pass .pt2 paths and leave file contents
 * empty. Models run on their compiled target. For CUDA, gpu_rank must be
 * nonnegative and selects the rank modulo the visible device count. The
 * default is zero. CPU models ignore gpu_rank.
 *
 * Copies of potential, spin and ensemble models share the C handle,
 * its current condition and its error status. DeepTensor is move-only.
 * A successful operation on an initialized handle clears the diagnostic
 * from a failed operation. Serialize each host call across all copies
 * and views of a handle. Use separate handles for concurrent host calls.
 * Store each result in a distinct object, separate from all inputs. Keep
 * scalar outputs outside the storage of vectors passed to the same call.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomic_outputs.h"
#include "c_api.h"
#include "ensemble_statistics.h"
#include "tensor.h"

namespace deepmd {
namespace hpp {
/**
 * @brief An input check or an operation in the C library failed.
 **/
struct deepmd_exception : public std::runtime_error {
 public:
  deepmd_exception() : runtime_error("DeePMD-kit C API Error!") {};
  deepmd_exception(const std::string& msg)
      : runtime_error(std::string("DeePMD-kit C API Error: ") + msg) {};
};

namespace detail {
using String = std::unique_ptr<const char, decltype(&DP_DeleteChar)>;

inline void check_status(const char* message) {
  const String error(message, DP_DeleteChar);
  if (!error) {
    throw deepmd_exception("No status message was returned.");
  }
  if (*error) {
    throw deepmd_exception(error.get());
  }
}

template <class T>
struct EnergyAPI;

template <>
struct EnergyAPI<double> {
  static constexpr auto potential = DP_DeepPotCompute3;
  static constexpr auto potential_list = DP_DeepPotComputeNList3;
  static constexpr auto mixed = DP_DeepPotComputeMixedType;
  static constexpr auto spin = DP_DeepSpinCompute3;
  static constexpr auto spin_list = DP_DeepSpinComputeNList3;
  static constexpr auto potentials = DP_DeepPotModelDeviCompute3;
  static constexpr auto potentials_list = DP_DeepPotModelDeviComputeNList3;
  static constexpr auto spins = DP_DeepSpinModelDeviCompute3;
  static constexpr auto spins_list = DP_DeepSpinModelDeviComputeNList3;
};

template <>
struct EnergyAPI<float> {
  static constexpr auto potential = DP_DeepPotComputef3;
  static constexpr auto potential_list = DP_DeepPotComputeNListf3;
  static constexpr auto mixed = DP_DeepPotComputeMixedTypef;
  static constexpr auto spin = DP_DeepSpinComputef3;
  static constexpr auto spin_list = DP_DeepSpinComputeNListf3;
  static constexpr auto potentials = DP_DeepPotModelDeviComputef3;
  static constexpr auto potentials_list = DP_DeepPotModelDeviComputeNListf3;
  static constexpr auto spins = DP_DeepSpinModelDeviComputef3;
  static constexpr auto spins_list = DP_DeepSpinModelDeviComputeNListf3;
};

// Resizing one output must not invalidate a borrowed input or the address
// of another output. Compare vector objects, including empty vectors.
inline void check_outputs(std::initializer_list<const void*> outputs,
                          std::initializer_list<const void*> inputs) {
  for (auto it = outputs.begin(); it != outputs.end(); ++it) {
    if (*it && (std::find(outputs.begin(), it, *it) != it ||
                std::find(inputs.begin(), inputs.end(), *it) != inputs.end())) {
      throw deepmd_exception(
          "Use distinct output vectors and keep them separate from inputs.");
    }
  }
}

inline double* energy_pointer(std::vector<double>& vec, size_t nframes) {
  vec.resize(nframes);
  return vec.data();
}

inline double* energy_pointer(double& vec, size_t nframes) {
  if (nframes != 1) {
    throw deepmd::hpp::deepmd_exception(
        "Scalar energy requires one frame. Use std::vector<double> for "
        "multiple frames.");
  }
  return &vec;
}

// A null pointer omits a field. An empty domain still participates in the
// same request as its peers, even if vector::data() returns null.
template <typename T>
T* output_buffer(std::vector<T>* field, size_t count, T& empty) {
  if (!field) {
    return nullptr;
  }
  field->resize(count);
  return count ? field->data() : &empty;
}

// The sentinel remains live until the C call returns, including requests
// for a field on a rank without atoms.
template <class T>
struct EnergyOutputs {
  T empty;
  double* energy;
  T* force;
  T* magnetic;
  T* virial;
  T* atomic_energy;
  T* atomic_virial;

  template <class Energy>
  void resize(size_t frames,
              size_t atoms,
              Energy& e,
              std::vector<T>& f,
              std::vector<T>& v,
              AtomicOutputs<T> atomic,
              std::vector<T>* fm = nullptr) {
    energy = energy_pointer(e, frames);
    force = output_buffer(&f, frames * atoms * 3, empty);
    magnetic = output_buffer(fm, frames * atoms * 3, empty);
    virial = output_buffer(&v, frames * 9, empty);
    atomic_energy = output_buffer(atomic.energy, frames * atoms, empty);
    atomic_virial = output_buffer(atomic.virial, frames * atoms * 9, empty);
  }
};

template <class T>
struct EnsembleOutputs {
  using Rows = std::vector<std::vector<T>>;
  std::vector<double> energy;
  std::vector<T> force, magnetic, virial, atomic_energy, atomic_virial;
  EnergyOutputs<T> buffers;

  void resize(size_t models,
              size_t atoms,
              AtomicOutputs<std::vector<T>> atomic,
              bool spin) {
    buffers.resize(models, atoms, energy, force, virial,
                   {atomic.energy ? &atomic_energy : nullptr,
                    atomic.virial ? &atomic_virial : nullptr},
                   spin ? &magnetic : nullptr);
  }

  // Each field is contiguous in the C API, with the model axis first.
  void split(Rows& rows, const std::vector<T>& flat) const {
    rows.resize(energy.size());
    const size_t width = flat.size() / energy.size();
    auto begin = flat.begin();
    for (auto& row : rows) {
      row.assign(begin, begin + width);
      begin += width;
    }
  }

  void write(std::vector<double>& e,
             Rows& f,
             Rows& v,
             AtomicOutputs<std::vector<T>> atomic,
             Rows* fm = nullptr) {
    split(f, force);
    split(v, virial);
    if (fm) {
      split(*fm, magnetic);
    }
    if (atomic.energy) {
      split(*atomic.energy, atomic_energy);
    }
    if (atomic.virial) {
      split(*atomic.virial, atomic_virial);
    }
    e = std::move(energy);
  }
};

inline int checked_count(size_t count, const char* field) {
  if (count > std::numeric_limits<int>::max()) {
    throw deepmd_exception(std::string(field) + " exceeds the C API range.");
  }
  return static_cast<int>(count);
}

// An empty domain represents one frame even when a rank owns no atoms.
inline int frame_count(size_t coord_size,
                       size_t natoms,
                       size_t box_size,
                       int nghost = 0) {
  const size_t nframes = natoms == 0 ? 1 : coord_size / 3 / natoms;
  if (nframes == 0 || nframes * natoms * 3 != coord_size) {
    throw deepmd_exception(
        "coord must contain three components per atom in each complete frame.");
  }
  checked_count(natoms, "Atom count");
  if (box_size != 0 && (box_size % 9 != 0 || box_size / 9 != nframes)) {
    throw deepmd_exception(
        "box must be empty or contain nine values per frame.");
  }
  if (nghost < 0 || static_cast<size_t>(nghost) > natoms) {
    throw deepmd_exception("nghost must be between zero and natoms.");
  }
  return checked_count(nframes, "Frame count");
}

inline size_t single_frame_atoms(size_t coord_size,
                                 size_t natoms,
                                 size_t box_size,
                                 int nghost = 0) {
  if (frame_count(coord_size, natoms, box_size, nghost) != 1) {
    throw deepmd_exception("This operation requires exactly one frame.");
  }
  return natoms;
}

inline size_t mixed_type_atoms(int nframes,
                               size_t coord_size,
                               size_t type_size,
                               size_t box_size) {
  if (nframes <= 0 || type_size % nframes != 0) {
    throw deepmd_exception(
        "Mixed types require a positive frame count and an equal number of "
        "atom types per frame.");
  }
  const size_t natoms = type_size / nframes;
  if (frame_count(coord_size, natoms, box_size) != nframes) {
    throw deepmd_exception("coord and atype must describe the same frames.");
  }
  return natoms;
}

template <typename T>
inline const T* checked_spin(const std::vector<T>& spin, size_t coord_size) {
  if (spin.size() != coord_size) {
    throw deepmd_exception("spin must contain one vector per atom per frame.");
  }
  return spin.data();
}

// Borrow complete arrays. Only a shared row of a multi-frame batch needs
// storage for expansion to the C ABI.
template <class T>
const T* frame_values(const char* name,
                      const std::vector<T>& values,
                      size_t width,
                      size_t frames,
                      bool optional,
                      std::vector<T>& storage) {
  if (values.empty() && (optional || !width)) {
    return nullptr;
  }
  if (width && frames > values.max_size() / width) {
    throw deepmd_exception(std::string(name) +
                           " exceeds the maximum array size.");
  }
  if (values.size() == frames * width) {
    return values.data();
  }
  if (values.size() != width) {
    std::string message = std::string(name) + " has " +
                          std::to_string(values.size()) + " values. Expected " +
                          std::to_string(width);
    if (frames > 1 && width) {
      message += " shared values or " + std::to_string(frames * width) +
                 " values for " + std::to_string(frames) + " frames";
    } else {
      message += " values";
    }
    throw deepmd_exception(message + (optional ? " or an empty vector." : "."));
  }
  storage.resize(frames * width);
  for (size_t i = 0; i < frames; ++i) {
    std::copy(values.begin(), values.end(), storage.begin() + i * width);
  }
  return storage.data();
}

}  // namespace detail

/// Return the build and runtime summary with a prefix on every line.
inline std::string get_summary(const std::string& prefix) {
  const detail::String text(DP_GetSummary(prefix.c_str()), DP_DeleteChar);
  if (!text) {
    throw deepmd_exception("Could not retrieve the DeePMD-kit summary.");
  }
  return text.get();
}

/**
 * @brief Borrow per-frame conditions or broadcast one row into
 * charge_spin_tiled. Returns null for an omitted or unsupported condition.
 * Throws deepmd_exception on a length mismatch. Omitting the condition selects
 * the current one, initially the archive default if present.
 */
template <typename FPTYPE>
inline const FPTYPE* validate_charge_spin(
    const std::vector<FPTYPE>& charge_spin,
    const int dchgspin,
    const unsigned int nframes,
    std::vector<FPTYPE>& charge_spin_tiled) {
  charge_spin_tiled.clear();
  if (charge_spin.empty()) {
    return nullptr;
  }
  if (dchgspin == 0) {
    std::cerr << "WARNING: This model does not support charge and spin "
                 "conditioning. Ignoring charge_spin.\n";
    return nullptr;
  }
  return detail::frame_values("charge_spin", charge_spin, dchgspin, nframes,
                              true, charge_spin_tiled);
}

/**
 * @brief A neighbor list borrowing its arrays and communication buffers.
 * Keep them at stable addresses throughout use. Rebuild the handle to
 * change the row count or array addresses. Assigning fields on the view
 * does not update the C handle. See DP_Nlist.
 **/
struct InputNlist {
  InputNlist() : InputNlist(0, nullptr, nullptr, nullptr) {}

  InputNlist(int inum_, int* ilist_, int* numneigh_, int** firstneigh_)
      : nl(checked(DP_NewNlist(inum_, ilist_, numneigh_, firstneigh_))),
        inum(inum_),
        ilist(ilist_),
        numneigh(numneigh_),
        firstneigh(firstneigh_) {}

  InputNlist(int inum_,
             int* ilist_,
             int* numneigh_,
             int** firstneigh_,
             int nswap,
             int* sendnum,
             int* recvnum,
             int* firstrecv,
             int** sendlist,
             int* sendproc,
             int* recvproc,
             void* world,
             int nprocs = 1)
      : nl(checked(DP_NewNlist_comm(inum_,
                                    ilist_,
                                    numneigh_,
                                    firstneigh_,
                                    nswap,
                                    sendnum,
                                    recvnum,
                                    firstrecv,
                                    sendlist,
                                    sendproc,
                                    recvproc,
                                    world,
                                    nprocs))),
        inum(inum_),
        ilist(ilist_),
        numneigh(numneigh_),
        firstneigh(firstneigh_) {}

  InputNlist(const InputNlist&) = delete;
  InputNlist& operator=(const InputNlist&) = delete;
  InputNlist(InputNlist&& other) noexcept
      : nl(other.nl),
        inum(other.inum),
        ilist(other.ilist),
        numneigh(other.numneigh),
        firstneigh(other.firstneigh) {
    other.nl = nullptr;
  }
  InputNlist& operator=(InputNlist&& other) noexcept {
    if (this != &other) {
      DP_DeleteNlist(nl);
      nl = other.nl;
      inum = other.inum;
      ilist = other.ilist;
      numneigh = other.numneigh;
      firstneigh = other.firstneigh;
      other.nl = nullptr;
    }
    return *this;
  }
  ~InputNlist() { DP_DeleteNlist(nl); }
  /// C API neighbor list.
  DP_Nlist* nl;
  /// Number of central atoms.
  int inum;
  /// Central atom index per row.
  int* ilist;
  /// Neighbor count per row.
  int* numneigh;
  /// Neighbor indices per row.
  int** firstneigh;
  /// Skip entries equal to -1. Decode other entries as firstneigh[row][k] &
  /// mask.
  void set_mask(int mask) { DP_NlistSetMask(nl, mask); }
  /// Borrow each input atom's local owner index, including ghost rows.
  void set_mapping(int* mapping) { DP_NlistSetMapping(nl, mapping); }

 private:
  static DP_Nlist* checked(DP_Nlist* list) {
    std::unique_ptr<DP_Nlist, decltype(&DP_DeleteNlist)> next(list,
                                                              DP_DeleteNlist);
    detail::check_status(DP_NlistCheckOK(list));
    return next.release();
  }
};

/**
 * @brief Build a plain list that borrows the neighbor rows.
 * Allocate ilist, numneigh and firstneigh for from_nlist.size() rows. Keep
 * source rows alive at stable addresses. Empty rows may have null pointers.
 * Conversion discards a communication plan. Reapply the mask and owner map.
 * @param[out] to_nlist Neighbor list with storage for each central atom.
 * @param[in] from_nlist Neighbor indices grouped by central atom.
 */
void inline convert_nlist(InputNlist& to_nlist,
                          std::vector<std::vector<int>>& from_nlist) {
  to_nlist.inum =
      detail::checked_count(from_nlist.size(), "Central atom count");
  for (int ii = 0; ii < to_nlist.inum; ++ii) {
    to_nlist.ilist[ii] = ii;
    to_nlist.numneigh[ii] =
        detail::checked_count(from_nlist[ii].size(), "Neighbor count");
    to_nlist.firstneigh[ii] = from_nlist[ii].data();
  }
  to_nlist = InputNlist(to_nlist.inum, to_nlist.ilist, to_nlist.numneigh,
                        to_nlist.firstneigh);
}

namespace detail {

inline const char* status(DP_DeepBaseModel* model) {
  return DP_DeepBaseModelCheckOK(model);
}

inline const char* status(DP_DeepBaseModelDevi* models) {
  return DP_DeepBaseModelDeviCheckOK(models);
}

template <class Base, class Result>
Result query(Base* model, Result (*read)(Base*)) {
  const auto result = read(model);
  check_status(status(model));
  return result;
}

struct ParameterLayout {
  int frame = 0;
  int atom = 0;
  bool all_atoms = false;
  bool default_frame = false;
  bool spin = false;
  int condition = 0;

  ParameterLayout() = default;
  explicit ParameterLayout(DP_DeepBaseModel* model)
      : frame(query(model, DP_DeepBaseModelGetDimFParam)),
        atom(query(model, DP_DeepBaseModelGetDimAParam)),
        all_atoms(query(model, DP_DeepBaseModelIsAParamNAll)),
        default_frame(query(model, DP_DeepBaseModelHasDefaultFParam)) {}
  explicit ParameterLayout(DP_DeepBaseModelDevi* models)
      : frame(query(models, DP_DeepBaseModelDeviGetDimFParam)),
        atom(query(models, DP_DeepBaseModelDeviGetDimAParam)),
        all_atoms(query(models, DP_DeepBaseModelDeviIsAParamNAll)),
        default_frame(query(models, DP_DeepBaseModelDeviHasDefaultFParam)) {}
};

template <class T>
struct FrameParameters {
  std::vector<T> frame_storage, atom_storage, condition_storage;
  const T* frame;
  const T* atom;
  const T* condition;

  FrameParameters(const ParameterLayout& layout,
                  int frames,
                  size_t atoms,
                  int ghosts,
                  const std::vector<T>& fparam,
                  const std::vector<T>& aparam,
                  const std::vector<T>& charge_spin = {})
      : frame(frame_values("fparam",
                           fparam,
                           layout.frame,
                           frames,
                           layout.default_frame,
                           frame_storage)),
        atom(frame_values(
            "aparam",
            aparam,
            (layout.all_atoms ? atoms : atoms - ghosts) * layout.atom,
            frames,
            false,
            atom_storage)),
        condition(validate_charge_spin(
            charge_spin, layout.condition, frames, condition_storage)) {}
};

// An invalid vector cannot be presented as a complete array to the C API.
// Report a rejected partition before peers enter the model exchange.
extern "C" void deepmd_reject_domain(void* base,
                                     int ensemble,
                                     const DP_Nlist* list) noexcept;

// Both the typed compute handle and its borrowed base view belong to this
// state. Assignment through a base reference also transfers the input layout.
template <class Base>
class ModelParameters {
 private:
  Base* view_ = nullptr;

 protected:
  ParameterLayout layout;

  Base* base() const {
    if (!view_) {
      throw deepmd_exception("Initialize the model with a .pt2 file first.");
    }
    return view_;
  }

  template <class Handle>
  Handle* handle() const {
    base();
    if (layout.spin != is_spin<Handle>()) {
      throw deepmd_exception("The assigned model has a different type.");
    }
    return static_cast<Handle*>(owner_.get());
  }

  // Only the local preparation phase can reject the partition here.
  // The subsequent C call performs its own collective validation.
  template <class T, class Resize>
  FrameParameters<T> single_frame(const InputNlist* list,
                                  int nghost,
                                  size_t atoms,
                                  const std::vector<T>& coord,
                                  const std::vector<T>& box,
                                  const std::vector<T>& fparam,
                                  const std::vector<T>& aparam,
                                  const std::vector<T>& charge_spin,
                                  std::initializer_list<const void*> outputs,
                                  Resize resize,
                                  const std::vector<T>* spin = nullptr) const {
    try {
      single_frame_atoms(coord.size(), atoms, box.size(), nghost);
      if (spin) {
        checked_spin(*spin, coord.size());
      }
      check_outputs(outputs,
                    {&coord, &box, &fparam, &aparam, &charge_spin, spin});
      FrameParameters<T> params(layout, 1, atoms, nghost, fparam, aparam,
                                charge_spin);
      resize();
      return params;
    } catch (const std::exception&) {
      if (list) {
        deepmd_reject_domain(
            base(), std::is_same<Base, DP_DeepBaseModelDevi>::value, list->nl);
      }
      throw;
    }
  }

  bool initialized() const {
    if (view_) {
      std::cerr << "WARNING: The model is already initialized. "
                   "Ignoring this call to init.\n";
    }
    return view_ != nullptr;
  }

  template <class Handle>
  void adopt(Handle* raw,
             void (*destroy)(Handle*),
             const char* (*check)(Handle*),
             Base* (*view)(Handle*),
             int (*width)(Handle*)) {
    std::shared_ptr<Handle> next(raw, destroy);
    check_status(check(raw));
    Base* base_view = view(raw);
    ParameterLayout parameters(base_view);
    parameters.spin = is_spin<Handle>();
    parameters.condition = width(raw);
    check_status(check(raw));
    layout = parameters;
    view_ = base_view;
    owner_ = std::move(next);
  }

 private:
  template <class Handle>
  static constexpr bool is_spin() {
    return std::is_same<Handle, DP_DeepSpin>::value ||
           std::is_same<Handle, DP_DeepSpinModelDevi>::value;
  }

  std::shared_ptr<void> owner_;
};

inline std::vector<const char*> model_paths(
    const std::vector<std::string>& models,
    const std::vector<std::string>& contents) {
  if (std::any_of(contents.begin(), contents.end(),
                  [](const std::string& data) { return !data.empty(); })) {
    throw deepmd_exception(
        "Pass .pt2 paths and leave the file contents empty.");
  }
  std::vector<const char*> paths;
  paths.reserve(models.size());
  for (const auto& model : models) {
    paths.push_back(model.c_str());
  }
  return paths;
}

}  // namespace detail

/**
 * @brief Shared model metadata.
 *
 * For F standalone frames of N > 0 atoms, supply row-major coordinates
 * (F, N, 3) in angstroms, N common type indices and a cell (F, 9) with
 * lattice vectors as rows or an empty vector for nonperiodic systems.
 * Outputs are F double energies in eV, forces (F, N, 3) in eV per angstrom
 * and virials (F, 9) in eV. Scalar energy requires a single frame.
 *
 * Use dim_fparam() values per frame unless a default is available and
 * dim_aparam() per atom. Each parameter and charge_spin accepts one frame
 * for broadcast or the full batch. Omit charge_spin when dim_chg_spin()
 * is zero. The wrapper warns and ignores unsupported conditions. An empty
 * vector selects the current condition, initially the archive default if
 * present. Without a default, supply the condition or use set_charge_spin().
 * A two-value row gives charge in elementary units then spin multiplicity.
 * For a model restricted to one condition per call, use set_charge_spin()
 * to change it. Explicit rows must then match the current condition.
 * @see AtomicOutputs for per-atom fields and external lists.
 **/
class DeepBaseModel : protected detail::ModelParameters<DP_DeepBaseModel> {
 public:
  DeepBaseModel() = default;
  virtual ~DeepBaseModel() = default;

  /// Cutoff radius in angstroms.
  double cutoff() const {
    return detail::query(base(), DP_DeepBaseModelGetCutoff);
  }
  /// Number of atom types.
  int numb_types() const {
    return detail::query(base(), DP_DeepBaseModelGetNumbTypes);
  }
  /// Number of magnetic atom types.
  int numb_types_spin() const {
    return detail::query(base(), DP_DeepBaseModelGetNumbTypesSpin);
  }
  /// Space-separated type names in model order.
  void get_type_map(std::string& type_map) {
    const detail::String names(DP_DeepBaseModelGetTypeMap(base()),
                               DP_DeleteChar);
    if (!names) {
      detail::check_status(DP_DeepBaseModelCheckOK(base()));
    }
    type_map.assign(names.get());
  }

  /** Method citation keys in archive order, empty when unspecified. */
  std::vector<std::string> get_citation_keys() const {
    std::vector<std::string> keys;
    while (const char* key =
               DP_DeepBaseModelGetCitationKey(base(), keys.size())) {
      keys.emplace_back(key);
    }
    detail::check_status(DP_DeepBaseModelCheckOK(base()));
    return keys;
  }

  void print_summary(const std::string& pre) const {
    DP_PrintSummary(pre.c_str());
  }
  /// Number of charge and spin values per frame, or zero if unconditioned.
  int dim_chg_spin() const {
    base();
    return layout.condition;
  }

  /// Number of parameter values per frame.
  int dim_fparam() const {
    base();
    return layout.frame;
  }
  /// Number of parameter values per atom.
  int dim_aparam() const {
    base();
    return layout.atom;
  }
  /// Return true if the model provides default frame parameters.
  bool has_default_fparam() const {
    base();
    return layout.default_frame;
  }

  /// Install the condition before this query. A per-call condition does not
  /// change the result. If required, set the global count on every rank.
  bool requires_global_natoms() const {
    return detail::query(base(), DP_DeepBaseModelRequiresGlobalNatoms);
  }

  /// Set the global number of physical model atoms. A nonpositive value
  /// restores per-frame normalization.
  void set_global_natoms(int64_t count) {
    DP_DeepBaseModelSetGlobalNatoms(base(), count);
    detail::check_status(DP_DeepBaseModelCheckOK(base()));
  }
};

/**
 * @brief Deep Potential.
 *
 * With an external neighbor list, supply exactly one frame. For standalone
 * batches, use an energy vector with one value per frame.
 **/
class DeepPot : public DeepBaseModel {
 public:
  DeepPot() = default;
  DeepPot(const std::string& model,
          const int& gpu_rank = 0,
          const std::string& file_content = "") {
    init(model, gpu_rank, file_content);
  }
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "") {
    if (initialized()) {
      return;
    }
    const int size = detail::checked_count(file_content.size(), "File size");
    adopt(DP_NewDeepPotWithParam2(model.c_str(), gpu_rank, file_content.c_str(),
                                  size),
          DP_DeleteDeepPot, DP_DeepPotCheckOK, DP_DeepPotGetBase,
          DP_DeepPotGetDimChgSpin);
  }

  /// Set the current condition used when charge_spin is omitted.
  void set_charge_spin(const std::vector<double>& charge_spin) {
    auto* dp = handle<DP_DeepPot>();
    const int width =
        detail::checked_count(charge_spin.size(), "Condition size");
    DP_DeepPotSetChargeSpin(dp, charge_spin.data(), width);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }

  /// See DP_DeepPotComputeEdgesGPU for array shapes and communication.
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
                         const InputNlist* comm_nlist = nullptr) {
    auto* dp = handle<DP_DeepPot>();
    DP_DeepPotComputeEdgesGPU(dp, d_atom_energy, d_force, d_atom_virial,
                              d_coord, d_atype, d_edge_index, d_edge_vec, nloc,
                              nedge, fparam.empty() ? nullptr : fparam.data(),
                              static_cast<int64_t>(fparam.size()),
                              aparam.empty() ? nullptr : aparam.data(),
                              static_cast<int64_t>(aparam.size()), nall_nodes,
                              comm_nlist != nullptr ? comm_nlist->nl : nullptr);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }

  /// See DP_DeepPotComputeEdgesGPUFloat32 for array shapes and communication.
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
                         const InputNlist* comm_nlist = nullptr) {
    auto* dp = handle<DP_DeepPot>();
    DP_DeepPotComputeEdgesGPUFloat32(
        dp, d_atom_energy, d_force, d_atom_virial, d_coord, d_atype,
        d_edge_index, d_edge_vec, nloc, nedge,
        fparam.empty() ? nullptr : fparam.data(),
        static_cast<int64_t>(fparam.size()),
        aparam.empty() ? nullptr : aparam.data(),
        static_cast<int64_t>(aparam.size()), nall_nodes,
        comm_nlist != nullptr ? comm_nlist->nl : nullptr);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }

  /// Evaluate a compact graph with optional engine callbacks.
  /// @see DP_DPA4ComputeCanonicalGraphGPUStep
  /// @see DP_DPA4ComputeCanonicalGraphGPU2 for the long-range inputs.
  /// @see canonical_graph.h for array layout, ownership and stream order.
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const int64_t* d_destination_row_ptr,
                                   const int64_t* d_source_row_ptr,
                                   const int64_t* d_source_order,
                                   const double* d_coord,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const double* box,
                                   const int64_t nloc,
                                   const int64_t nall_nodes,
                                   const int64_t edge_storage,
                                   void* stream = nullptr,
                                   const DP_CanonicalStep* step = nullptr) {
    auto* dp = handle<DP_DeepPot>();
    DP_DPA4ComputeCanonicalGraphGPUStep(
        dp, d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
        index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
        d_source_order, d_coord, world, halo, box, nloc, nall_nodes,
        edge_storage, stream, step);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }

  /// Return true if calls without atomic virials still need the source CSR.
  bool canonical_graph_requires_source_csr() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotCanonicalGraphRequiresSourceCSR(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  /// Return true if halo nodes require a feature exchange.
  bool canonical_graph_requires_halo() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotCanonicalGraphRequiresHalo(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  /// Canonical subdivision plan, with zero hops when unavailable.
  DP_CanonicalSlab canonical_slab() const {
    auto* dp = handle<DP_DeepPot>();
    const auto slab = DP_DeepPotGetCanonicalSlab(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return slab;
  }

  /// A long-range module requires a complete system.
  bool has_long_range() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotHasLongRange(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  /// Use host inference if false. Otherwise use compute_canonical_graph_gpu
  /// for canonical graphs or choose the compute_edges_gpu overload with
  /// uses_fp32_edge_vectors().
  bool supports_device_edge_inference() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotSupportsDeviceEdgeInference(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  /// Return true if the compiled model receives frame parameters in FP32.
  /// Models without frame parameters return false.
  bool uses_fp32_fparam() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotUsesFP32FParam(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  /// Return true if ordinary GPU edge vectors must use FP32.
  bool uses_fp32_edge_vectors() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotUsesFP32EdgeVectors(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  /// Return true if the GPU path requires a compact canonical graph.
  bool uses_canonical_graph_inference() const {
    auto* dp = handle<DP_DeepPot>();
    const bool result = DP_DeepPotUsesCanonicalGraphInference(dp);
    detail::check_status(DP_DeepPotCheckOK(dp));
    return result;
  }

  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, virial, {nullptr, nullptr}, coord, atype, box, fparam,
            aparam, charge_spin);
  }
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
            box, fparam, aparam, charge_spin);
  }

  /// Select the atomic energy and virial fields independently.
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const deepmd::AtomicOutputs<VALUETYPE>& atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    auto* dp = handle<DP_DeepPot>();
    const size_t natoms = atype.size();
    const int nframes = detail::frame_count(coord.size(), natoms, box.size());
    const detail::FrameParameters<VALUETYPE> params(
        layout, nframes, natoms, 0, fparam, aparam, charge_spin);
    detail::check_outputs(
        {&ener, &force, &virial, atomic.energy, atomic.virial},
        {&coord, &box, &fparam, &aparam, &charge_spin});
    detail::EnergyOutputs<VALUETYPE> out;
    out.resize(nframes, natoms, ener, force, virial, atomic);
    detail::EnergyAPI<VALUETYPE>::potential(
        dp, nframes, natoms, coord.data(), atype.data(),
        box.empty() ? nullptr : box.data(), params.frame, params.atom,
        params.condition, out.energy, out.force, out.virial, out.atomic_energy,
        out.atomic_virial);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }

  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, virial, {nullptr, nullptr}, coord, atype, box, nghost,
            lmp_list, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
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
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
            box, nghost, lmp_list, ago, fparam, aparam, charge_spin);
  }

  /// Select the atomic energy and virial fields independently.
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               const deepmd::AtomicOutputs<VALUETYPE>& atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    auto* dp = handle<DP_DeepPot>();
    constexpr int nframes = 1;
    const auto natoms = atype.size();
    detail::EnergyOutputs<VALUETYPE> out;
    const auto params = single_frame(
        &lmp_list, nghost, natoms, coord, box, fparam, aparam, charge_spin,
        {&ener, &force, &virial, atomic.energy, atomic.virial},
        [&] { out.resize(nframes, natoms, ener, force, virial, atomic); });
    detail::EnergyAPI<VALUETYPE>::potential_list(
        dp, nframes, natoms, coord.data(), atype.data(),
        box.empty() ? nullptr : box.data(), nghost, lmp_list.nl, ago,
        params.frame, params.atom, params.condition, out.energy, out.force,
        out.virial, out.atomic_energy, out.atomic_virial);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }
  /// Supply N types per frame, with the same N in each frame. Each call
  /// uses the current condition. For distinct conditions group frames and
  /// call set_charge_spin before each group.
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_mixed_type(ENERGYVTYPE& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {}) {
    compute_mixed_type(ener, force, virial, {nullptr, nullptr}, nframes, coord,
                       atype, box, fparam, aparam);
  }
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_mixed_type(ENERGYVTYPE& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          std::vector<VALUETYPE>& atom_energy,
                          std::vector<VALUETYPE>& atom_virial,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {}) {
    compute_mixed_type(ener, force, virial, {&atom_energy, &atom_virial},
                       nframes, coord, atype, box, fparam, aparam);
  }

  /// Select the atomic energy and virial fields independently.
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_mixed_type(ENERGYVTYPE& ener,
                          std::vector<VALUETYPE>& force,
                          std::vector<VALUETYPE>& virial,
                          const deepmd::AtomicOutputs<VALUETYPE>& atomic,
                          const int& nframes,
                          const std::vector<VALUETYPE>& coord,
                          const std::vector<int>& atype,
                          const std::vector<VALUETYPE>& box,
                          const std::vector<VALUETYPE>& fparam = {},
                          const std::vector<VALUETYPE>& aparam = {}) {
    auto* dp = handle<DP_DeepPot>();
    const size_t natoms = detail::mixed_type_atoms(nframes, coord.size(),
                                                   atype.size(), box.size());
    const detail::FrameParameters<VALUETYPE> params(layout, nframes, natoms, 0,
                                                    fparam, aparam);
    detail::check_outputs(
        {&ener, &force, &virial, atomic.energy, atomic.virial},
        {&coord, &box, &fparam, &aparam});
    detail::EnergyOutputs<VALUETYPE> out;
    out.resize(nframes, natoms, ener, force, virial, atomic);
    detail::EnergyAPI<VALUETYPE>::mixed(
        dp, nframes, natoms, coord.data(), atype.data(),
        box.empty() ? nullptr : box.data(), params.frame, params.atom,
        out.energy, out.force, out.virial, out.atomic_energy,
        out.atomic_virial);
    detail::check_status(DP_DeepPotCheckOK(dp));
  }
};

/**
 * @brief Evaluate atomic moments with the same layouts as DeepBaseModel.
 * Supply spin (F, N, 3) in Bohr magnetons, with zeros for nonmagnetic
 * sites. Magnetic forces have the same shape in eV per Bohr magneton.
 *
 * With an external neighbor list, supply exactly one frame. For standalone
 * batches, use an energy vector with one value per frame.
 **/
class DeepSpin : public DeepBaseModel {
 public:
  DeepSpin() = default;
  DeepSpin(const std::string& model,
           const int& gpu_rank = 0,
           const std::string& file_content = "") {
    init(model, gpu_rank, file_content);
  }
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "") {
    if (initialized()) {
      return;
    }
    const int size = detail::checked_count(file_content.size(), "File size");
    adopt(DP_NewDeepSpinWithParam2(model.c_str(), gpu_rank,
                                   file_content.c_str(), size),
          DP_DeleteDeepSpin, DP_DeepSpinCheckOK, DP_DeepSpinGetBase,
          DP_DeepSpinGetDimChgSpin);
  }

  /** Return magnetic-type flags in model type order, or an empty vector
   * when the backend supplies no magnetic-type metadata. */
  std::vector<bool> get_use_spin() const {
    auto* dp = handle<DP_DeepSpin>();
    const int count = numb_types();
    std::vector<int> flags(count);
    const int n = DP_DeepSpinGetUseSpin(dp, flags.data(), count);
    detail::check_status(DP_DeepSpinCheckOK(dp));
    return std::vector<bool>(flags.begin(), flags.begin() + n);
  }

  /// Set the current condition used when charge_spin is omitted.
  void set_charge_spin(const std::vector<double>& charge_spin) {
    auto* dp = handle<DP_DeepSpin>();
    const int width =
        detail::checked_count(charge_spin.size(), "Condition size");
    DP_DeepSpinSetChargeSpin(dp, charge_spin.data(), width);
    detail::check_status(DP_DeepSpinCheckOK(dp));
  }

  /// Evaluate a compact graph with optional engine callbacks.
  /// @see DP_DPA4SpinComputeCanonicalGraphGPUStep
  /// @see DP_DPA4SpinComputeCanonicalGraphGPU2 for the moment inputs.
  /// @see canonical_graph.h for array layout, ownership and stream order.
  void compute_canonical_graph_gpu(double* d_atom_energy,
                                   double* d_force,
                                   double* d_force_mag,
                                   double* d_virial,
                                   double* d_atom_virial,
                                   const int64_t* d_atype,
                                   const void* d_source,
                                   DP_CanonicalIndexWidth index_width,
                                   const float* d_edge_vec,
                                   const int64_t* d_destination_row_ptr,
                                   const int64_t* d_source_row_ptr,
                                   const int64_t* d_source_order,
                                   const float* d_spin,
                                   void* world,
                                   const DP_HaloExchange* halo,
                                   const int64_t nloc,
                                   const int64_t nall_nodes,
                                   const int64_t edge_storage,
                                   void* stream = nullptr,
                                   const DP_CanonicalStep* step = nullptr) {
    auto* dp = handle<DP_DeepSpin>();
    DP_DPA4SpinComputeCanonicalGraphGPUStep(
        dp, d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial,
        d_atype, d_source, index_width, d_edge_vec, d_destination_row_ptr,
        d_source_row_ptr, d_source_order, d_spin, world, halo, nloc, nall_nodes,
        edge_storage, stream, step);
    detail::check_status(DP_DeepSpinCheckOK(dp));
  }

  /// Return true if the GPU path requires a compact canonical graph.
  bool uses_canonical_graph_inference() const {
    auto* dp = handle<DP_DeepSpin>();
    const bool result = DP_DeepSpinUsesCanonicalGraphInference(dp);
    detail::check_status(DP_DeepSpinCheckOK(dp));
    return result;
  }

  /// Return true if calls without atomic virials still need the source CSR.
  bool canonical_graph_requires_source_csr() const {
    auto* dp = handle<DP_DeepSpin>();
    const bool result = DP_DeepSpinCanonicalGraphRequiresSourceCSR(dp);
    detail::check_status(DP_DeepSpinCheckOK(dp));
    return result;
  }

  /// Return true if halo nodes require a feature exchange.
  bool canonical_graph_requires_halo() const {
    auto* dp = handle<DP_DeepSpin>();
    const bool result = DP_DeepSpinCanonicalGraphRequiresHalo(dp);
    detail::check_status(DP_DeepSpinCheckOK(dp));
    return result;
  }

  /// Return true if the model takes moments directly as physical inputs.
  bool uses_native_spin_scheme() const {
    auto* dp = handle<DP_DeepSpin>();
    const bool result = DP_DeepSpinUsesNativeSpinScheme(dp);
    detail::check_status(DP_DeepSpinCheckOK(dp));
    return result;
  }

  /** Per-type virtual displacement multipliers, empty for native spin. */
  std::vector<double> virtual_scale() const {
    auto* dp = handle<DP_DeepSpin>();
    const double* values = DP_DeepSpinGetVirtualScale(dp);
    detail::check_status(DP_DeepSpinCheckOK(dp));
    if (!values) {
      return {};
    }
    return {values, values + numb_types()};
  }

  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
            atype, box, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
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
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {&atom_energy, &atom_virial}, coord,
            spin, atype, box, fparam, aparam, charge_spin);
  }

  /// Select the atomic energy and virial fields independently.
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const deepmd::AtomicOutputs<VALUETYPE>& atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    auto* dp = handle<DP_DeepSpin>();
    const size_t natoms = atype.size();
    const int nframes = detail::frame_count(coord.size(), natoms, box.size());
    const auto* moments = detail::checked_spin(spin, coord.size());
    const detail::FrameParameters<VALUETYPE> params(
        layout, nframes, natoms, 0, fparam, aparam, charge_spin);
    detail::check_outputs(
        {&ener, &force, &virial, &force_mag, atomic.energy, atomic.virial},
        {&coord, &box, &fparam, &aparam, &charge_spin, &spin});
    detail::EnergyOutputs<VALUETYPE> out;
    out.resize(nframes, natoms, ener, force, virial, atomic, &force_mag);
    detail::EnergyAPI<VALUETYPE>::spin(
        dp, nframes, natoms, coord.data(), moments, atype.data(),
        box.empty() ? nullptr : box.data(), params.frame, params.atom,
        params.condition, out.energy, out.force, out.magnetic, out.virial,
        out.atomic_energy, out.atomic_virial);
    detail::check_status(DP_DeepSpinCheckOK(dp));
  }

  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
            atype, box, nghost, lmp_list, ago, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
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
               const std::vector<VALUETYPE>& charge_spin = {}) {
    compute(ener, force, force_mag, virial, {&atom_energy, &atom_virial}, coord,
            spin, atype, box, nghost, lmp_list, ago, fparam, aparam,
            charge_spin);
  }

  /// Select the atomic energy and virial fields independently.
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               const deepmd::AtomicOutputs<VALUETYPE>& atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    auto* dp = handle<DP_DeepSpin>();
    constexpr int nframes = 1;
    const auto natoms = atype.size();
    detail::EnergyOutputs<VALUETYPE> out;
    const auto params = single_frame(
        &lmp_list, nghost, natoms, coord, box, fparam, aparam, charge_spin,
        {&ener, &force, &virial, &force_mag, atomic.energy, atomic.virial},
        [&] {
          out.resize(nframes, natoms, ener, force, virial, atomic, &force_mag);
        },
        &spin);
    detail::EnergyAPI<VALUETYPE>::spin_list(
        dp, nframes, natoms, coord.data(), spin.data(), atype.data(),
        box.empty() ? nullptr : box.data(), nghost, lmp_list.nl, ago,
        params.frame, params.atom, params.condition, out.energy, out.force,
        out.magnetic, out.virial, out.atomic_energy, out.atomic_virial);
    detail::check_status(DP_DeepSpinCheckOK(dp));
  }
};

/**
 * @brief Evaluate one frame with every model in path order.
 *
 * Provide 3N coordinates and either zero or nine cell values. Each member
 * returns an energy, 3N force components and nine virial components, with
 * optional per-atom fields. Ensembles return atomic energies and atomic
 * virials together. Use the C API to request these fields independently.
 * Each type index used in the input must name the same element in every
 * member. The first member supplies type and parameter metadata. Explicit
 * parameters must match every member's width and ghost layout. Each member
 * using a default must supply its own.
 *
 * For distributed evaluations requiring global normalization, evaluate each
 * model individually and set its global count of mapped physical atoms.
 * @see DeepBaseModel
 * @see AtomicOutputs
 **/
class DeepBaseModelDevi
    : protected detail::ModelParameters<DP_DeepBaseModelDevi> {
 public:
  DeepBaseModelDevi() = default;
  virtual ~DeepBaseModelDevi() = default;

  /// Largest member cutoff in angstroms.
  double cutoff() const {
    return detail::query(base(), DP_DeepBaseModelDeviGetCutoff);
  }
  /// Number of atom types.
  int numb_types() const {
    return detail::query(base(), DP_DeepBaseModelDeviGetNumbTypes);
  }
  /// Number of magnetic atom types.
  int numb_types_spin() const {
    return detail::query(base(), DP_DeepBaseModelDeviGetNumbTypesSpin);
  }
  /// Condition width of the first member. Omit charge_spin if any member
  /// is unconditioned.
  int dim_chg_spin() const {
    base();
    return layout.condition;
  }

  /// Number of parameter values per frame.
  int dim_fparam() const {
    base();
    return layout.frame;
  }
  /// Number of parameter values per atom.
  int dim_aparam() const {
    base();
    return layout.atom;
  }
  /// Return true if the first member supplies default frame parameters.
  bool has_default_fparam() const {
    base();
    return layout.default_frame;
  }

  /// Average the model rows component by component.
  template <typename VALUETYPE>
  void compute_avg(std::vector<VALUETYPE>& avg,
                   const std::vector<std::vector<VALUETYPE>>& xx) {
    deepmd::detail::ensemble_mean<deepmd_exception>(avg, xx, numb_models);
  }
  /// One RMS Euclidean distance from the mean per group of stride components.
  template <typename VALUETYPE>
  void compute_std(std::vector<VALUETYPE>& std,
                   const std::vector<VALUETYPE>& avg,
                   const std::vector<std::vector<VALUETYPE>>& xx,
                   const int& stride) {
    deepmd::detail::ensemble_deviation<deepmd_exception>(std, avg, xx,
                                                         numb_models, stride);
  }
  /// Divide deviations in place by the corresponding group mean norm plus eps.
  template <typename VALUETYPE>
  void compute_relative_std(std::vector<VALUETYPE>& std,
                            const std::vector<VALUETYPE>& avg,
                            const VALUETYPE eps,
                            const int& stride) {
    deepmd::detail::relative_deviation<deepmd_exception>(std, avg, eps, stride);
  }
  /// One deviation per three-component force.
  template <typename VALUETYPE>
  void compute_std_f(std::vector<VALUETYPE>& std,
                     const std::vector<VALUETYPE>& avg,
                     const std::vector<std::vector<VALUETYPE>>& xx) {
    compute_std(std, avg, xx, 3);
  }
  /// Normalize force deviations in place by the mean force norm plus eps.
  template <typename VALUETYPE>
  void compute_relative_std_f(std::vector<VALUETYPE>& std,
                              const std::vector<VALUETYPE>& avg,
                              const VALUETYPE eps) {
    compute_relative_std(std, avg, eps, 3);
  }

 protected:
  int numb_models = 0;
};

/**
 * @brief Evaluate one frame with each potential in model order.
 * With an external list and an empty cell, use long-range interactions
 * in every member or in none. See DeepBaseModelDevi and AtomicOutputs.
 **/
class DeepPotModelDevi : public DeepBaseModelDevi {
 public:
  DeepPotModelDevi() = default;
  DeepPotModelDevi(const std::vector<std::string>& models) { init(models); }
  void init(const std::vector<std::string>& models,
            const int& gpu_rank = 0,
            const std::vector<std::string>& file_content =
                std::vector<std::string>()) {
    if (initialized()) {
      return;
    }
    auto paths = detail::model_paths(models, file_content);
    const int count = detail::checked_count(paths.size(), "Model count");
    adopt(DP_NewDeepPotModelDeviWithParam(paths.data(), count, gpu_rank,
                                          nullptr, 0, nullptr),
          DP_DeleteDeepPotModelDevi, DP_DeepPotModelDeviCheckOK,
          DP_DeepPotModelDeviGetBase, DP_DeepPotModelDeviGetDimChgSpin);
    numb_models = count;
  }

  /// Return true if any member includes a long-range module.
  bool has_long_range() const {
    auto* dp = handle<DP_DeepPotModelDevi>();
    const bool result = DP_DeepPotModelDeviHasLongRange(dp);
    detail::check_status(DP_DeepPotModelDeviCheckOK(dp));
    return result;
  }

  /// Set the current condition used when charge_spin is omitted.
  void set_charge_spin(const std::vector<double>& charge_spin) {
    auto* dp = handle<DP_DeepPotModelDevi>();
    const int width =
        detail::checked_count(charge_spin.size(), "Condition size");
    DP_DeepPotModelDeviSetChargeSpin(dp, charge_spin.data(), width);
    detail::check_status(DP_DeepPotModelDeviCheckOK(dp));
  }

  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, virial, {nullptr, nullptr}, coord, atype, box, 0,
             nullptr, 0, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& virial,
               std::vector<std::vector<VALUETYPE>>& atom_energy,
               std::vector<std::vector<VALUETYPE>>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
             box, 0, nullptr, 0, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, virial, {nullptr, nullptr}, coord, atype, box, nghost,
             &lmp_list, ago, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& virial,
               std::vector<std::vector<VALUETYPE>>& atom_energy,
               std::vector<std::vector<VALUETYPE>>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, virial, {&atom_energy, &atom_virial}, coord, atype,
             box, nghost, &lmp_list, ago, fparam, aparam, charge_spin);
  }

 private:
  template <class T>
  void evaluate(std::vector<double>& energy,
                std::vector<std::vector<T>>& force,
                std::vector<std::vector<T>>& virial,
                AtomicOutputs<std::vector<T>> atomic,
                const std::vector<T>& coord,
                const std::vector<int>& types,
                const std::vector<T>& box,
                int nghost,
                const InputNlist* list,
                int ago,
                const std::vector<T>& fparam,
                const std::vector<T>& aparam,
                const std::vector<T>& charge_spin) {
    auto* dp = handle<DP_DeepPotModelDevi>();
    const auto atoms = types.size();
    detail::EnsembleOutputs<T> result;
    const auto params = single_frame(
        list, nghost, atoms, coord, box, fparam, aparam, charge_spin,
        {&energy, &force, &virial, atomic.energy, atomic.virial},
        [&] { result.resize(numb_models, atoms, atomic, false); });
    const auto* cell = box.empty() ? nullptr : box.data();
    const auto& out = result.buffers;
    if (list) {
      detail::EnergyAPI<T>::potentials_list(
          dp, 1, atoms, coord.data(), types.data(), cell, nghost, list->nl, ago,
          params.frame, params.atom, params.condition, out.energy, out.force,
          out.virial, out.atomic_energy, out.atomic_virial);
    } else {
      detail::EnergyAPI<T>::potentials(
          dp, 1, atoms, coord.data(), types.data(), cell, params.frame,
          params.atom, params.condition, out.energy, out.force, out.virial,
          out.atomic_energy, out.atomic_virial);
    }
    detail::check_status(DP_DeepPotModelDeviCheckOK(dp));
    result.write(energy, force, virial, atomic);
  }
};

/**
 * @brief Evaluate one frame with each spin model in model order.
 * Each model returns an additional 3N magnetic force components.
 * See DeepSpin, DeepBaseModelDevi and AtomicOutputs.
 **/
class DeepSpinModelDevi : public DeepBaseModelDevi {
 public:
  DeepSpinModelDevi() = default;
  DeepSpinModelDevi(const std::vector<std::string>& models) { init(models); }
  void init(const std::vector<std::string>& models,
            const int& gpu_rank = 0,
            const std::vector<std::string>& file_content =
                std::vector<std::string>()) {
    if (initialized()) {
      return;
    }
    auto paths = detail::model_paths(models, file_content);
    const int count = detail::checked_count(paths.size(), "Model count");
    adopt(DP_NewDeepSpinModelDeviWithParam(paths.data(), count, gpu_rank,
                                           nullptr, 0, nullptr),
          DP_DeleteDeepSpinModelDevi, DP_DeepSpinModelDeviCheckOK,
          DP_DeepSpinModelDeviGetBase, DP_DeepSpinModelDeviGetDimChgSpin);
    numb_models = count;
  }

  /// Set the current condition used when charge_spin is omitted.
  void set_charge_spin(const std::vector<double>& charge_spin) {
    auto* dp = handle<DP_DeepSpinModelDevi>();
    const int width =
        detail::checked_count(charge_spin.size(), "Condition size");
    DP_DeepSpinModelDeviSetChargeSpin(dp, charge_spin.data(), width);
    detail::check_status(DP_DeepSpinModelDeviCheckOK(dp));
  }

  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& force_mag,
               std::vector<std::vector<VALUETYPE>>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
             atype, box, 0, nullptr, 0, fparam, aparam, charge_spin);
  }
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& force_mag,
               std::vector<std::vector<VALUETYPE>>& virial,
               std::vector<std::vector<VALUETYPE>>& atom_energy,
               std::vector<std::vector<VALUETYPE>>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, force_mag, virial, {&atom_energy, &atom_virial},
             coord, spin, atype, box, 0, nullptr, 0, fparam, aparam,
             charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& force_mag,
               std::vector<std::vector<VALUETYPE>>& virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, force_mag, virial, {nullptr, nullptr}, coord, spin,
             atype, box, nghost, &lmp_list, ago, fparam, aparam, charge_spin);
  }

  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<std::vector<VALUETYPE>>& force,
               std::vector<std::vector<VALUETYPE>>& force_mag,
               std::vector<std::vector<VALUETYPE>>& virial,
               std::vector<std::vector<VALUETYPE>>& atom_energy,
               std::vector<std::vector<VALUETYPE>>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam = {},
               const std::vector<VALUETYPE>& aparam = {},
               const std::vector<VALUETYPE>& charge_spin = {}) {
    evaluate(ener, force, force_mag, virial, {&atom_energy, &atom_virial},
             coord, spin, atype, box, nghost, &lmp_list, ago, fparam, aparam,
             charge_spin);
  }

 private:
  template <class T>
  void evaluate(std::vector<double>& energy,
                std::vector<std::vector<T>>& force,
                std::vector<std::vector<T>>& magnetic,
                std::vector<std::vector<T>>& virial,
                AtomicOutputs<std::vector<T>> atomic,
                const std::vector<T>& coord,
                const std::vector<T>& spin,
                const std::vector<int>& types,
                const std::vector<T>& box,
                int nghost,
                const InputNlist* list,
                int ago,
                const std::vector<T>& fparam,
                const std::vector<T>& aparam,
                const std::vector<T>& charge_spin) {
    auto* dp = handle<DP_DeepSpinModelDevi>();
    const auto atoms = types.size();
    detail::EnsembleOutputs<T> result;
    const auto params = single_frame(
        list, nghost, atoms, coord, box, fparam, aparam, charge_spin,
        {&energy, &force, &virial, &magnetic, atomic.energy, atomic.virial},
        [&] { result.resize(numb_models, atoms, atomic, true); }, &spin);
    const auto* cell = box.empty() ? nullptr : box.data();
    const auto& out = result.buffers;
    if (list) {
      detail::EnergyAPI<T>::spins_list(
          dp, 1, atoms, coord.data(), spin.data(), types.data(), cell, nghost,
          list->nl, ago, params.frame, params.atom, params.condition,
          out.energy, out.force, out.magnetic, out.virial, out.atomic_energy,
          out.atomic_virial);
    } else {
      detail::EnergyAPI<T>::spins(
          dp, 1, atoms, coord.data(), spin.data(), types.data(), cell,
          params.frame, params.atom, params.condition, out.energy, out.force,
          out.magnetic, out.virial, out.atomic_energy, out.atomic_virial);
    }
    detail::check_status(DP_DeepSpinModelDeviCheckOK(dp));
    result.write(energy, force, virial, atomic, &magnetic);
  }
};

namespace detail {
template <typename T>
struct TensorAPI;

template <>
struct TensorAPI<double> {
  static constexpr auto frame = DP_DeepTensorCompute;
  static constexpr auto external = DP_DeepTensorComputeNList;
  void operator()(double* values) const { DP_DeleteDouble(values); }
};

template <>
struct TensorAPI<float> {
  static constexpr auto frame = DP_DeepTensorComputef;
  static constexpr auto external = DP_DeepTensorComputeNListf;
  void operator()(float* values) const { DP_DeleteFloat(values); }
};
}  // namespace detail

/// Single-frame dipole and polarizability inference through the C API.
/// Call init before use. Repeated initialization throws deepmd_exception.
/// See DP_DeepTensorComputeTensor for external-list restrictions.
class DeepTensor
    : public deepmd::detail::TensorCompute<DeepTensor, InputNlist> {
 public:
  DeepTensor() = default;
  explicit DeepTensor(const std::string& model, int gpu_rank = 0) {
    init(model, gpu_rank);
  }

  void init(const std::string& model, int gpu_rank = 0) {
    if (handle_) {
      throw deepmd_exception("DeepTensor is already initialized.");
    }
    Handle next(DP_NewDeepTensorWithParam(model.c_str(), gpu_rank, nullptr),
                DP_DeleteDeepTensor);
    detail::check_status(DP_DeepTensorCheckOK(next.get()));
    handle_ = std::move(next);
  }

  /// Cutoff radius in angstroms.
  double cutoff() const { return DP_DeepTensorGetCutoff(handle()); }
  /// Number of atom types.
  int numb_types() const { return DP_DeepTensorGetNumbTypes(handle()); }
  int output_dim() const { return DP_DeepTensorGetOutputDim(handle()); }

  std::vector<int> sel_types() const {
    const auto* types = DP_DeepTensorGetSelTypes(handle());
    const auto count = DP_DeepTensorGetNumbSelTypes(handle());
    return std::vector<int>(types, types + count);
  }

  /// Space-separated type names in model order.
  void get_type_map(std::string& type_map) const {
    const detail::String names(DP_DeepTensorGetTypeMap(handle()),
                               DP_DeleteChar);
    if (!names) {
      detail::check_status(DP_DeepTensorCheckOK(handle()));
    }
    type_map.assign(names.get());
  }

  void print_summary(const std::string& prefix) const {
    DP_PrintSummary(prefix.c_str());
  }

 private:
  friend class deepmd::detail::TensorCompute<DeepTensor, InputNlist>;
  using Handle = std::unique_ptr<DP_DeepTensor, decltype(&DP_DeleteDeepTensor)>;
  Handle handle_{nullptr, DP_DeleteDeepTensor};

  DP_DeepTensor* handle() const {
    if (!handle_) {
      throw deepmd_exception("Initialize DeepTensor with a .pt2 model first.");
    }
    return handle_.get();
  }

  template <typename T>
  void evaluate_frame(deepmd::detail::TensorOutputs<T> out,
                      const std::vector<T>& coord,
                      const std::vector<int>& atype,
                      const std::vector<T>& box,
                      int nghost,
                      const InputNlist* list) {
    using API = detail::TensorAPI<T>;
    const auto count = detail::single_frame_atoms(coord.size(), atype.size(),
                                                  box.size(), nghost);
    T empty;
    detail::check_outputs(
        {out.global, out.force, out.virial, out.atomic, out.atom_virial},
        {&coord, &box});
    const auto width = static_cast<size_t>(output_dim());
    T* global = detail::output_buffer(out.global, width, empty);
    T* force = detail::output_buffer(out.force, count * width * 3, empty);
    T* virial = detail::output_buffer(out.virial, width * 9, empty);
    T* atom_virial =
        detail::output_buffer(out.atom_virial, count * width * 9, empty);
    T* atomic = nullptr;
    int size = 0;
    const auto* cell = box.empty() ? nullptr : box.data();
    if (list) {
      API::external(handle(), count, coord.data(), atype.data(), cell, nghost,
                    list->nl, global, force, virial,
                    out.atomic ? &atomic : nullptr, atom_virial, &size);
    } else {
      API::frame(handle(), count, coord.data(), atype.data(), cell, global,
                 force, virial, out.atomic ? &atomic : nullptr, atom_virial,
                 &size);
    }
    std::unique_ptr<T[], API> storage(atomic);
    detail::check_status(DP_DeepTensorCheckOK(handle()));
    if (out.atomic) {
      out.atomic->assign(atomic, atomic + size);
    }
  }
};

/// Read the file as bytes, including embedded nulls.
void inline read_file_to_string(std::string model, std::string& file_content) {
  int size;
  const detail::String content(DP_ReadFileToChar2(model.c_str(), &size),
                               DP_DeleteChar);
  if (!content) {
    throw deepmd_exception("No file contents or diagnostic were returned.");
  }
  if (size < 0) {
    throw deepmd_exception(std::string(content.get(), -size));
  }
  file_content.assign(content.get(), size);
}

/// Map each input atom to its selected index or -1. bkw_map maps all selected
/// atoms, including nghost_real ghosts, back to their original indices.
/// The coordinate argument is unused.
template <typename VALUETYPE>
void select_by_type(std::vector<int>& fwd_map,
                    std::vector<int>& bkw_map,
                    int& nghost_real,
                    const std::vector<VALUETYPE>&,
                    const std::vector<int>& datype_,
                    const int& nghost,
                    const std::vector<int>& sel_type_) {
  const int natoms = detail::checked_count(datype_.size(), "Atom count");
  const int nsel_type = detail::checked_count(sel_type_.size(), "Type count");
  if (nghost < 0 || nghost > natoms) {
    throw deepmd_exception("Expected 0 <= nghost <= natoms.");
  }
  fwd_map.resize(natoms);
  bkw_map.resize(natoms);
  int nreal;
  DP_SelectByType(natoms, datype_.data(), nghost, nsel_type, sel_type_.data(),
                  fwd_map.data(), &nreal, bkw_map.data(), &nghost_real);
  bkw_map.resize(nreal);
}

/// Copy stride integers per selected atom. Local inputs can use the prefix
/// of a map including ghosts. The nonnegative indices in this prefix must
/// enumerate the selected rows exactly once, starting at zero.
template <typename VT>
void select_map(std::vector<VT>& out,
                const std::vector<VT>& in,
                const std::vector<int>& fwd_map,
                const int& stride) {
  static_assert(
      std::is_same<int, VT>::value,
      "select_map requires std::vector<int> for both input and output.");
  if (stride <= 0 || in.size() % stride != 0) {
    throw deepmd_exception(
        "Input size must be a multiple of a positive stride.");
  }
  const int nall1 = detail::checked_count(in.size(), "Input size") / stride;
  if (fwd_map.size() < static_cast<size_t>(nall1)) {
    throw deepmd_exception("Forward map is shorter than the atom count.");
  }
  const int nall2 = std::count_if(fwd_map.begin(), fwd_map.begin() + nall1,
                                  [](int index) { return index >= 0; });
  std::vector<bool> selected(nall2);
  std::vector<VT> result(static_cast<size_t>(nall2) * stride);
  for (int i = 0; i < nall1; ++i) {
    const int index = fwd_map[i];
    if (index >= 0) {
      if (index >= nall2 || selected[index]) {
        throw deepmd_exception(
            "Expected distinct, contiguous destination indices.");
      }
      selected[index] = true;
      std::copy_n(in.begin() + i * stride, stride,
                  result.begin() + index * stride);
    }
  }
  out.swap(result);
}

}  // namespace hpp
}  // namespace deepmd
