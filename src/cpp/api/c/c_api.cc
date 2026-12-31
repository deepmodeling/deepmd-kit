// SPDX-License-Identifier: LGPL-3.0-or-later
#include "c_api.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../cc/DomainFailure.h"
#include "DeepPot.h"
#include "DeepSpin.h"
#include "DeepTensor.h"
#include "common.h"

struct DP_Nlist {
  deepmd::InputNlist nl;
  bool ready = false;
  std::string exception;
};

// Each opaque handle owns one C++ object. Metadata and computations refer
// to that same object, including when a base handle changes the condition.
struct DP_DeepBaseModel {
  virtual ~DP_DeepBaseModel() = default;
  virtual deepmd::DeepBaseModel& model() = 0;
  virtual const deepmd::DeepBaseModel& model() const = 0;
  bool ready = false;
  mutable std::string exception;
};

struct DP_DeepBaseModelDevi {
  virtual ~DP_DeepBaseModelDevi() = default;
  virtual deepmd::DeepBaseModelDevi& model() = 0;
  bool ready = false;
  std::string exception;
};

struct DP_DeepPot final : DP_DeepBaseModel {
  deepmd::DeepPot dp;
  deepmd::DeepPot& model() override { return dp; }
  const deepmd::DeepPot& model() const override { return dp; }
};

struct DP_DeepPotModelDevi final : DP_DeepBaseModelDevi {
  deepmd::DeepPotModelDevi dp;
  deepmd::DeepPotModelDevi& model() override { return dp; }
};

struct DP_DeepSpin final : DP_DeepBaseModel {
  deepmd::DeepSpin dp;
  deepmd::DeepSpin& model() override { return dp; }
  const deepmd::DeepSpin& model() const override { return dp; }
};

struct DP_DeepSpinModelDevi final : DP_DeepBaseModelDevi {
  deepmd::DeepSpinModelDevi dp;
  deepmd::DeepSpinModelDevi& model() override { return dp; }
};

struct DP_DeepTensor {
  deepmd::DeepTensor model;
  bool ready = false;
  std::string exception;
};

namespace {

// Copy file contents and diagnostics byte for byte, including embedded nulls.
const char* copy_string(const std::string& value) noexcept {
  auto* output = new (std::nothrow) char[value.size() + 1];
  if (!output) {
    return nullptr;
  }
  std::copy(value.begin(), value.end(), output);
  output[value.size()] = '\0';
  return output;
}

template <class Handle>
const char* check_status(const Handle* handle) noexcept {
  if (!handle) {
    return copy_string("Handle is null.");
  }
  return copy_string(handle->exception);
}

template <class Handle>
void record_error(Handle* handle, const char* message) noexcept {
  const char* text = (message && *message) ? message : "Unknown C++ exception.";
  try {
    handle->exception.assign(text);
  } catch (...) {
    try {
      handle->exception.assign("Out of memory.");
    } catch (...) {
    }
  }
}

// Translate every C++ exception at the C boundary. A successful operation on
// an initialized handle clears any prior recoverable error; a handle whose
// construction failed keeps its load diagnostic across non-throwing queries
// while still reporting new failures.
template <class Handle, class Operation>
void invoke(Handle* handle, Operation operation) noexcept {
  if (!handle) {
    return;
  }
  try {
    operation();
    if (handle->ready) {
      handle->exception.clear();
    }
  } catch (const std::exception& error) {
    record_error(handle, error.what());
  } catch (...) {
    record_error(handle, "Unknown C++ exception.");
  }
}

template <class Result, class Handle, class Query>
Result query(Handle* handle, Result result, Query read) noexcept {
  invoke(handle, [&] { result = read(); });
  return result;
}

// C callers inspect constructor errors on the returned handle and release
// both successful and failed handles through the same DP_Delete function.
template <class Handle, class Init>
Handle* make_handle(Init init) noexcept {
  std::unique_ptr<Handle> handle(new (std::nothrow) Handle);
  if (!handle) {
    return nullptr;
  }
  invoke(handle.get(), [&] {
    init(*handle);
    handle->ready = true;
  });
  return handle.release();
}

void validate_nlist_header(int inum,
                           int* ilist,
                           int* numneigh,
                           int** firstneigh) {
  if (inum < 0) {
    throw deepmd::deepmd_exception(
        "Neighbor list center count must be nonnegative.");
  }
  if (inum > 0 && (!ilist || !numneigh || !firstneigh)) {
    throw deepmd::deepmd_exception(
        "A nonempty neighbor list requires ilist, numneigh, and firstneigh.");
  }
}

void validate_nlist_comm(int nswap,
                         int* sendnum,
                         int* recvnum,
                         int* firstrecv,
                         int** sendlist,
                         int* sendproc,
                         int* recvproc,
                         int nprocs) {
  if (nswap < 0) {
    throw deepmd::deepmd_exception(
        "Communication swap count must be nonnegative.");
  }
  if (nswap > 0 && (!sendnum || !recvnum || !firstrecv || !sendlist ||
                    !sendproc || !recvproc)) {
    throw deepmd::deepmd_exception(
        "A nonempty communication plan requires all swap arrays.");
  }
  if (nprocs <= 0) {
    throw deepmd::deepmd_exception(
        "Communicator size nprocs must be positive.");
  }
}

const deepmd::InputNlist& require_nlist(const DP_Nlist* nlist) {
  if (!nlist) {
    throw deepmd::deepmd_exception("Provide an external neighbor list.");
  }
  if (!nlist->ready) {
    if (!nlist->exception.empty()) {
      throw std::runtime_error(nlist->exception);
    }
    throw deepmd::deepmd_exception("Invalid external neighbor list.");
  }
  // The runtime validates borrowed rows and swaps when it consumes them.
  // A rank-local exception here would bypass collective domain validation.
  return nlist->nl;
}

// The .pt2 runtime loads a file by path. Validate the declared length before
// touching any optional content pointer, including an absent empty buffer.
template <class Handle>
Handle* load_model(const char* path, int rank, int content_size) {
  return make_handle<Handle>([&](Handle& handle) {
    if (!path || content_size != 0) {
      throw deepmd::deepmd_exception(
          "Expected a .pt2 model path and zero bytes of file content.");
    }
    handle.dp.init(path, rank);
  });
}

template <class Handle>
Handle* load_ensemble(const char** paths,
                      int count,
                      int rank,
                      int content_count,
                      const int* content_sizes) {
  return make_handle<Handle>([&](Handle& handle) {
    if (!paths || count <= 0 ||
        std::find(paths, paths + count, nullptr) != paths + count) {
      throw deepmd::deepmd_exception(
          "Model deviation requires a path for each model.");
    }
    if (content_count < 0 ||
        (content_count &&
         (!content_sizes || std::any_of(
                                content_sizes, content_sizes + content_count,
                                [](int size) { return size != 0; })))) {
      throw deepmd::deepmd_exception(
          "Expected zero bytes of file content for each .pt2 model.");
    }
    handle.dp.init(std::vector<std::string>(paths, paths + count), rank);
  });
}

}  // namespace

extern "C" {

DP_Nlist* DP_NewNlist(int inum, int* ilist, int* numneigh, int** firstneigh) {
  return make_handle<DP_Nlist>([&](DP_Nlist& handle) {
    validate_nlist_header(inum, ilist, numneigh, firstneigh);
    handle.nl = deepmd::InputNlist(inum, ilist, numneigh, firstneigh);
  });
}

DP_Nlist* DP_NewNlist_comm(int inum,
                           int* ilist,
                           int* numneigh,
                           int** firstneigh,
                           int nswap,
                           int* sendnum,
                           int* recvnum,
                           int* firstrecv,
                           int** sendlist,
                           int* sendproc,
                           int* recvproc,
                           void* world,
                           int nprocs) {
  return make_handle<DP_Nlist>([&](DP_Nlist& handle) {
    validate_nlist_header(inum, ilist, numneigh, firstneigh);
    validate_nlist_comm(nswap, sendnum, recvnum, firstrecv, sendlist, sendproc,
                        recvproc, nprocs);
    handle.nl = deepmd::InputNlist(inum, ilist, numneigh, firstneigh, nswap,
                                   sendnum, recvnum, firstrecv, sendlist,
                                   sendproc, recvproc, world, nprocs);
  });
}

void DP_NlistSetMask(DP_Nlist* nl, int mask) {
  if (nl) {
    nl->nl.set_mask(mask);
  }
}
void DP_NlistSetMapping(DP_Nlist* nl, int* mapping) {
  if (nl) {
    nl->nl.set_mapping(mapping);
  }
}
void DP_DeleteNlist(DP_Nlist* nl) { delete nl; }
void DP_DeleteDeepBaseModel(DP_DeepBaseModel* dp) { delete dp; }
void DP_DeleteDeepBaseModelDevi(DP_DeepBaseModelDevi* dp) { delete dp; }

DP_DeepPot* DP_NewDeepPot(const char* c_model) {
  return load_model<DP_DeepPot>(c_model, 0, 0);
}

DP_DeepPot* DP_NewDeepPotWithParam(const char* c_model,
                                   const int gpu_rank,
                                   const char* c_file_content) {
  return load_model<DP_DeepPot>(c_model, gpu_rank,
                                c_file_content && *c_file_content);
}

DP_DeepPot* DP_NewDeepPotWithParam2(const char* c_model,
                                    const int gpu_rank,
                                    const char*,
                                    const int size_file_content) {
  return load_model<DP_DeepPot>(c_model, gpu_rank, size_file_content);
}

DP_DeepBaseModel* DP_DeepPotGetBase(DP_DeepPot* dp) { return dp; }

void DP_DeleteDeepPot(DP_DeepPot* dp) { delete dp; }

DP_DeepPotModelDevi* DP_NewDeepPotModelDevi(const char** c_models,
                                            int n_models) {
  return load_ensemble<DP_DeepPotModelDevi>(c_models, n_models, 0, 0, nullptr);
}

DP_DeepPotModelDevi* DP_NewDeepPotModelDeviWithParam(
    const char** c_models,
    const int n_models,
    const int gpu_rank,
    const char**,
    const int n_file_contents,
    const int* size_file_contents) {
  return load_ensemble<DP_DeepPotModelDevi>(
      c_models, n_models, gpu_rank, n_file_contents, size_file_contents);
}

DP_DeepBaseModelDevi* DP_DeepPotModelDeviGetBase(DP_DeepPotModelDevi* dp) {
  return dp;
}

void DP_DeleteDeepPotModelDevi(DP_DeepPotModelDevi* dp) { delete dp; }

DP_DeepSpin* DP_NewDeepSpin(const char* c_model) {
  return load_model<DP_DeepSpin>(c_model, 0, 0);
}

DP_DeepSpin* DP_NewDeepSpinWithParam2(const char* c_model,
                                      const int gpu_rank,
                                      const char*,
                                      const int size_file_content) {
  return load_model<DP_DeepSpin>(c_model, gpu_rank, size_file_content);
}

DP_DeepBaseModel* DP_DeepSpinGetBase(DP_DeepSpin* dp) { return dp; }

void DP_DeleteDeepSpin(DP_DeepSpin* dp) { delete dp; }

DP_DeepSpinModelDevi* DP_NewDeepSpinModelDevi(const char** c_models,
                                              int n_models) {
  return load_ensemble<DP_DeepSpinModelDevi>(c_models, n_models, 0, 0, nullptr);
}

DP_DeepSpinModelDevi* DP_NewDeepSpinModelDeviWithParam(
    const char** c_models,
    const int n_models,
    const int gpu_rank,
    const char**,
    const int n_file_contents,
    const int* size_file_contents) {
  return load_ensemble<DP_DeepSpinModelDevi>(
      c_models, n_models, gpu_rank, n_file_contents, size_file_contents);
}

DP_DeepBaseModelDevi* DP_DeepSpinModelDeviGetBase(DP_DeepSpinModelDevi* dp) {
  return dp;
}

void DP_DeleteDeepSpinModelDevi(DP_DeepSpinModelDevi* dp) { delete dp; }

}  // extern "C"

namespace {
template <typename T>
std::vector<T> input_values(const T* values, std::size_t count) {
  return values && count ? std::vector<T>(values, values + count)
                         : std::vector<T>{};
}

// Only conversion failures are reported here. A model or ensemble handles
// errors during evaluation at the member that owns the next exchange.
template <class Model>
void reject_input(Model* dp, const DP_Nlist* list, bool device_edges = false) {
  if (dp->ready && list && list->ready) {
    deepmd::detail::DomainFailure{list->nl, device_edges}.report(dp->model());
  }
}

template <class Model, class Read>
void read_external(Model* dp,
                   const DP_Nlist* list,
                   Read read,
                   bool device_edges = false) {
  try {
    read();
  } catch (const std::exception&) {
    reject_input(dp, list, device_edges);
    throw;
  }
}

enum class FrameLayout { SharedTypes, MixedTypes, ExternalList };

template <typename T>
struct FrameInputs {
  std::vector<T> coord, spin, cell, fparam, aparam;
  std::vector<int> types;
  std::vector<double> charge_spin;

  template <class Model>
  void read(Model& model,
            int nframes,
            int natoms,
            int nghost,
            const T* positions,
            const T* moments,
            const int* atype,
            const T* box,
            const T* fp,
            const T* ap,
            const T* state,
            FrameLayout layout = FrameLayout::SharedTypes) {
    // Empty domains carry no coordinates from which to recover a frame count.
    // Check the declared layout before reading any arrays.
    if (std::is_base_of<DP_DeepBaseModelDevi, Model>::value && nframes != 1) {
      throw deepmd::deepmd_exception(
          "Model-deviation C APIs support exactly one frame.");
    }
    if (layout == FrameLayout::ExternalList && nframes != 1) {
      throw deepmd::deepmd_exception(
          "An external neighbor list requires exactly one frame.");
    }
    if (nframes <= 0 || natoms < 0) {
      throw deepmd::deepmd_exception("Expected nframes > 0 and natoms >= 0.");
    }
    if (nghost < 0 || nghost > natoms) {
      throw deepmd::deepmd_exception("Expected 0 <= nghost <= natoms.");
    }
    const auto frames = static_cast<std::size_t>(nframes);
    const auto rows = frames * natoms;
    if (rows && (!positions || !atype)) {
      throw deepmd::deepmd_exception(
          "Each atom requires coordinates and a type.");
    }
    constexpr bool magnetic = std::is_same<Model, DP_DeepSpin>::value ||
                              std::is_same<Model, DP_DeepSpinModelDevi>::value;
    if (magnetic && rows && !moments) {
      throw deepmd::deepmd_exception("Each atom requires a spin.");
    }
    coord = input_values(positions, rows * 3);
    spin = input_values(moments, rows * 3);
    types =
        input_values(atype, layout == FrameLayout::MixedTypes ? rows : natoms);
    cell = input_values(box, frames * 9);
    if (fp) {
      fparam = input_values(fp, frames * model.dp.dim_fparam());
    }
    if (ap) {
      const auto sites = model.dp.is_aparam_nall() ? natoms : natoms - nghost;
      const auto width = model.dp.dim_aparam();
      if (width && frames * sites > aparam.max_size() / width) {
        throw deepmd::deepmd_exception("Atomic parameter array is too large.");
      }
      aparam = input_values(ap, frames * sites * width);
    }
    if (state) {
      // Convert per-frame charge and spin from the input precision to double.
      charge_spin.assign(state, state + frames * model.dp.dim_chg_spin());
    }
  }
};

template <class T>
void copy_result(T* destination, const std::vector<T>& values) {
  if (destination) {
    std::copy(values.begin(), values.end(), destination);
  }
}

template <class T>
void copy_result(T* destination, const std::vector<std::vector<T>>& models) {
  if (destination) {
    for (const auto& values : models) {
      destination = std::copy(values.begin(), values.end(), destination);
    }
  }
}

// Each model contributes one contiguous block to the C output buffers.
template <class Model, class T>
using ModelRows = typename std::conditional<
    std::is_base_of<DP_DeepBaseModelDevi, Model>::value,
    std::vector<std::vector<T>>,
    std::vector<T>>::type;

template <class T, class Model>
struct FrameOutputs {
  using Rows = ModelRows<Model, T>;
  std::vector<double> energy;
  Rows force, magnetic, virial, atomic_energy, atomic_virial;
  deepmd::AtomicOutputs<typename Rows::value_type> atomic;

  FrameOutputs(T* ae, T* av)
      : atomic(ae ? &atomic_energy : nullptr, av ? &atomic_virial : nullptr) {}

  void write(double* e, T* f, T* v, T* ae, T* av, T* fm = nullptr) const {
    copy_result(e, energy);
    copy_result(f, force);
    copy_result(v, virial);
    copy_result(ae, atomic_energy);
    copy_result(av, atomic_virial);
    copy_result(fm, magnetic);
  }
};

template <class T, class Model>
void compute_potential(Model* dp,
                       const int nframes,
                       const int natoms,
                       const T* coord,
                       const int* atype,
                       const T* cell,
                       const T* fparam,
                       const T* aparam,
                       double* energy,
                       T* force,
                       T* virial,
                       T* atomic_energy,
                       T* atomic_virial,
                       const T* charge_spin = nullptr) {
  invoke(dp, [&] {
    FrameInputs<T> input;
    input.read(*dp, nframes, natoms, 0, coord, nullptr, atype, cell, fparam,
               aparam, charge_spin);
    FrameOutputs<T, Model> out(atomic_energy, atomic_virial);
    dp->dp.compute(out.energy, out.force, out.virial, out.atomic, input.coord,
                   input.types, input.cell, input.fparam, input.aparam,
                   input.charge_spin);
    out.write(energy, force, virial, atomic_energy, atomic_virial);
  });
}

template <class T, class Model>
void compute_spin(Model* dp,
                  const int nframes,
                  const int natoms,
                  const T* coord,
                  const T* spin,
                  const int* atype,
                  const T* cell,
                  const T* fparam,
                  const T* aparam,
                  double* energy,
                  T* force,
                  T* force_mag,
                  T* virial,
                  T* atomic_energy,
                  T* atomic_virial,
                  const T* charge_spin = nullptr) {
  invoke(dp, [&] {
    FrameInputs<T> input;
    input.read(*dp, nframes, natoms, 0, coord, spin, atype, cell, fparam,
               aparam, charge_spin);
    FrameOutputs<T, Model> out(atomic_energy, atomic_virial);
    dp->dp.compute(out.energy, out.force, out.magnetic, out.virial, out.atomic,
                   input.coord, input.spin, input.types, input.cell,
                   input.fparam, input.aparam, input.charge_spin);
    out.write(energy, force, virial, atomic_energy, atomic_virial, force_mag);
  });
}

template <class T, class Model>
void compute_potential_nlist(Model* dp,
                             const int nframes,
                             const int natoms,
                             const T* coord,
                             const int* atype,
                             const T* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             const T* fparam,
                             const T* aparam,
                             double* energy,
                             T* force,
                             T* virial,
                             T* atomic_energy,
                             T* atomic_virial,
                             const T* charge_spin = nullptr) {
  invoke(dp, [&] {
    FrameInputs<T> input;
    read_external(dp, nlist, [&] {
      input.read(*dp, nframes, natoms, nghost, coord, nullptr, atype, cell,
                 fparam, aparam, charge_spin, FrameLayout::ExternalList);
    });
    const auto& nl = require_nlist(nlist);
    FrameOutputs<T, Model> out(atomic_energy, atomic_virial);
    dp->dp.compute(out.energy, out.force, out.virial, out.atomic, input.coord,
                   input.types, input.cell, nghost, nl, ago, input.fparam,
                   input.aparam, input.charge_spin);
    out.write(energy, force, virial, atomic_energy, atomic_virial);
  });
}

template <class T, class Model>
void compute_spin_nlist(Model* dp,
                        const int nframes,
                        const int natoms,
                        const T* coord,
                        const T* spin,
                        const int* atype,
                        const T* cell,
                        const int nghost,
                        const DP_Nlist* nlist,
                        const int ago,
                        const T* fparam,
                        const T* aparam,
                        double* energy,
                        T* force,
                        T* force_mag,
                        T* virial,
                        T* atomic_energy,
                        T* atomic_virial,
                        const T* charge_spin = nullptr) {
  invoke(dp, [&] {
    FrameInputs<T> input;
    read_external(dp, nlist, [&] {
      input.read(*dp, nframes, natoms, nghost, coord, spin, atype, cell, fparam,
                 aparam, charge_spin, FrameLayout::ExternalList);
    });
    const auto& nl = require_nlist(nlist);
    FrameOutputs<T, Model> out(atomic_energy, atomic_virial);
    dp->dp.compute(out.energy, out.force, out.magnetic, out.virial, out.atomic,
                   input.coord, input.spin, input.types, input.cell, nghost, nl,
                   ago, input.fparam, input.aparam, input.charge_spin);
    out.write(energy, force, virial, atomic_energy, atomic_virial, force_mag);
  });
}

template <class T>
void compute_mixed_type(DP_DeepPot* dp,
                        const int nframes,
                        const int natoms,
                        const T* coord,
                        const int* atype,
                        const T* cell,
                        const T* fparam,
                        const T* aparam,
                        double* energy,
                        T* force,
                        T* virial,
                        T* atomic_energy,
                        T* atomic_virial) {
  invoke(dp, [&] {
    FrameInputs<T> input;
    input.read(*dp, nframes, natoms, 0, coord, nullptr, atype, cell, fparam,
               aparam, nullptr, FrameLayout::MixedTypes);
    FrameOutputs<T, DP_DeepPot> out(atomic_energy, atomic_virial);
    dp->dp.compute_mixed_type(out.energy, out.force, out.virial, out.atomic,
                              nframes, input.coord, input.types, input.cell,
                              input.fparam, input.aparam);
    out.write(energy, force, virial, atomic_energy, atomic_virial);
  });
}

// The C type map omits trailing whitespace even when it is part of the
// final name in the archive.
const char* copy_type_map(std::string& names) {
  const auto end =
      std::find_if(names.rbegin(), names.rend(),
                   [](unsigned char c) { return !std::isspace(c); });
  names.erase(end.base(), names.end());
  const char* output = copy_string(names);
  if (!output) {
    throw std::bad_alloc();
  }
  return output;
}

const char* read_file_error(const char* message, int* size) noexcept {
  if (!size) {
    return nullptr;
  }
  const char* text = (message && *message) ? message : "Unknown C++ exception.";
  const std::size_t max_len =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  const std::size_t clamped = std::min(std::strlen(text), max_len);
  auto* output = new (std::nothrow) char[clamped + 1];
  if (!output) {
    *size = 0;
    return nullptr;
  }
  std::copy_n(text, clamped, output);
  output[clamped] = '\0';
  *size = -static_cast<int>(clamped);
  return output;
}

std::vector<double> copy_optional_host_values(const double* values,
                                              const int64_t size,
                                              const char* name) {
  if (size < 0) {
    throw deepmd::deepmd_exception(std::string(name) +
                                   " size must be nonnegative. Got " +
                                   std::to_string(size) + ".");
  }
  if (size && !values) {
    throw deepmd::deepmd_exception(std::string(name) +
                                   " must be non-null when its size is " +
                                   std::to_string(size) + ".");
  }
  return input_values(values, static_cast<std::size_t>(size));
}

template <class Handle>
void set_charge_spin(Handle* handle, const double* values, int count) {
  if (!handle || !handle->ready) {
    return;
  }
  invoke(handle, [&] {
    const int width = handle->dp.dim_chg_spin();
    if (count != width) {
      throw deepmd::deepmd_exception(
          "The charge/spin condition carries " + std::to_string(count) +
          " values but the model expects " + std::to_string(width) + ".");
    }
    handle->dp.set_charge_spin(
        copy_optional_host_values(values, count, "charge_spin"));
  });
}

template <typename EDGE_TYPE>
void compute_edges(DP_DeepPot* dp,
                   double* d_atom_energy,
                   double* d_force,
                   double* d_atom_virial,
                   const double* d_coord,
                   const int* d_atype,
                   const int* d_edge_index,
                   const EDGE_TYPE* d_edge_vec,
                   const int nloc,
                   const int nedge,
                   const double* fparam,
                   const int64_t fparam_size,
                   const double* aparam,
                   const int64_t aparam_size,
                   const int nall_nodes,
                   const DP_Nlist* comm_nlist) {
  invoke(dp, [&] {
    std::vector<double> fparam_values, aparam_values;
    read_external(
        dp, comm_nlist,
        [&] {
          fparam_values =
              copy_optional_host_values(fparam, fparam_size, "fparam");
          aparam_values =
              copy_optional_host_values(aparam, aparam_size, "aparam");
        },
        true);
    const deepmd::InputNlist* communication =
        comm_nlist ? &require_nlist(comm_nlist) : nullptr;
    dp->dp.compute_edges_gpu(d_atom_energy, d_force, d_atom_virial, d_coord,
                             d_atype, d_edge_index, d_edge_vec, nloc, nedge,
                             fparam_values, aparam_values, nall_nodes,
                             communication);
  });
}

template <typename T>
void compute_tensor(DP_DeepTensor* dt,
                    int natoms,
                    const T* coord,
                    const int* atype,
                    const T* cell,
                    int nghost,
                    const DP_Nlist* list,
                    T* global_tensor,
                    T* force,
                    T* virial,
                    T** atomic,
                    T* atom_virial,
                    int* size,
                    bool external_list = false) {
  if (atomic) {
    *atomic = nullptr;
  }
  if (size) {
    *size = 0;
  }
  if (!dt || !dt->ready) {
    return;
  }
  invoke(dt, [&] {
    if (natoms < 0 || nghost < 0 || nghost > natoms ||
        (natoms && (!coord || !atype))) {
      throw deepmd::deepmd_exception(
          "Expected 0 <= nghost <= natoms and coordinates and types for each "
          "atom.");
    }
    const deepmd::InputNlist* nl =
        external_list ? &require_nlist(list) : nullptr;
    const int width = dt->model.output_dim();
    if (width <= 0 || natoms > std::numeric_limits<int>::max() / width) {
      throw deepmd::deepmd_exception("Atomic tensor size exceeds int range.");
    }
    const auto xyz = input_values(coord, static_cast<std::size_t>(natoms) * 3);
    const auto types = input_values(atype, natoms);
    const auto box = input_values(cell, 9);
    std::vector<T> g, f, v, a, av;
    const deepmd::detail::TensorOutputs<T> out{
        global_tensor ? &g : nullptr, force ? &f : nullptr,
        virial ? &v : nullptr, atomic ? &a : nullptr,
        atom_virial ? &av : nullptr};
    dt->model.evaluate(out, xyz, types, box, nghost, nl);
    if (atomic) {
      *atomic = new T[a.size()];
      copy_result(*atomic, a);
    }
    if (size) {
      *size = natoms * width;
    }
    copy_result(global_tensor, g);
    copy_result(force, f);
    copy_result(virial, v);
    copy_result(atom_virial, av);
  });
}
}  // namespace

// Private C linkage for the header-only wrapper. The caller retains its
// original exception, including the actual vector sizes.
extern "C" void deepmd_reject_domain(void* base,
                                     int ensemble,
                                     const DP_Nlist* list) noexcept {
  if (ensemble) {
    auto* dp = static_cast<DP_DeepBaseModelDevi*>(base);
    invoke(dp, [&] { reject_input(dp, list); });
  } else {
    auto* dp = static_cast<DP_DeepBaseModel*>(base);
    invoke(dp, [&] { reject_input(dp, list); });
  }
}

extern "C" {

const char* DP_NlistCheckOK(DP_Nlist* nlist) { return check_status(nlist); }

void DP_DeepPotCompute(DP_DeepPot* dp,
                       const int natoms,
                       const double* coord,
                       const int* atype,
                       const double* cell,
                       double* energy,
                       double* force,
                       double* virial,
                       double* atomic_energy,
                       double* atomic_virial) {
  compute_potential<double>(dp, 1, natoms, coord, atype, cell, NULL, NULL,
                            energy, force, virial, atomic_energy,
                            atomic_virial);
}

void DP_DeepPotComputef(DP_DeepPot* dp,
                        const int natoms,
                        const float* coord,
                        const int* atype,
                        const float* cell,
                        double* energy,
                        float* force,
                        float* virial,
                        float* atomic_energy,
                        float* atomic_virial) {
  compute_potential<float>(dp, 1, natoms, coord, atype, cell, NULL, NULL,
                           energy, force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeNList(DP_DeepPot* dp,
                            const int natoms,
                            const double* coord,
                            const int* atype,
                            const double* cell,
                            const int nghost,
                            const DP_Nlist* nlist,
                            const int ago,
                            double* energy,
                            double* force,
                            double* virial,
                            double* atomic_energy,
                            double* atomic_virial) {
  compute_potential_nlist<double>(dp, 1, natoms, coord, atype, cell, nghost,
                                  nlist, ago, NULL, NULL, energy, force, virial,
                                  atomic_energy, atomic_virial);
}

void DP_DeepPotComputeNListf(DP_DeepPot* dp,
                             const int natoms,
                             const float* coord,
                             const int* atype,
                             const float* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             double* energy,
                             float* force,
                             float* virial,
                             float* atomic_energy,
                             float* atomic_virial) {
  compute_potential_nlist<float>(dp, 1, natoms, coord, atype, cell, nghost,
                                 nlist, ago, NULL, NULL, energy, force, virial,
                                 atomic_energy, atomic_virial);
}

void DP_DeepPotComputeEdgesGPU(DP_DeepPot* dp,
                               double* d_atom_energy,
                               double* d_force,
                               double* d_atom_virial,
                               const double* d_coord,
                               const int* d_atype,
                               const int* d_edge_index,
                               const double* d_edge_vec,
                               const int nloc,
                               const int nedge,
                               const double* fparam,
                               const int64_t fparam_size,
                               const double* aparam,
                               const int64_t aparam_size,
                               const int nall_nodes,
                               const DP_Nlist* comm_nlist) {
  compute_edges(dp, d_atom_energy, d_force, d_atom_virial, d_coord, d_atype,
                d_edge_index, d_edge_vec, nloc, nedge, fparam, fparam_size,
                aparam, aparam_size, nall_nodes, comm_nlist);
}

void DP_DeepPotComputeEdgesGPUFloat32(DP_DeepPot* dp,
                                      double* d_atom_energy,
                                      double* d_force,
                                      double* d_atom_virial,
                                      const double* d_coord,
                                      const int* d_atype,
                                      const int* d_edge_index,
                                      const float* d_edge_vec,
                                      const int nloc,
                                      const int nedge,
                                      const double* fparam,
                                      const int64_t fparam_size,
                                      const double* aparam,
                                      const int64_t aparam_size,
                                      const int nall_nodes,
                                      const DP_Nlist* comm_nlist) {
  compute_edges(dp, d_atom_energy, d_force, d_atom_virial, d_coord, d_atype,
                d_edge_index, d_edge_vec, nloc, nedge, fparam, fparam_size,
                aparam, aparam_size, nall_nodes, comm_nlist);
}

void DP_DPA4ComputeCanonicalGraphGPU(DP_DeepPot* dp,
                                     double* d_atom_energy,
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
                                     const double* box,
                                     int64_t nloc,
                                     int64_t nall_nodes,
                                     int64_t edge_storage,
                                     void* stream) {
  DP_DPA4ComputeCanonicalGraphGPU2(
      dp, d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
      index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
      d_source_order, d_coord, world, nullptr, box, nloc, nall_nodes,
      edge_storage, stream);
}

// API 32 accepts only the original seven swap fields.
static DP_HaloExchange original_halo(const DP_HaloExchange* halo) {
  DP_HaloExchange swaps{};
  if (halo) {
    swaps.nswap = halo->nswap;
    swaps.sendproc = halo->sendproc;
    swaps.recvproc = halo->recvproc;
    swaps.sendnum = halo->sendnum;
    swaps.recvnum = halo->recvnum;
    swaps.firstrecv = halo->firstrecv;
    swaps.d_sendlist = halo->d_sendlist;
  }
  return swaps;
}

void DP_DPA4ComputeCanonicalGraphGPU2(DP_DeepPot* dp,
                                      double* d_atom_energy,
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
                                      void* stream) {
  auto swaps = original_halo(halo);
  DP_DPA4ComputeCanonicalGraphGPUStep(
      dp, d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
      index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
      d_source_order, d_coord, world, halo ? &swaps : nullptr, box, nloc,
      nall_nodes, edge_storage, stream, nullptr);
}

void DP_DPA4ComputeCanonicalGraphGPUStep(DP_DeepPot* dp,
                                         double* d_atom_energy,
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
                                         void* stream,
                                         const DP_CanonicalStep* step) {
  invoke(dp, [&] {
    dp->dp.compute_canonical_graph_gpu(
        d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
        index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
        d_source_order, d_coord, world, halo, box, nloc, nall_nodes,
        edge_storage, stream, step);
  });
}

bool DP_DeepPotSupportsDeviceEdgeInference(DP_DeepPot* dp) {
  return query(dp, false,
               [&] { return dp->dp.supports_device_edge_inference(); });
}

bool DP_DeepPotUsesFP32FParam(DP_DeepPot* dp) {
  return query(dp, false, [&] { return dp->dp.uses_fp32_fparam(); });
}

bool DP_DeepPotUsesFP32EdgeVectors(DP_DeepPot* dp) {
  return query(dp, false, [&] { return dp->dp.uses_fp32_edge_vectors(); });
}

bool DP_DeepPotUsesCanonicalGraphInference(DP_DeepPot* dp) {
  return query(dp, false,
               [&] { return dp->dp.uses_canonical_graph_inference(); });
}

bool DP_DeepPotCanonicalGraphRequiresSourceCSR(DP_DeepPot* dp) {
  return query(dp, false,
               [&] { return dp->dp.canonical_graph_requires_source_csr(); });
}

bool DP_DeepPotCanonicalGraphRequiresHalo(DP_DeepPot* dp) {
  return query(dp, false,
               [&] { return dp->dp.canonical_graph_requires_halo(); });
}

DP_CanonicalSlab DP_DeepPotGetCanonicalSlab(const DP_DeepPot* dp) {
  return query(dp, DP_CanonicalSlab{}, [&] { return dp->dp.canonical_slab(); });
}

bool DP_DeepPotHasLongRange(DP_DeepPot* dp) {
  return query(dp, false, [&] { return dp->dp.has_long_range(); });
}

void DP_DeepPotCompute2(DP_DeepPot* dp,
                        const int nframes,
                        const int natoms,
                        const double* coord,
                        const int* atype,
                        const double* cell,
                        const double* fparam,
                        const double* aparam,
                        double* energy,
                        double* force,
                        double* virial,
                        double* atomic_energy,
                        double* atomic_virial) {
  compute_potential<double>(dp, nframes, natoms, coord, atype, cell, fparam,
                            aparam, energy, force, virial, atomic_energy,
                            atomic_virial);
}
void DP_DeepSpinCompute2(DP_DeepSpin* dp,
                         const int nframes,
                         const int natoms,
                         const double* coord,
                         const double* spin,
                         const int* atype,
                         const double* cell,
                         const double* fparam,
                         const double* aparam,
                         double* energy,
                         double* force,
                         double* force_mag,
                         double* virial,
                         double* atomic_energy,
                         double* atomic_virial) {
  compute_spin<double>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                       aparam, energy, force, force_mag, virial, atomic_energy,
                       atomic_virial);
}

void DP_DeepPotComputef2(DP_DeepPot* dp,
                         const int nframes,
                         const int natoms,
                         const float* coord,
                         const int* atype,
                         const float* cell,
                         const float* fparam,
                         const float* aparam,
                         double* energy,
                         float* force,
                         float* virial,
                         float* atomic_energy,
                         float* atomic_virial) {
  compute_potential<float>(dp, nframes, natoms, coord, atype, cell, fparam,
                           aparam, energy, force, virial, atomic_energy,
                           atomic_virial);
}

void DP_DeepSpinComputef2(DP_DeepSpin* dp,
                          const int nframes,
                          const int natoms,
                          const float* coord,
                          const float* spin,
                          const int* atype,
                          const float* cell,
                          const float* fparam,
                          const float* aparam,
                          double* energy,
                          float* force,
                          float* force_mag,
                          float* virial,
                          float* atomic_energy,
                          float* atomic_virial) {
  compute_spin<float>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                      aparam, energy, force, force_mag, virial, atomic_energy,
                      atomic_virial);
}

void DP_DeepPotComputeNList2(DP_DeepPot* dp,
                             const int nframes,
                             const int natoms,
                             const double* coord,
                             const int* atype,
                             const double* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             const double* fparam,
                             const double* aparam,
                             double* energy,
                             double* force,
                             double* virial,
                             double* atomic_energy,
                             double* atomic_virial) {
  compute_potential_nlist<double>(dp, nframes, natoms, coord, atype, cell,
                                  nghost, nlist, ago, fparam, aparam, energy,
                                  force, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinComputeNList2(DP_DeepSpin* dp,
                              const int nframes,
                              const int natoms,
                              const double* coord,
                              const double* spin,
                              const int* atype,
                              const double* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const double* fparam,
                              const double* aparam,
                              double* energy,
                              double* force,
                              double* force_mag,
                              double* virial,
                              double* atomic_energy,
                              double* atomic_virial) {
  compute_spin_nlist<double>(dp, nframes, natoms, coord, spin, atype, cell,
                             nghost, nlist, ago, fparam, aparam, energy, force,
                             force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeNListf2(DP_DeepPot* dp,
                              const int nframes,
                              const int natoms,
                              const float* coord,
                              const int* atype,
                              const float* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const float* fparam,
                              const float* aparam,
                              double* energy,
                              float* force,
                              float* virial,
                              float* atomic_energy,
                              float* atomic_virial) {
  compute_potential_nlist<float>(dp, nframes, natoms, coord, atype, cell,
                                 nghost, nlist, ago, fparam, aparam, energy,
                                 force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotCompute3(DP_DeepPot* dp,
                        const int nframes,
                        const int natoms,
                        const double* coord,
                        const int* atype,
                        const double* cell,
                        const double* fparam,
                        const double* aparam,
                        const double* charge_spin,
                        double* energy,
                        double* force,
                        double* virial,
                        double* atomic_energy,
                        double* atomic_virial) {
  compute_potential<double>(dp, nframes, natoms, coord, atype, cell, fparam,
                            aparam, energy, force, virial, atomic_energy,
                            atomic_virial, charge_spin);
}

void DP_DeepPotComputef3(DP_DeepPot* dp,
                         const int nframes,
                         const int natoms,
                         const float* coord,
                         const int* atype,
                         const float* cell,
                         const float* fparam,
                         const float* aparam,
                         const float* charge_spin,
                         double* energy,
                         float* force,
                         float* virial,
                         float* atomic_energy,
                         float* atomic_virial) {
  compute_potential<float>(dp, nframes, natoms, coord, atype, cell, fparam,
                           aparam, energy, force, virial, atomic_energy,
                           atomic_virial, charge_spin);
}

void DP_DeepPotComputeNList3(DP_DeepPot* dp,
                             const int nframes,
                             const int natoms,
                             const double* coord,
                             const int* atype,
                             const double* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             const double* fparam,
                             const double* aparam,
                             const double* charge_spin,
                             double* energy,
                             double* force,
                             double* virial,
                             double* atomic_energy,
                             double* atomic_virial) {
  compute_potential_nlist<double>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotComputeNListf3(DP_DeepPot* dp,
                              const int nframes,
                              const int natoms,
                              const float* coord,
                              const int* atype,
                              const float* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const float* fparam,
                              const float* aparam,
                              const float* charge_spin,
                              double* energy,
                              float* force,
                              float* virial,
                              float* atomic_energy,
                              float* atomic_virial) {
  compute_potential_nlist<float>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinComputeNListf2(DP_DeepSpin* dp,
                               const int nframes,
                               const int natoms,
                               const float* coord,
                               const float* spin,
                               const int* atype,
                               const float* cell,
                               const int nghost,
                               const DP_Nlist* nlist,
                               const int ago,
                               const float* fparam,
                               const float* aparam,
                               double* energy,
                               float* force,
                               float* force_mag,
                               float* virial,
                               float* atomic_energy,
                               float* atomic_virial) {
  compute_spin_nlist<float>(dp, nframes, natoms, coord, spin, atype, cell,
                            nghost, nlist, ago, fparam, aparam, energy, force,
                            force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinCompute3(DP_DeepSpin* dp,
                         const int nframes,
                         const int natoms,
                         const double* coord,
                         const double* spin,
                         const int* atype,
                         const double* cell,
                         const double* fparam,
                         const double* aparam,
                         const double* charge_spin,
                         double* energy,
                         double* force,
                         double* force_mag,
                         double* virial,
                         double* atomic_energy,
                         double* atomic_virial) {
  compute_spin<double>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                       aparam, energy, force, force_mag, virial, atomic_energy,
                       atomic_virial, charge_spin);
}

void DP_DeepSpinComputef3(DP_DeepSpin* dp,
                          const int nframes,
                          const int natoms,
                          const float* coord,
                          const float* spin,
                          const int* atype,
                          const float* cell,
                          const float* fparam,
                          const float* aparam,
                          const float* charge_spin,
                          double* energy,
                          float* force,
                          float* force_mag,
                          float* virial,
                          float* atomic_energy,
                          float* atomic_virial) {
  compute_spin<float>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                      aparam, energy, force, force_mag, virial, atomic_energy,
                      atomic_virial, charge_spin);
}

void DP_DeepSpinComputeNList3(DP_DeepSpin* dp,
                              const int nframes,
                              const int natoms,
                              const double* coord,
                              const double* spin,
                              const int* atype,
                              const double* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const double* fparam,
                              const double* aparam,
                              const double* charge_spin,
                              double* energy,
                              double* force,
                              double* force_mag,
                              double* virial,
                              double* atomic_energy,
                              double* atomic_virial) {
  compute_spin_nlist<double>(dp, nframes, natoms, coord, spin, atype, cell,
                             nghost, nlist, ago, fparam, aparam, energy, force,
                             force_mag, virial, atomic_energy, atomic_virial,
                             charge_spin);
}

void DP_DeepSpinComputeNListf3(DP_DeepSpin* dp,
                               const int nframes,
                               const int natoms,
                               const float* coord,
                               const float* spin,
                               const int* atype,
                               const float* cell,
                               const int nghost,
                               const DP_Nlist* nlist,
                               const int ago,
                               const float* fparam,
                               const float* aparam,
                               const float* charge_spin,
                               double* energy,
                               float* force,
                               float* force_mag,
                               float* virial,
                               float* atomic_energy,
                               float* atomic_virial) {
  compute_spin_nlist<float>(dp, nframes, natoms, coord, spin, atype, cell,
                            nghost, nlist, ago, fparam, aparam, energy, force,
                            force_mag, virial, atomic_energy, atomic_virial,
                            charge_spin);
}

void DP_DPA4SpinComputeCanonicalGraphGPU(DP_DeepSpin* dp,
                                         double* d_atom_energy,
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
                                         int64_t nloc,
                                         int64_t nall_nodes,
                                         int64_t edge_storage,
                                         void* stream) {
  DP_DPA4SpinComputeCanonicalGraphGPU2(
      dp, d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
      d_source, index_width, d_edge_vec, d_destination_row_ptr,
      d_source_row_ptr, d_source_order, d_spin, nullptr, nullptr, nloc,
      nall_nodes, edge_storage, stream);
}

void DP_DPA4SpinComputeCanonicalGraphGPU2(DP_DeepSpin* dp,
                                          double* d_atom_energy,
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
                                          void* stream) {
  auto swaps = original_halo(halo);
  DP_DPA4SpinComputeCanonicalGraphGPUStep(
      dp, d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
      d_source, index_width, d_edge_vec, d_destination_row_ptr,
      d_source_row_ptr, d_source_order, d_spin, world, halo ? &swaps : nullptr,
      nloc, nall_nodes, edge_storage, stream, nullptr);
}

void DP_DPA4SpinComputeCanonicalGraphGPUStep(
    DP_DeepSpin* dp,
    double* d_atom_energy,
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
    void* stream,
    const DP_CanonicalStep* step) {
  invoke(dp, [&] {
    dp->dp.compute_canonical_graph_gpu(
        d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
        d_source, index_width, d_edge_vec, d_destination_row_ptr,
        d_source_row_ptr, d_source_order, d_spin, world, halo, nloc, nall_nodes,
        edge_storage, stream, step);
  });
}

bool DP_DeepSpinUsesCanonicalGraphInference(DP_DeepSpin* dp) {
  return query(dp, false,
               [&] { return dp->dp.uses_canonical_graph_inference(); });
}

bool DP_DeepSpinCanonicalGraphRequiresSourceCSR(DP_DeepSpin* dp) {
  return query(dp, false,
               [&] { return dp->dp.canonical_graph_requires_source_csr(); });
}

bool DP_DeepSpinCanonicalGraphRequiresHalo(DP_DeepSpin* dp) {
  return query(dp, false,
               [&] { return dp->dp.canonical_graph_requires_halo(); });
}

const double* DP_DeepSpinGetVirtualScale(const DP_DeepSpin* dp) {
  return query<const double*>(dp, nullptr, [&] {
    const auto& values = dp->dp.virtual_scale();
    return values.empty() ? nullptr : values.data();
  });
}

bool DP_DeepSpinUsesNativeSpinScheme(DP_DeepSpin* dp) {
  return query(dp, false, [&] { return dp->dp.uses_native_spin_scheme(); });
}

void DP_DeepPotComputeMixedType(DP_DeepPot* dp,
                                const int nframes,
                                const int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                const double* fparam,
                                const double* aparam,
                                double* energy,
                                double* force,
                                double* virial,
                                double* atomic_energy,
                                double* atomic_virial) {
  compute_mixed_type<double>(dp, nframes, natoms, coord, atype, cell, fparam,
                             aparam, energy, force, virial, atomic_energy,
                             atomic_virial);
}

void DP_DeepPotComputeMixedTypef(DP_DeepPot* dp,
                                 const int nframes,
                                 const int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 const float* fparam,
                                 const float* aparam,
                                 double* energy,
                                 float* force,
                                 float* virial,
                                 float* atomic_energy,
                                 float* atomic_virial) {
  compute_mixed_type<float>(dp, nframes, natoms, coord, atype, cell, fparam,
                            aparam, energy, force, virial, atomic_energy,
                            atomic_virial);
}

void DP_DeepPotModelDeviCompute(DP_DeepPotModelDevi* dp,
                                const int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                double* energy,
                                double* force,
                                double* virial,
                                double* atomic_energy,
                                double* atomic_virial) {
  compute_potential<double>(dp, 1, natoms, coord, atype, cell, NULL, NULL,
                            energy, force, virial, atomic_energy,
                            atomic_virial);
}

void DP_DeepPotModelDeviComputef(DP_DeepPotModelDevi* dp,
                                 const int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 double* energy,
                                 float* force,
                                 float* virial,
                                 float* atomic_energy,
                                 float* atomic_virial) {
  compute_potential<float>(dp, 1, natoms, coord, atype, cell, NULL, NULL,
                           energy, force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviCompute2(DP_DeepPotModelDevi* dp,
                                 const int nframes,
                                 const int natoms,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 const double* fparam,
                                 const double* aparam,
                                 double* energy,
                                 double* force,
                                 double* virial,
                                 double* atomic_energy,
                                 double* atomic_virial) {
  compute_potential<double>(dp, nframes, natoms, coord, atype, cell, fparam,
                            aparam, energy, force, virial, atomic_energy,
                            atomic_virial);
}

void DP_DeepPotModelDeviComputef2(DP_DeepPotModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  const float* fparam,
                                  const float* aparam,
                                  double* energy,
                                  float* force,
                                  float* virial,
                                  float* atomic_energy,
                                  float* atomic_virial) {
  compute_potential<float>(dp, nframes, natoms, coord, atype, cell, fparam,
                           aparam, energy, force, virial, atomic_energy,
                           atomic_virial);
}

void DP_DeepSpinModelDeviCompute2(DP_DeepSpinModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const double* coord,
                                  const double* spin,
                                  const int* atype,
                                  const double* cell,
                                  const double* fparam,
                                  const double* aparam,
                                  double* energy,
                                  double* force,
                                  double* force_mag,
                                  double* virial,
                                  double* atomic_energy,
                                  double* atomic_virial) {
  compute_spin<double>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                       aparam, energy, force, force_mag, virial, atomic_energy,
                       atomic_virial);
}

void DP_DeepSpinModelDeviComputef2(DP_DeepSpinModelDevi* dp,
                                   const int nframes,
                                   const int natoms,
                                   const float* coord,
                                   const float* spin,
                                   const int* atype,
                                   const float* cell,
                                   const float* fparam,
                                   const float* aparam,
                                   double* energy,
                                   float* force,
                                   float* force_mag,
                                   float* virial,
                                   float* atomic_energy,
                                   float* atomic_virial) {
  compute_spin<float>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                      aparam, energy, force, force_mag, virial, atomic_energy,
                      atomic_virial);
}

void DP_DeepPotModelDeviComputeNList(DP_DeepPotModelDevi* dp,
                                     const int natoms,
                                     const double* coord,
                                     const int* atype,
                                     const double* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     double* energy,
                                     double* force,
                                     double* virial,
                                     double* atomic_energy,
                                     double* atomic_virial) {
  compute_potential_nlist<double>(dp, 1, natoms, coord, atype, cell, nghost,
                                  nlist, ago, NULL, NULL, energy, force, virial,
                                  atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNListf(DP_DeepPotModelDevi* dp,
                                      const int natoms,
                                      const float* coord,
                                      const int* atype,
                                      const float* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      double* energy,
                                      float* force,
                                      float* virial,
                                      float* atomic_energy,
                                      float* atomic_virial) {
  compute_potential_nlist<float>(dp, 1, natoms, coord, atype, cell, nghost,
                                 nlist, ago, NULL, NULL, energy, force, virial,
                                 atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNList2(DP_DeepPotModelDevi* dp,
                                      const int nframes,
                                      const int natoms,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const double* fparam,
                                      const double* aparam,
                                      double* energy,
                                      double* force,
                                      double* virial,
                                      double* atomic_energy,
                                      double* atomic_virial) {
  compute_potential_nlist<double>(dp, nframes, natoms, coord, atype, cell,
                                  nghost, nlist, ago, fparam, aparam, energy,
                                  force, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinModelDeviComputeNList2(DP_DeepSpinModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const double* spin,
                                       const int* atype,
                                       const double* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const double* fparam,
                                       const double* aparam,
                                       double* energy,
                                       double* force,
                                       double* force_mag,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial) {
  compute_spin_nlist<double>(dp, nframes, natoms, coord, spin, atype, cell,
                             nghost, nlist, ago, fparam, aparam, energy, force,
                             force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNListf2(DP_DeepPotModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const float* fparam,
                                       const float* aparam,
                                       double* energy,
                                       float* force,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial) {
  compute_potential_nlist<float>(dp, nframes, natoms, coord, atype, cell,
                                 nghost, nlist, ago, fparam, aparam, energy,
                                 force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviCompute3(DP_DeepPotModelDevi* dp,
                                 const int nframes,
                                 const int natoms,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 const double* fparam,
                                 const double* aparam,
                                 const double* charge_spin,
                                 double* energy,
                                 double* force,
                                 double* virial,
                                 double* atomic_energy,
                                 double* atomic_virial) {
  compute_potential<double>(dp, nframes, natoms, coord, atype, cell, fparam,
                            aparam, energy, force, virial, atomic_energy,
                            atomic_virial, charge_spin);
}

void DP_DeepPotModelDeviComputef3(DP_DeepPotModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  const float* fparam,
                                  const float* aparam,
                                  const float* charge_spin,
                                  double* energy,
                                  float* force,
                                  float* virial,
                                  float* atomic_energy,
                                  float* atomic_virial) {
  compute_potential<float>(dp, nframes, natoms, coord, atype, cell, fparam,
                           aparam, energy, force, virial, atomic_energy,
                           atomic_virial, charge_spin);
}

void DP_DeepPotModelDeviComputeNList3(DP_DeepPotModelDevi* dp,
                                      const int nframes,
                                      const int natoms,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const double* fparam,
                                      const double* aparam,
                                      const double* charge_spin,
                                      double* energy,
                                      double* force,
                                      double* virial,
                                      double* atomic_energy,
                                      double* atomic_virial) {
  compute_potential_nlist<double>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotModelDeviComputeNListf3(DP_DeepPotModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const float* fparam,
                                       const float* aparam,
                                       const float* charge_spin,
                                       double* energy,
                                       float* force,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial) {
  compute_potential_nlist<float>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinModelDeviComputeNListf2(DP_DeepSpinModelDevi* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const float* spin,
                                        const int* atype,
                                        const float* cell,
                                        const int nghost,
                                        const DP_Nlist* nlist,
                                        const int ago,
                                        const float* fparam,
                                        const float* aparam,
                                        double* energy,
                                        float* force,
                                        float* force_mag,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial) {
  compute_spin_nlist<float>(dp, nframes, natoms, coord, spin, atype, cell,
                            nghost, nlist, ago, fparam, aparam, energy, force,
                            force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinModelDeviCompute3(DP_DeepSpinModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const double* coord,
                                  const double* spin,
                                  const int* atype,
                                  const double* cell,
                                  const double* fparam,
                                  const double* aparam,
                                  const double* charge_spin,
                                  double* energy,
                                  double* force,
                                  double* force_mag,
                                  double* virial,
                                  double* atomic_energy,
                                  double* atomic_virial) {
  compute_spin<double>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                       aparam, energy, force, force_mag, virial, atomic_energy,
                       atomic_virial, charge_spin);
}

void DP_DeepSpinModelDeviComputef3(DP_DeepSpinModelDevi* dp,
                                   const int nframes,
                                   const int natoms,
                                   const float* coord,
                                   const float* spin,
                                   const int* atype,
                                   const float* cell,
                                   const float* fparam,
                                   const float* aparam,
                                   const float* charge_spin,
                                   double* energy,
                                   float* force,
                                   float* force_mag,
                                   float* virial,
                                   float* atomic_energy,
                                   float* atomic_virial) {
  compute_spin<float>(dp, nframes, natoms, coord, spin, atype, cell, fparam,
                      aparam, energy, force, force_mag, virial, atomic_energy,
                      atomic_virial, charge_spin);
}

void DP_DeepSpinModelDeviComputeNList3(DP_DeepSpinModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const double* spin,
                                       const int* atype,
                                       const double* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const double* fparam,
                                       const double* aparam,
                                       const double* charge_spin,
                                       double* energy,
                                       double* force,
                                       double* force_mag,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial) {
  compute_spin_nlist<double>(dp, nframes, natoms, coord, spin, atype, cell,
                             nghost, nlist, ago, fparam, aparam, energy, force,
                             force_mag, virial, atomic_energy, atomic_virial,
                             charge_spin);
}

void DP_DeepSpinModelDeviComputeNListf3(DP_DeepSpinModelDevi* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const float* spin,
                                        const int* atype,
                                        const float* cell,
                                        const int nghost,
                                        const DP_Nlist* nlist,
                                        const int ago,
                                        const float* fparam,
                                        const float* aparam,
                                        const float* charge_spin,
                                        double* energy,
                                        float* force,
                                        float* force_mag,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial) {
  compute_spin_nlist<float>(dp, nframes, natoms, coord, spin, atype, cell,
                            nghost, nlist, ago, fparam, aparam, energy, force,
                            force_mag, virial, atomic_energy, atomic_virial,
                            charge_spin);
}

// base model methods
const char* DP_DeepBaseModelGetTypeMap(DP_DeepBaseModel* dpbase) {
  return query<const char*>(dpbase, nullptr, [&] {
    std::string type_map;
    dpbase->model().get_type_map(type_map);
    return copy_type_map(type_map);
  });
}

const char* DP_DeepBaseModelGetCitationKey(const DP_DeepBaseModel* dpbase,
                                           size_t index) {
  return query<const char*>(dpbase, nullptr, [&] {
    const auto& keys = dpbase->model().get_citation_keys();
    return index < keys.size() ? keys[index].c_str() : nullptr;
  });
}

double DP_DeepBaseModelGetCutoff(DP_DeepBaseModel* dpbase) {
  return query(dpbase, 0.0, [&] { return dpbase->model().cutoff(); });
}

int DP_DeepBaseModelGetNumbTypes(DP_DeepBaseModel* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().numb_types(); });
}

int DP_DeepBaseModelGetNumbTypesSpin(DP_DeepBaseModel* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().numb_types_spin(); });
}

int DP_DeepBaseModelGetDimFParam(DP_DeepBaseModel* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().dim_fparam(); });
}

int DP_DeepBaseModelGetDimAParam(DP_DeepBaseModel* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().dim_aparam(); });
}

bool DP_DeepBaseModelIsAParamNAll(DP_DeepBaseModel* dpbase) {
  return query(dpbase, false, [&] { return dpbase->model().is_aparam_nall(); });
}

bool DP_DeepBaseModelHasDefaultFParam(DP_DeepBaseModel* dpbase) {
  return query(dpbase, false,
               [&] { return dpbase->model().has_default_fparam(); });
}

bool DP_DeepBaseModelRequiresGlobalNatoms(DP_DeepBaseModel* dpbase) {
  return query(dpbase, false,
               [&] { return dpbase->model().requires_global_natoms(); });
}

void DP_DeepBaseModelSetGlobalNatoms(DP_DeepBaseModel* dpbase, int64_t count) {
  invoke(dpbase, [&] { dpbase->model().set_global_natoms(count); });
}

const char* DP_DeepBaseModelCheckOK(DP_DeepBaseModel* dpbase) {
  return check_status(dpbase);
}

double DP_DeepBaseModelDeviGetCutoff(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, 0.0, [&] { return dpbase->model().cutoff(); });
}

int DP_DeepBaseModelDeviGetNumbTypes(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().numb_types(); });
}

int DP_DeepBaseModelDeviGetNumbTypesSpin(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().numb_types_spin(); });
}

int DP_DeepBaseModelDeviGetDimFParam(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().dim_fparam(); });
}

int DP_DeepBaseModelDeviGetDimAParam(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, 0, [&] { return dpbase->model().dim_aparam(); });
}

bool DP_DeepBaseModelDeviIsAParamNAll(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, false, [&] { return dpbase->model().is_aparam_nall(); });
}

bool DP_DeepBaseModelDeviHasDefaultFParam(DP_DeepBaseModelDevi* dpbase) {
  return query(dpbase, false,
               [&] { return dpbase->model().has_default_fparam(); });
}

const char* DP_DeepBaseModelDeviCheckOK(DP_DeepBaseModelDevi* dpbase) {
  return check_status(dpbase);
}

// DeepPot methods
const char* DP_DeepPotGetTypeMap(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetTypeMap(DP_DeepPotGetBase(dp));
}

double DP_DeepPotGetCutoff(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetCutoff(DP_DeepPotGetBase(dp));
}

int DP_DeepPotGetNumbTypes(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetNumbTypes(DP_DeepPotGetBase(dp));
}

int DP_DeepPotGetNumbTypesSpin(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetNumbTypesSpin(DP_DeepPotGetBase(dp));
}

int DP_DeepPotGetDimFParam(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetDimFParam(DP_DeepPotGetBase(dp));
}

int DP_DeepPotGetDimAParam(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetDimAParam(DP_DeepPotGetBase(dp));
}

int DP_DeepPotGetDimChgSpin(DP_DeepPot* dp) {
  return query(dp, 0, [&] { return dp->dp.dim_chg_spin(); });
}

void DP_DeepPotSetChargeSpin(DP_DeepPot* dp,
                             const double* charge_spin,
                             const int numb_chg_spin) {
  set_charge_spin(dp, charge_spin, numb_chg_spin);
}

int DP_DeepSpinGetDimChgSpin(DP_DeepSpin* dp) {
  return query(dp, 0, [&] { return dp->dp.dim_chg_spin(); });
}

void DP_DeepSpinSetChargeSpin(DP_DeepSpin* dp,
                              const double* charge_spin,
                              const int numb_chg_spin) {
  set_charge_spin(dp, charge_spin, numb_chg_spin);
}

bool DP_DeepPotIsAParamNAll(DP_DeepPot* dp) {
  return DP_DeepBaseModelIsAParamNAll(DP_DeepPotGetBase(dp));
}

bool DP_DeepPotHasDefaultFParam(DP_DeepPot* dp) {
  return DP_DeepBaseModelHasDefaultFParam(DP_DeepPotGetBase(dp));
}

const char* DP_DeepPotCheckOK(DP_DeepPot* dp) {
  return DP_DeepBaseModelCheckOK(DP_DeepPotGetBase(dp));
}

double DP_DeepPotModelDeviGetCutoff(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetCutoff(DP_DeepPotModelDeviGetBase(dp));
}

int DP_DeepPotModelDeviGetNumbTypes(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypes(DP_DeepPotModelDeviGetBase(dp));
}

int DP_DeepPotModelDeviGetNumbTypesSpin(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypesSpin(DP_DeepPotModelDeviGetBase(dp));
}

int DP_DeepPotModelDeviGetDimFParam(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimFParam(DP_DeepPotModelDeviGetBase(dp));
}

int DP_DeepPotModelDeviGetDimAParam(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimAParam(DP_DeepPotModelDeviGetBase(dp));
}

int DP_DeepPotModelDeviGetDimChgSpin(DP_DeepPotModelDevi* dp) {
  return query(dp, 0, [&] { return dp->dp.dim_chg_spin(); });
}

bool DP_DeepPotModelDeviHasLongRange(DP_DeepPotModelDevi* dp) {
  return query(dp, false, [&] { return dp->dp.has_long_range(); });
}

void DP_DeepPotModelDeviSetChargeSpin(DP_DeepPotModelDevi* dp,
                                      const double* charge_spin,
                                      const int numb_chg_spin) {
  set_charge_spin(dp, charge_spin, numb_chg_spin);
}

bool DP_DeepPotModelDeviIsAParamNAll(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviIsAParamNAll(DP_DeepPotModelDeviGetBase(dp));
}

bool DP_DeepPotModelDeviHasDefaultFParam(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviHasDefaultFParam(DP_DeepPotModelDeviGetBase(dp));
}

const char* DP_DeepPotModelDeviCheckOK(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviCheckOK(DP_DeepPotModelDeviGetBase(dp));
}

// DeepSpin methods
const char* DP_DeepSpinGetTypeMap(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetTypeMap(DP_DeepSpinGetBase(dp));
}

double DP_DeepSpinGetCutoff(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetCutoff(DP_DeepSpinGetBase(dp));
}

int DP_DeepSpinGetNumbTypes(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetNumbTypes(DP_DeepSpinGetBase(dp));
}

int DP_DeepSpinGetNumbTypesSpin(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetNumbTypesSpin(DP_DeepSpinGetBase(dp));
}

int DP_DeepSpinGetUseSpin(DP_DeepSpin* dp, int* flags, int capacity) {
  return query(dp, -1, [&] {
    const auto values = dp->dp.get_use_spin();
    if (capacity < 0 || values.size() > static_cast<size_t>(capacity)) {
      throw deepmd::deepmd_exception(
          "Magnetic-type flags require capacity of at least " +
          std::to_string(values.size()) + ". Got " + std::to_string(capacity) +
          ".");
    }
    if (!values.empty()) {
      if (!flags) {
        throw deepmd::deepmd_exception("Provide a non-null buffer for " +
                                       std::to_string(values.size()) +
                                       " magnetic-type flags.");
      }
      std::copy(values.begin(), values.end(), flags);
    }
    return static_cast<int>(values.size());
  });
}

int DP_DeepSpinGetDimFParam(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetDimFParam(DP_DeepSpinGetBase(dp));
}

int DP_DeepSpinGetDimAParam(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetDimAParam(DP_DeepSpinGetBase(dp));
}

bool DP_DeepSpinIsAParamNAll(DP_DeepSpin* dp) {
  return DP_DeepBaseModelIsAParamNAll(DP_DeepSpinGetBase(dp));
}

bool DP_DeepSpinHasDefaultFParam(DP_DeepSpin* dp) {
  return DP_DeepBaseModelHasDefaultFParam(DP_DeepSpinGetBase(dp));
}

const char* DP_DeepSpinCheckOK(DP_DeepSpin* dp) {
  return DP_DeepBaseModelCheckOK(DP_DeepSpinGetBase(dp));
}

double DP_DeepSpinModelDeviGetCutoff(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetCutoff(DP_DeepSpinModelDeviGetBase(dp));
}

int DP_DeepSpinModelDeviGetNumbTypes(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypes(DP_DeepSpinModelDeviGetBase(dp));
}

int DP_DeepSpinModelDeviGetNumbTypesSpin(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypesSpin(DP_DeepSpinModelDeviGetBase(dp));
}

int DP_DeepSpinModelDeviGetDimFParam(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimFParam(DP_DeepSpinModelDeviGetBase(dp));
}

int DP_DeepSpinModelDeviGetDimAParam(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimAParam(DP_DeepSpinModelDeviGetBase(dp));
}

int DP_DeepSpinModelDeviGetDimChgSpin(DP_DeepSpinModelDevi* dp) {
  return query(dp, 0, [&] { return dp->dp.dim_chg_spin(); });
}

void DP_DeepSpinModelDeviSetChargeSpin(DP_DeepSpinModelDevi* dp,
                                       const double* charge_spin,
                                       const int numb_chg_spin) {
  set_charge_spin(dp, charge_spin, numb_chg_spin);
}

bool DP_DeepSpinModelDeviIsAParamNAll(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviIsAParamNAll(DP_DeepSpinModelDeviGetBase(dp));
}

bool DP_DeepSpinModelDeviHasDefaultFParam(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviHasDefaultFParam(DP_DeepSpinModelDeviGetBase(dp));
}

const char* DP_DeepSpinModelDeviCheckOK(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviCheckOK(DP_DeepSpinModelDeviGetBase(dp));
}

DP_DeepTensor* DP_NewDeepTensor(const char* model) {
  return DP_NewDeepTensorWithParam(model, 0, nullptr);
}

DP_DeepTensor* DP_NewDeepTensorWithParam(const char* model,
                                         int gpu_rank,
                                         const char* reserved) {
  return make_handle<DP_DeepTensor>([&](DP_DeepTensor& handle) {
    if (!model || (reserved && *reserved)) {
      throw deepmd::deepmd_exception(
          "Expected a .pt2 model path and an empty reserved argument.");
    }
    handle.model.init(model, gpu_rank);
  });
}

void DP_DeleteDeepTensor(DP_DeepTensor* dt) { delete dt; }

const char* DP_DeepTensorCheckOK(DP_DeepTensor* dt) { return check_status(dt); }

const char* DP_DeepTensorGetTypeMap(DP_DeepTensor* dt) {
  return query<const char*>(dt, nullptr, [&] {
    std::string names;
    if (dt->ready) {
      dt->model.get_type_map(names);
    }
    return copy_type_map(names);
  });
}

double DP_DeepTensorGetCutoff(DP_DeepTensor* dt) {
  return query(dt, 0.0, [&] { return dt->ready ? dt->model.cutoff() : 0.0; });
}

int DP_DeepTensorGetNumbTypes(DP_DeepTensor* dt) {
  return query(dt, 0, [&] { return dt->ready ? dt->model.numb_types() : 0; });
}

int DP_DeepTensorGetOutputDim(DP_DeepTensor* dt) {
  return query(dt, 0, [&] { return dt->ready ? dt->model.output_dim() : 0; });
}

int DP_DeepTensorGetNumbSelTypes(DP_DeepTensor* dt) {
  return query(dt, 0, [&] {
    return dt->ready ? static_cast<int>(dt->model.sel_types().size()) : 0;
  });
}

int* DP_DeepTensorGetSelTypes(DP_DeepTensor* dt) {
  return query<int*>(dt, nullptr, [&] {
    return dt->ready ? const_cast<int*>(dt->model.sel_types().data()) : nullptr;
  });
}

void DP_DeleteDouble(double* data) { delete[] data; }
void DP_DeleteFloat(float* data) { delete[] data; }

void DP_DeepTensorComputeTensor(DP_DeepTensor* dt,
                                int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                double** atomic,
                                int* size) {
  compute_tensor<double>(dt, natoms, coord, atype, cell, 0, nullptr, nullptr,
                         nullptr, nullptr, atomic, nullptr, size);
}

void DP_DeepTensorComputeTensorf(DP_DeepTensor* dt,
                                 int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 float** atomic,
                                 int* size) {
  compute_tensor<float>(dt, natoms, coord, atype, cell, 0, nullptr, nullptr,
                        nullptr, nullptr, atomic, nullptr, size);
}

void DP_DeepTensorComputeTensorNList(DP_DeepTensor* dt,
                                     int natoms,
                                     const double* coord,
                                     const int* atype,
                                     const double* cell,
                                     int nghost,
                                     const DP_Nlist* list,
                                     double** atomic,
                                     int* size) {
  compute_tensor<double>(dt, natoms, coord, atype, cell, nghost, list, nullptr,
                         nullptr, nullptr, atomic, nullptr, size, true);
}

void DP_DeepTensorComputeTensorNListf(DP_DeepTensor* dt,
                                      int natoms,
                                      const float* coord,
                                      const int* atype,
                                      const float* cell,
                                      int nghost,
                                      const DP_Nlist* list,
                                      float** atomic,
                                      int* size) {
  compute_tensor<float>(dt, natoms, coord, atype, cell, nghost, list, nullptr,
                        nullptr, nullptr, atomic, nullptr, size, true);
}

void DP_DeepTensorCompute(DP_DeepTensor* dt,
                          int natoms,
                          const double* coord,
                          const int* atype,
                          const double* cell,
                          double* global_tensor,
                          double* force,
                          double* virial,
                          double** atomic,
                          double* atom_virial,
                          int* size) {
  compute_tensor<double>(dt, natoms, coord, atype, cell, 0, nullptr,
                         global_tensor, force, virial, atomic, atom_virial,
                         size);
}

void DP_DeepTensorComputef(DP_DeepTensor* dt,
                           int natoms,
                           const float* coord,
                           const int* atype,
                           const float* cell,
                           float* global_tensor,
                           float* force,
                           float* virial,
                           float** atomic,
                           float* atom_virial,
                           int* size) {
  compute_tensor<float>(dt, natoms, coord, atype, cell, 0, nullptr,
                        global_tensor, force, virial, atomic, atom_virial,
                        size);
}

void DP_DeepTensorComputeNList(DP_DeepTensor* dt,
                               int natoms,
                               const double* coord,
                               const int* atype,
                               const double* cell,
                               int nghost,
                               const DP_Nlist* list,
                               double* global_tensor,
                               double* force,
                               double* virial,
                               double** atomic,
                               double* atom_virial,
                               int* size) {
  compute_tensor<double>(dt, natoms, coord, atype, cell, nghost, list,
                         global_tensor, force, virial, atomic, atom_virial,
                         size, true);
}

void DP_DeepTensorComputeNListf(DP_DeepTensor* dt,
                                int natoms,
                                const float* coord,
                                const int* atype,
                                const float* cell,
                                int nghost,
                                const DP_Nlist* list,
                                float* global_tensor,
                                float* force,
                                float* virial,
                                float** atomic,
                                float* atom_virial,
                                int* size) {
  compute_tensor<float>(dt, natoms, coord, atype, cell, nghost, list,
                        global_tensor, force, virial, atomic, atom_virial, size,
                        true);
}

const char* DP_GetSummary(const char* prefix) {
  try {
    return copy_string(deepmd::get_summary(prefix ? prefix : ""));
  } catch (...) {
    return nullptr;
  }
}

void DP_PrintSummary(const char* c_pre) {
  try {
    deepmd::print_summary(c_pre ? c_pre : "");
  } catch (...) {
  }
}

const char* DP_ReadFileToChar(const char* c_model) {
  return DP_ReadFileToChar2(c_model, nullptr);
}

const char* DP_ReadFileToChar2(const char* c_model, int* size) {
  try {
    if (!c_model) {
      throw deepmd::deepmd_exception("Expected a file path.");
    }
    std::string contents;
    deepmd::read_file_to_string(c_model, contents);
    if (size && contents.size() >
                    static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw deepmd::deepmd_exception("File exceeds the C API size limit.");
    }
    const char* output = copy_string(contents);
    if (!output) {
      if (size) {
        *size = 0;
      }
      return nullptr;
    }
    if (size) {
      *size = static_cast<int>(contents.size());
    }
    return output;
  } catch (const std::exception& error) {
    return read_file_error(error.what(), size);
  } catch (...) {
    return read_file_error("Unknown C++ exception.", size);
  }
}

void DP_SelectByType(const int natoms,
                     const int* atype,
                     const int nghost,
                     const int nsel_type,
                     const int* sel_type,
                     int* fwd_map,
                     int* nreal,
                     int* bkw_map,
                     int* nghost_real) {
  if (natoms < 0 || nghost < 0 || nghost > natoms || nsel_type < 0 ||
      (natoms > 0 && !atype) || (nsel_type > 0 && !sel_type)) {
    if (nreal) {
      *nreal = 0;
    }
    if (nghost_real) {
      *nghost_real = 0;
    }
    return;
  }
  try {
    const auto atype_ = input_values(atype, static_cast<std::size_t>(natoms));
    const auto sel_type_ =
        input_values(sel_type, static_cast<std::size_t>(nsel_type));
    std::vector<int> fwd_map_, bkw_map_;
    int nghost_real_ = 0;
    deepmd::select_by_type(fwd_map_, bkw_map_, nghost_real_, atype_, nghost,
                           sel_type_);
    if (fwd_map) {
      std::copy(fwd_map_.begin(), fwd_map_.end(), fwd_map);
    }
    if (bkw_map) {
      std::copy(bkw_map_.begin(), bkw_map_.end(), bkw_map);
    }
    if (nreal) {
      *nreal = static_cast<int>(bkw_map_.size());
    }
    if (nghost_real) {
      *nghost_real = nghost_real_;
    }
  } catch (...) {
    if (nreal) {
      *nreal = 0;
    }
    if (nghost_real) {
      *nghost_real = 0;
    }
  }
}

void DP_SelectMapInt(const int* in,
                     const int* fwd_map,
                     const int stride,
                     const int nall1,
                     const int nall2,
                     int* out) {
  if (stride <= 0 || nall1 < 0 || nall2 < 0 ||
      (nall1 > 0 && (!in || !fwd_map)) || (nall2 > 0 && !out)) {
    return;
  }
  for (int i = 0; i < nall1; ++i) {
    if (fwd_map[i] >= nall2) {
      return;
    }
  }
  try {
    const auto in_ = input_values(
        in, static_cast<std::size_t>(stride) * static_cast<std::size_t>(nall1));
    const auto fwd_map_ =
        input_values(fwd_map, static_cast<std::size_t>(nall1));
    std::vector<int> out_(static_cast<std::size_t>(stride) *
                          static_cast<std::size_t>(nall2));
    deepmd::select_map(out_, in_, fwd_map_, stride);
    if (out) {
      std::copy(out_.begin(), out_.end(), out);
    }
  } catch (...) {
  }
}

void DP_DeleteChar(const char* c_str) { delete[] c_str; }

}  // extern "C"
