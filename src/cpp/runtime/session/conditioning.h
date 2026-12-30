// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "errors.h"
#include "session/archive.h"
#include "session/layout.h"

namespace deepmd::runtime {

inline void check_parameter_width(const char* name,
                                  std::size_t size,
                                  int width) {
  if (!width && size) {
    throw deepmd_exception(std::string("This model does not accept ") + name +
                           ". Leave it empty.");
  }
}

template <typename T>
void check_fparam_size(const std::vector<T>& input,
                       const std::vector<double>& defaults,
                       int width) {
  if (input.empty()) {
    if (width && defaults.empty()) {
      throw deepmd_exception(
          "This model requires fparam. Provide " + std::to_string(width) +
          " values per frame or freeze the model with a default.");
    }
    return;
  }
  if (input.size() != static_cast<std::size_t>(width)) {
    throw deepmd_exception("fparam has " + std::to_string(input.size()) +
                           " values. Expected " + std::to_string(width) +
                           " for one frame.");
  }
}

// The compiled forward omits inputs of width zero.
template <typename T>
at::Tensor make_fparam_tensor(const std::vector<T>& input,
                              const std::vector<double>& defaults,
                              int width,
                              const torch::Device& device,
                              torch::ScalarType dtype = torch::kFloat64) {
  if (!width && input.empty()) {
    return {};
  }
  check_fparam_size(input, defaults, width);
  if (input.empty()) {
    return torch::from_blob(const_cast<double*>(defaults.data()), {1, width},
                            torch::kFloat64)
        .to(device, dtype);
  }
  return torch::from_blob(const_cast<T*>(input.data()), {1, width},
                          c10::CppTypeToScalarType<T>::value)
      .to(device, dtype);
}

// Each physical atom supplies one parameter row, including in a virtual-site
// graph. Ghost rows are zero and excluded by the owned-node mask.
template <typename T>
at::Tensor make_aparam_tensor(const std::vector<T>& values,
                              std::int64_t owned,
                              std::int64_t nodes,
                              std::int64_t width,
                              const torch::Device& device,
                              torch::ScalarType dtype = torch::kFloat64) {
  if (!width && values.empty()) {
    return {};
  }
  if (static_cast<std::int64_t>(values.size()) != owned * width) {
    throw deepmd_exception("aparam has " + std::to_string(values.size()) +
                           " values, but the model expects nloc * daparam = " +
                           std::to_string(owned * width) + ".");
  }
  const auto options = torch::dtype(dtype).device(device);
  if (!owned) {
    return torch::zeros({nodes, width}, options);
  }
  const auto local =
      torch::from_blob(const_cast<T*>(values.data()), {owned, width},
                       c10::CppTypeToScalarType<T>::value);
  if (nodes == owned) {
    return local.to(device, dtype);
  }
  auto padded = torch::zeros({nodes, width}, options);
  padded.narrow(0, 0, owned).copy_(local);
  return padded;
}

// A domain evaluation has one global frame. The lower always reads the
// same device slot, including after migration or a change in atom count.
// A zero slot delegates the denominator to the per-frame ownership counts.
class GlobalAtomCount {
 public:
  GlobalAtomCount(const torch::Device& device, bool neutral_requires_count)
      // A blocking copy makes the initial fallback visible even when
      // evaluation starts on a different nonblocking stream.
      : neutral_requires_count_(neutral_requires_count),
        slot_(torch::zeros({1}, torch::kInt64).to(device)) {}

  // Element-specific vacuum references can give a neutral singlet a
  // nonzero isolated-atom energy proportional to the inverse frame size.
  bool required(const std::vector<double>& condition) const {
    return neutral_requires_count_ ||
           (condition.size() == 2 &&
            (condition[0] != 0.0 || condition[1] != 1.0));
  }

  // The model waits for the last reader before changing the slot. A
  // blocking host copy publishes the count to every subsequent stream.
  void set(std::int64_t count) {
    slot_.copy_(torch::from_blob(&count, {1}, torch::kInt64));
    value_ = count;
  }

  std::int64_t value() const { return value_; }

  void append(std::vector<torch::Tensor>& inputs) const {
    inputs.push_back(slot_);
  }

 private:
  const bool neutral_requires_count_;
  torch::Tensor slot_;
  std::int64_t value_ = 0;
};

/**
 * @brief Build the charge/spin input of a lower that reads the condition.
 *
 * The artifact consumes the condition in its declared precision with shape
 * ``(1, dim_chg_spin)``. A zero width means the forward has no such slot --
 * either because the model carries no condition at all, or because
 * compression moved it into frozen tables -- so the returned tensor is
 * undefined and never marshalled.
 */
inline torch::Tensor make_chg_spin_tensor(
    const std::vector<double>& charge_spin,
    const int dim_chg_spin,
    const torch::Device& device,
    torch::ScalarType dtype = torch::kFloat64) {
  if (dim_chg_spin == 0) {
    return torch::Tensor();
  }
  if (static_cast<int>(charge_spin.size()) != dim_chg_spin) {
    throw deepmd::deepmd_exception(
        "the charge/spin condition holds " +
        std::to_string(charge_spin.size()) +
        " values but the model expects dim_chg_spin=" +
        std::to_string(dim_chg_spin) + ".");
  }
  return torch::from_blob(const_cast<double*>(charge_spin.data()),
                          {1, dim_chg_spin},
                          torch::TensorOptions().dtype(torch::kFloat64))
      .to(device, dtype, /*non_blocking=*/false, /*copy=*/true);
}

/**
 * @brief Reject a charge state that addresses no row of the model's tables.
 *
 * The gather is not bounds-checked and the index is truncated from a double,
 * so a fractional value would silently land on a neighbouring row and an
 * out-of-range value would read past the table. An archive that names no
 * ranges is left unchecked.
 *
 * @param[in] charge_spin One or more states laid out end to end.
 * @param[in] ranges Half-open row range of each value of one state.
 **/
inline void check_charge_spin_domain(
    const std::vector<double>& charge_spin,
    const std::vector<std::pair<double, double>>& ranges) {
  if (ranges.empty() || charge_spin.empty()) {
    return;
  }
  const std::size_t width = ranges.size();
  static const char* kFields[] = {"charge", "multiplicity"};
  for (std::size_t ii = 0; ii < charge_spin.size(); ++ii) {
    const std::size_t column = ii % width;
    const double value = charge_spin[ii];
    const std::string field =
        column < 2 ? kFields[column]
                   : "charge_spin value " + std::to_string(column);
    if (!std::isfinite(value) || value != std::floor(value)) {
      throw deepmd::deepmd_exception("the " + field +
                                     " indexes an embedding table row and "
                                     "must be an integer, got " +
                                     std::to_string(value));
    }
    if (value < ranges[column].first || value >= ranges[column].second) {
      throw deepmd::deepmd_exception(
          "the " + field + " must lie in [" +
          std::to_string(static_cast<long>(ranges[column].first)) + ", " +
          std::to_string(static_cast<long>(ranges[column].second)) + "), got " +
          std::to_string(static_cast<long>(value)));
    }
  }
}

// A charge update replaces named constants in the primary program. A
// separate communication program owns independent constants and cannot
// share this update. The primary program can still exchange halo features.
class ChargeStateFold {
 public:
  /**
   * @brief Load the rebuild an archive declares, if it declares one.
   *
   * The constant-name field is the archive's claim that the rebuild ships
   * with it, so an archive that declares the names and cannot supply the
   * rebuild is malformed and fails here rather than degrading silently.
   *
   * @param[in] archive Open .pt2 archive.
   * @param[in] metadata Parsed archive metadata.
   * @param[in] with_comm Whether the package includes a second lower.
   * @param[in] device Device of the inference program.
   * @return The fold, or ``nullptr`` when the archive declares none.
   **/
  static std::unique_ptr<ChargeStateFold> load(ArchiveReader& archive,
                                               const JsonValue& metadata,
                                               bool with_comm,
                                               const torch::Device& device) {
    if (!metadata.contains("charge_state_constants")) {
      return nullptr;
    }
    if (with_comm) {
      throw deepmd::deepmd_exception(
          "A charge-state fold cannot update a separate communication "
          "program. Freeze without the separate program or without folding.");
    }
    const c10::DeviceGuard guard(device);
    std::unique_ptr<ChargeStateFold> fold(new ChargeStateFold());
    fold->constants_ =
        metadata.at("charge_state_constants").get<std::vector<std::string>>();
    fold->tempfile_ = std::make_unique<TempFile>(archive, "charge_state.pt2");
    fold->loader_ = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        fold->tempfile_->path(), "model", false, 1, device.index());
    return fold;
  }

  /**
   * @brief Rebuild the tables for a condition and write them over the
   * constants of the lower.
   *
   * @param[in] charge_spin The condition.
   * @param[in] device The device the lower was loaded on.
   * @param[in,out] target The lower whose constants carry the condition.
   **/
  void apply(const std::vector<double>& charge_spin,
             const torch::Device& device,
             torch::inductor::AOTIModelPackageLoader& target) const {
    // AOTInductor copies updated device constants with cudaMemcpy on the
    // legacy default stream. Run the rebuild on that stream and synchronize it
    // before the temporary tables are released or another stream reads the
    // updated constants.
    c10::OptionalStreamGuard stream_guard;
    std::optional<c10::impl::VirtualGuardImpl> accelerator;
    std::optional<c10::Stream> default_stream;
    if (device.is_cuda()) {
      accelerator.emplace(device.type());
      default_stream = accelerator->getDefaultStream(device);
      stream_guard.reset_stream(*default_stream);
    }
    // The rebuild takes one float32 state irrespective of model precision.
    const auto state_tensor =
        make_chg_spin_tensor(charge_spin, static_cast<int>(charge_spin.size()),
                             device, torch::kFloat32);
    std::vector<torch::Tensor> tables = loader_->run({state_tensor});
    if (tables.size() != constants_.size()) {
      throw deepmd::deepmd_exception(
          "the charge-state rebuild returned " + std::to_string(tables.size()) +
          " tables but the archive names " + std::to_string(constants_.size()) +
          " constants; it cannot serve a runtime charge state");
    }
    // The tables are copied into the active constants in place, which keeps
    // their addresses and marks the constants for folding again at the next
    // run. The caller orders the update between evaluations of this model.
    std::unordered_map<std::string, torch::Tensor> updated;
    for (size_t ii = 0; ii < tables.size(); ++ii) {
      // An unnamed output belongs to a mechanism this model has disabled and
      // has no constant to reach.
      if (!constants_[ii].empty()) {
        updated.emplace(constants_[ii], tables[ii]);
      }
    }
    target.load_constants(updated, /*use_inactive=*/false,
                          /*check_full_update=*/false);
    if (default_stream) {
      accelerator->synchronizeStream(*default_stream);
    }
  }

 private:
  ChargeStateFold() = default;

  std::vector<std::string> constants_;
  std::unique_ptr<TempFile> tempfile_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
};

}  // namespace deepmd::runtime
