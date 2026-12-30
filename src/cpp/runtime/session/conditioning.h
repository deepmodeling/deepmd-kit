// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "errors.h"
#include "session/archive.h"

namespace deepmd::runtime {

template <typename T>
void check_fparam_size(const std::vector<T>& input,
                       const std::vector<double>& defaults,
                       int width) {
  const auto size = input.empty() ? defaults.size() : input.size();
  if (size != static_cast<std::size_t>(width)) {
    throw deepmd_exception(
        "fparam holds " + std::to_string(size) +
        " values but the model expects dim_fparam=" + std::to_string(width) +
        ". Provide fparam explicitly or freeze the model with a default.");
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

  void append(std::vector<torch::Tensor>& inputs,
              const torch::Tensor& local) const {
    inputs.push_back(local.numel() == 1 ? slot_ : local);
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

/**
 * @brief Validate a charge/spin condition supplied with an inference call.
 *
 * The condition holds either one frame's values, broadcast to every frame, or
 * one set per frame. Whether a call may name a condition of its own depends
 * on how the model receives it. A lower that reads the condition as an
 * ordinary input takes a different one on every call. A model whose condition
 * instead lives in the constants of its compiled tables, and a backend that
 * marshals only the condition in force, both serve one state at a time; there
 * a supplied condition can only restate the state in force, and anything else
 * is rejected rather than silently ignored.
 *
 * @param[in] charge_spin The condition supplied by the caller. Empty selects
 *   the state in force and is always accepted.
 * @param[in] nframes Number of frames the call evaluates.
 * @param[in] settable_chg_spin Width of a charge state the model accepts.
 * @param[in] applied_per_call Whether the call marshals the condition into
 *   the forward pass instead of serving the state in force.
 * @param[in] installed The state in force, of width ``settable_chg_spin``.
 * @param[in] ranges Half-open row range of each value, from the archive.
 **/
inline void check_call_charge_spin(
    const std::vector<double>& charge_spin,
    const int nframes,
    const int settable_chg_spin,
    const bool applied_per_call,
    const std::vector<double>& installed,
    const std::vector<std::pair<double, double>>& ranges =
        std::vector<std::pair<double, double>>()) {
  if (charge_spin.empty()) {
    return;
  }
  check_charge_spin_domain(charge_spin, ranges);
  const std::size_t width = static_cast<std::size_t>(settable_chg_spin);
  if (charge_spin.size() != width &&
      charge_spin.size() != width * static_cast<std::size_t>(nframes)) {
    throw deepmd::deepmd_exception(
        "charge_spin has " + std::to_string(charge_spin.size()) +
        " values but the model expects dim_chg_spin=" +
        std::to_string(settable_chg_spin) + " (per frame) or " +
        std::to_string(settable_chg_spin * nframes) + " (for " +
        std::to_string(nframes) + " frames).");
  }
  if (applied_per_call) {
    return;
  }
  if (installed.size() != width) {
    throw deepmd::deepmd_exception(
        "the model serves one charge/spin state at a time but holds none of "
        "the " +
        std::to_string(settable_chg_spin) + " values it accepts.");
  }
  // Charge and multiplicity are integer-valued categorical indices carried as
  // double, so a condition either is the state in force or is not.
  for (std::size_t ii = 0; ii < charge_spin.size(); ++ii) {
    if (charge_spin[ii] != installed[ii % width]) {
      throw deepmd::deepmd_exception(
          "the charge/spin condition supplied with this call differs from "
          "the state the model serves. This model serves one state at a "
          "time, held in the constants of its compiled tables or fixed for "
          "the whole run, so the state must be chosen with set_charge_spin "
          "before inference rather than named per call.");
    }
  }
}

/**
 * @brief The frozen tables through which a compressed descriptor carries its
 * charge/spin condition, as a rebuild that can be re-run at any time.
 *
 * A compressed charge-conditioned descriptor evaluates its frame condition
 * once, when the model is frozen, into a handful of tables. Those tables
 * reach a compiled lower as module constants, so serving a different
 * condition means rebuilding them and writing them over those constants
 * rather than re-evaluating the condition on every step. The archive
 * therefore ships a second compiled artifact that performs the rebuild,
 * together with the name of the constant each of its outputs replaces.
 *
 * Every lower lifts its constants independently, so the names hold only for
 * the lower they were resolved against at freeze time. Only a compressed
 * DPA4C descriptor folds a charge state, and that family never carries
 * message passing across ranks, so an archive with a fold holds exactly one
 * lower and the question of a second set of names does not arise.
 *
 * An archive without the rebuild leaves the fold inactive. That is the
 * ordinary case: an uncompressed model reads its condition as a plain input,
 * so nothing needs rebuilding.
 */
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
          "the archive ships a charge-state fold beside a with-comm lower; "
          "the fold names the constants of one lower only, so the second "
          "would keep serving the condition it was frozen against");
    }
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
    // The rebuild consumes the condition in the (1, dim) float32 layout the
    // inference lower would receive.
    std::vector<float> state(charge_spin.begin(), charge_spin.end());
    torch::Tensor state_tensor =
        torch::from_blob(state.data(),
                         {1, static_cast<std::int64_t>(state.size())},
                         torch::TensorOptions().dtype(torch::kFloat32))
            .clone()
            .to(device);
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
  }

 private:
  ChargeStateFold() = default;

  std::vector<std::string> constants_;
  std::unique_ptr<TempFile> tempfile_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
};

}  // namespace deepmd::runtime
