// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "common.h"
#include "tensor.h"

namespace deepmd {
class DeepTensorBackend;

/// Single-frame dipole and polarizability inference from a .pt2 model.
class DeepTensor : public detail::TensorCompute<DeepTensor, InputNlist> {
 public:
  DeepTensor() = default;
  explicit DeepTensor(const std::string& model, int gpu_rank = 0);
  void init(const std::string& model, int gpu_rank = 0);

  double cutoff() const;
  int numb_types() const;
  int output_dim() const;
  /// Types represented in the row layout, including zero-valued rows.
  const std::vector<int>& sel_types() const;
  void get_type_map(std::string& type_map) const;
  void print_summary(const std::string& prefix) const;

 private:
  friend class detail::TensorCompute<DeepTensor, InputNlist>;
  DeepTensorBackend& backend() const;
  std::shared_ptr<DeepTensorBackend> backend_;

  template <typename T>
  void evaluate_frame(detail::TensorOutputs<T> output,
                      const std::vector<T>& coord,
                      const std::vector<int>& atype,
                      const std::vector<T>& box,
                      int nghost,
                      const InputNlist* list);
};
}  // namespace deepmd
