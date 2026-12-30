// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "DeepTensor.h"

namespace deepmd {

template <typename T>
struct TensorFrame {
  const std::vector<T>& coord;
  const std::vector<int>& atype;
  const std::vector<T>& box;
  int nghost;
  const InputNlist* list;
};

class DeepTensorBackend {
 public:
  virtual ~DeepTensorBackend() = default;
  virtual void evaluate(detail::TensorOutputs<double> output,
                        const TensorFrame<double>& frame) = 0;
  virtual void evaluate(detail::TensorOutputs<float> output,
                        const TensorFrame<float>& frame) = 0;

  double cutoff;
  int width;
  std::vector<int> types;
  std::string type_map;
};

namespace runtime {
class ModelPackage;
std::shared_ptr<DeepTensorBackend> load_tensor(ModelPackage& package);
}  // namespace runtime
}  // namespace deepmd
