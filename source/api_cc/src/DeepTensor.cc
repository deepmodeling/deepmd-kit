// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepTensor.h"

#include "Runtime.h"
#include "TensorBackend.h"

namespace deepmd {

DeepTensor::DeepTensor(const std::string& model, int gpu_rank) {
  init(model, gpu_rank);
}

void DeepTensor::init(const std::string& model, int gpu_rank) {
  if (backend_) {
    throw deepmd_exception("DeepTensor is already initialized.");
  }
  backend_ = model_runtime(model, {}).load_tensor(model, gpu_rank);
}

DeepTensorBackend& DeepTensor::backend() const {
  if (!backend_) {
    throw deepmd_exception("Initialize DeepTensor with a .pt2 model first.");
  }
  return *backend_;
}

double DeepTensor::cutoff() const { return backend().cutoff; }
int DeepTensor::numb_types() const { return backend().types.size(); }
int DeepTensor::output_dim() const { return backend().width; }

const std::vector<int>& DeepTensor::sel_types() const {
  return backend().types;
}

void DeepTensor::get_type_map(std::string& type_map) const {
  type_map = backend().type_map;
}

void DeepTensor::print_summary(const std::string& prefix) const {
  deepmd::print_summary(prefix);
}

template <typename T>
void DeepTensor::evaluate_frame(detail::TensorOutputs<T> output,
                                const std::vector<T>& coord,
                                const std::vector<int>& atype,
                                const std::vector<T>& box,
                                int nghost,
                                const InputNlist* list) {
  backend().evaluate(output, {coord, atype, box, nghost, list});
}

template void DeepTensor::evaluate_frame(detail::TensorOutputs<double>,
                                         const std::vector<double>&,
                                         const std::vector<int>&,
                                         const std::vector<double>&,
                                         int,
                                         const InputNlist*);
template void DeepTensor::evaluate_frame(detail::TensorOutputs<float>,
                                         const std::vector<float>&,
                                         const std::vector<int>&,
                                         const std::vector<float>&,
                                         int,
                                         const InputNlist*);
}  // namespace deepmd
