// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include "model/SpinModel.h"

namespace deepmd::runtime {

/**
 * @brief Virtual-site spin inference with an AOTInductor graph program.
 **/
class VirtualSpinModel final : public SpinModel<VirtualSpinModel> {
 public:
  explicit VirtualSpinModel(ModelPackage& package);

 private:
  friend class SpinModel<VirtualSpinModel>;

  template <typename T>
  void compute_external(FrameResults<T> output,
                        const FrameInputs<T>& input,
                        int nghost,
                        const InputNlist& list,
                        int ago);

  template <typename T>
  void compute_frame(FrameResults<T> output, const FrameInputs<T>& input);

  template <typename Frame, typename T>
  EnergyOutputs run_graph(Frame& frame,
                          int count,
                          const std::vector<int>& image_rows,
                          const at::Tensor& index,
                          const at::Tensor& source_ext,
                          const at::Tensor& owners,
                          const FrameInputs<T>& input,
                          const std::vector<T>& aparam,
                          const std::vector<at::Tensor>& comm,
                          const std::vector<std::int64_t>* shift_rank);

  // Per-species displacement factors for the two-site neighbor search.
  torch::Tensor virtual_scale_;
};

extern template class SpinModel<VirtualSpinModel>;

}  // namespace deepmd::runtime
