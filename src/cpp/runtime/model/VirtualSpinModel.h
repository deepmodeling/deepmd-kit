// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <map>

#include "DeepSpin.h"
#include "model/EnergyModel.h"

namespace deepmd::runtime {

/**
 * @brief Virtual-site spin inference with an AOTInductor graph program.
 **/
class VirtualSpinModel final : public EnergyModel<DeepSpinBackend> {
 public:
  explicit VirtualSpinModel(ModelPackage& package);

 private:
  template <typename Frame, typename T>
  std::map<std::string, at::Tensor> run_graph(
      Frame& frame,
      int count,
      const std::vector<int>& image_rows,
      const at::Tensor& index,
      const at::Tensor& source_ext,
      const at::Tensor& owners,
      const std::vector<T>& spin,
      const std::vector<T>& fparam,
      const std::vector<T>& aparam,
      const std::vector<double>& charge_spin,
      const std::vector<at::Tensor>& comm = {});

  /// Evaluate external physical candidates, retaining ghost derivatives.
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               AtomicOutputs<VALUETYPE> atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin);
  /// Evaluate a complete frame, folding periodic images onto their owners.
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               AtomicOutputs<VALUETYPE> atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin);

 public:
  const std::vector<double>& virtual_scale() const noexcept override {
    return session_.program.virtual_scale;
  }
  std::vector<bool> get_use_spin() const override { return session_.use_spin; }

  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;

 private:
  // Only candidate indices and image owners persist between rebuilds.
  at::Tensor edge_index_tensor, edge_index_ext_tensor, owner_tensor_;
  // Per-species displacement factors for the two-site neighbor search.
  torch::Tensor virtual_scale_;
};

}  // namespace deepmd::runtime
