// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <map>
#include <memory>

#include "DeepSpin.h"

namespace deepmd::ptexpt {
class ModelPackage;
struct ProgramMetadata;
class TempFile;
}  // namespace deepmd::ptexpt

namespace torch::inductor {
class AOTIModelPackageLoader;
}

namespace deepmd {
/**
 * @brief Virtual-site spin inference with an AOTInductor graph program.
 **/
class DeepSpinPTExpt : public DeepSpinBackend {
 public:
  explicit DeepSpinPTExpt(ptexpt::ModelPackage& package);
  ~DeepSpinPTExpt() override;

 private:
  friend class ptexpt::ModelPackage;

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
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin,
               const bool atomic);
  /// Evaluate a complete frame, folding periodic images onto their owners.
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
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin,
               const bool atomic);

 public:
  double cutoff() const override { return rcut; }
  int numb_types() const override { return ntypes; }
  int numb_types_spin() const override { return ntypes_spin; }
  int dim_fparam() const override { return dfparam; }
  int dim_aparam() const override { return daparam; }
  int dim_chg_spin() const override { return dchgspin; }
  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   *
   * It becomes the condition of every later forward pass that is not given
   * one explicitly.  This backend serves models whose lower reads the
   * condition as an ordinary input, so that stored value is the whole
   * mechanism.
   *
   * @param[in] charge_spin The condition, of length ``dim_chg_spin()``.
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) override;
  void get_type_map(std::string& type_map) override;
  bool is_aparam_nall() const override { return false; }
  std::vector<bool> get_use_spin() const override { return use_spin_; }
  bool has_default_fparam() const override { return has_default_fparam_; }

  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;

 private:
  int ntypes;
  int ntypes_spin;
  int dfparam;
  int daparam;
  int dchgspin;
  bool has_default_fparam_;
  std::vector<double> default_fparam_;
  std::vector<double> default_chg_spin_;
  /** Half-open row range of each charge-state value, from the archive. */
  std::vector<std::pair<double, double> > chg_spin_table_ranges_;
  std::vector<bool> use_spin_;
  double rcut;
  int gpu_id;
  bool gpu_enabled;
  std::vector<std::string> type_map;
  std::vector<std::string> output_keys;
  std::unique_ptr<const ptexpt::ProgramMetadata> program_;
  // Only candidate indices and image owners persist between rebuilds.
  at::Tensor edge_index_tensor, edge_index_ext_tensor, owner_tensor_;
  at::Tensor pair_exclude_table_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
  // Per-species displacement factors for the two-site neighbor search.
  torch::Tensor virtual_scale_;
  std::unique_ptr<deepmd::ptexpt::TempFile> with_comm_tempfile_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> with_comm_loader;
};

}  // namespace deepmd
