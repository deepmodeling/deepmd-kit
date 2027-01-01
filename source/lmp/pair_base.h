// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LAMMPS_VERSION_NUMBER
#error Please define LAMMPS_VERSION_NUMBER to yyyymmdd
#endif

#ifndef LMP_PAIR_NNP_BASE_H
#define LMP_PAIR_NNP_BASE_H

#include "pair.h"
#ifdef DP_USE_CXX_API
#ifdef LMPPLUGIN
#include "DeepBaseModel.h"
#else
#include "deepmd/DeepBaseModel.h"
#endif
namespace deepmd_compat = deepmd;
#else
#ifdef LMPPLUGIN
#include "deepmd.hpp"
#else
#include "deepmd/deepmd.hpp"
#endif
namespace deepmd_compat = deepmd::hpp;
#endif
#include <iostream>
#include <map>

#include "brick_neighbor_list.h"
#include "global_atom_count.h"
#include "model_deviation.h"
#include "neighbor.h"
#define FLOAT_PREC double

namespace LAMMPS_NS {
void prepare_parameter_computes(LAMMPS* lmp);
void invoke_parameter_compute(LAMMPS* lmp, Compute* compute, int output);
void make_fparam_from_compute(LAMMPS* lmp,
                              const std::string& compute_fparam_id,
                              int dim_fparam,
                              std::vector<double>& fparam);
void make_fparam_from_fix(LAMMPS* lmp,
                          const std::string& fix_fparam_id,
                          int dim_fparam,
                          int fix_fparam_index,
                          std::vector<double>& fparam);
void make_aparam_from_compute(LAMMPS* lmp,
                              const std::string& compute_aparam_id,
                              int dim_aparam,
                              std::vector<double>& aparam);

void make_aparam_from_fix(LAMMPS* lmp,
                          const std::string& id,
                          int dim_aparam,
                          std::vector<double>& aparam);

class PairDeepBaseModel : public Pair {
 public:
  enum class ModelStyle { DeepMD, DeepSpin, DPA4Spin };
  PairDeepBaseModel(class LAMMPS*, ModelStyle);
  virtual ~PairDeepBaseModel() override;
  void* extract(const char*, int&) override;
  void init_style() override;
  double memory_usage() override;
  void write_restart(FILE*) override;
  void read_restart(FILE*) override;
  double init_one(int i, int j) override;
  void print_summary(const std::string pre) const;
  int get_node_rank();
  void cum_sum(std::map<int, int>&, std::map<int, int>&);
  int get_dim_fparam() const { return dim_fparam; }

  std::string get_file_content(const std::string& model);
  std::vector<std::string> get_file_content(
      const std::vector<std::string>& models);
  std::vector<std::string> type_names;
  double ener_unit_cvt_factor, dist_unit_cvt_factor, force_unit_cvt_factor;

 protected:
  using Keyword = bool (*)(const std::string&);
  const ModelStyle model_style;
  virtual int model_device() { return get_node_rank(); }
  Keyword keywords() const;
  void reset_options();
  virtual void parse_options(int narg, char** arg, int iarg, Keyword is_key);
  void print_settings(const std::vector<std::string>& models,
                      int numb_types) const;
  void set_coefficients(int narg, char** arg);
  void map_types(const std::vector<std::string>& model_types);
  virtual void allocate();
  double** scale;
  double cutoff;
  int numb_types_spin;
  GlobalAtomCount global_atoms;
  // An explicit frame parameter replaces only the frame source.
  std::vector<double> step_parameters(bool override_frame = false);

  // Options, outputs and file of the deviation of the ensemble of models.
  ModelDeviation model_deviation;
  int dim_fparam;
  int dim_aparam;
  int dim_chg_spin;
  bool is_restart;
  std::vector<double> virtual_len;
  std::vector<double> spin_norm;
  // for spin systems, search new index of atoms by their old index
  std::map<int, int> new_idx_map;
  std::map<int, int> old_idx_map;
  std::vector<double> fparam;
  std::vector<double> aparam;
  std::vector<double> charge_spin;

  std::string compute_fparam_id, fix_fparam_id;
  std::string compute_aparam_id, fix_aparam_id;
  int fix_fparam_index = -1;

  void parse_spin_vector_option(std::vector<double>& values,
                                const std::string& option,
                                int& iarg,
                                int narg,
                                char** arg,
                                bool (*is_key)(const std::string&));

  void make_ttm_fparam(std::vector<double>& fparam);

  void make_ttm_aparam(std::vector<double>& dparam);
  std::string ttm_fix_id;
  // pair_coeff persists across pair_style commands. Only these resolved
  // indices depend on the currently loaded model.
  std::vector<int> type_idx_map;
};

}  // namespace LAMMPS_NS

void make_uniform_aparam(std::vector<double>& daparam,
                         const std::vector<double>& aparam,
                         const int& nlocal);

#endif
