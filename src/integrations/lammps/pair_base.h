// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LMP_PAIR_NNP_BASE_H
#define LMP_PAIR_NNP_BASE_H

#include <string>
#include <vector>

#include "global_atom_count.h"
#include "model_common.h"
#include "model_deviation.h"
#include "pair.h"
#include "parameter_source.h"

namespace LAMMPS_NS {

class PairDeepBaseModel : public Pair {
 public:
  enum class ModelStyle { DeepMD, DeepSpin, DPA4Spin };
  PairDeepBaseModel(class LAMMPS*, ModelStyle);
  ~PairDeepBaseModel() override;
  void* extract(const char*, int&) override;
  void init_style() override;
  void setup() override;
  double memory_usage() override;
  void write_restart(FILE*) override;
  void read_restart(FILE*) override;
  double init_one(int i, int j) override;
  int get_dim_fparam() const { return dim_fparam; }

 protected:
  const ModelStyle model_style;
  virtual int model_device() { return deepmd_node_rank(world); }
  std::vector<std::string> model_paths(int narg, char** arg) const;
  ModelDeviation::Options parse_options(int narg, char** arg, int iarg);
  void print_settings(const std::vector<std::string>& models,
                      int numb_types) const;
  void cite_model(const std::vector<std::string>& keys) const;
  void set_units();
  void prepare_tallies(int eflag, int vflag);
  void read_type_names(int narg, char** arg);
  void map_types(const std::vector<std::string>& model_types);
  void assign_type_pairs();
  double** scale = nullptr;
  double model_cutoff = 0.;
  double cutoff = 0.;
  double ener_unit_cvt_factor, dist_unit_cvt_factor, force_unit_cvt_factor;
  double precession_unit_cvt_factor;
  GlobalAtomCount global_atoms;
  ModelDeviation model_deviation;
  bool is_restart = false;

  // The derivative compute supplies its own frame source for one evaluation.
  StepParameters step_parameters(
      const ParameterReference* frame_override = nullptr);
  int numb_types_spin = 0;
  int dim_fparam = 0;
  int dim_aparam = 0;
  int dim_chg_spin = 0;
  std::vector<double> charge_spin;

  // pair_coeff persists across pair_style commands. Only these resolved
  // indices depend on the currently loaded model.
  std::vector<std::string> type_names;
  std::vector<int> type_idx_map;

 private:
  void print_summary() const;
  ParameterSource frame_source, atom_source;
};

}  // namespace LAMMPS_NS

#endif
