// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "frame.h"
#include "model_deviation.h"
#include "pair.h"

namespace LAMMPS_NS {

class PairDeepMD : public Pair {
 public:
  enum class ModelStyle { DeepMD, DeepSpin, DPA4Spin };
  PairDeepMD(class LAMMPS*, ModelStyle);
  ~PairDeepMD() override;
  void settings(int, char**) override;
  void coeff(int, char**) override;
  void* extract(const char*, int&) override;
  void init_style() override;
  void setup() override;
  void compute(int eflag, int vflag) override;
  double memory_usage() override;
  void write_restart(FILE*) override;
  void read_restart(FILE*) override;
  double init_one(int i, int j) override;

 protected:
  const ModelStyle model_style;
  DP_Stream stream{{DP_CPU, 0}, nullptr};
  std::vector<Model> models;
  double** scale = nullptr;
  double model_cutoff = 0.;
  double cutoff = 0.;
  double ener_unit_cvt_factor, dist_unit_cvt_factor, force_unit_cvt_factor;
  double precession_unit_cvt_factor;
  ModelDeviation model_deviation;
  bool is_restart = false;
  int dim_fparam = 0;
  int dim_aparam = 0;
  int dim_chg_spin = 0;
  std::vector<double> charge_spin;
  std::vector<std::string> type_names;
  std::vector<int> type_idx_map;

  bool initialized = false;
  StepParameters step_parameters(
      const ParameterReference* frame_override = nullptr);
  virtual int64_t prepare_frame(const StepParameters&) = 0;
  HostOutput driver, comparison;
  virtual deepmd::Result submit_member(int index,
                                       const OutputRequest&,
                                       const StepParameters&) = 0;
  virtual const HostOutput& read_member(int index,
                                        deepmd::Result&,
                                        const OutputRequest&,
                                        bool report) = 0;
  virtual void stage_forces() = 0;
  virtual void tally() = 0;
  void stage_scalars(const OutputRequest& request);
  void add_virial(double* target, const double* source, int count) const;
  void tally_scalars(const HostOutput&);

 private:
  void accept_member(int index,
                     deepmd::Result&,
                     const OutputRequest&,
                     bool report);
  ParameterSource frame_source, atom_source;
  tagint first_atom_id = 0;
  int first_atom_type() const;
  void check_frame(const StepParameters& parameters) const;
  double offset_limit = 0.;
  double max_virtual_offset() const;
  std::vector<std::string> model_paths(int narg, char** arg) const;
  ModelDeviation::Options parse_options(int narg, char** arg, int iarg);
  void print_settings(const std::vector<std::string>& models,
                      int numb_types) const;
  void set_units();
  void read_type_names(int narg, char** arg);
  void resolve_types();
  void assign_type_pairs();
};

class PairDeepMDHost final : public PairDeepMD {
 public:
  PairDeepMDHost(LAMMPS* lmp, ModelStyle style)
      : PairDeepMD(lmp, style), frame(lmp) {}
  int get_dim_fparam() const { return dim_fparam; }
  bool ordinary_host() const { return model_style == ModelStyle::DeepMD; }
  double fparam_derivative(const ParameterReference&, double);

 private:
  HostFrame frame;
  int64_t prepare_frame(const StepParameters&) override;
  deepmd::Result submit_member(int index,
                               const OutputRequest&,
                               const StepParameters&) override;
  const HostOutput& read_member(int index,
                                deepmd::Result&,
                                const OutputRequest&,
                                bool report) override;
  void stage_forces() override;
  void tally() override;
};

}  // namespace LAMMPS_NS
