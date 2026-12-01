// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LAMMPS_VERSION_NUMBER
#error Please define LAMMPS_VERSION_NUMBER to yyyymmdd
#endif

#ifdef PAIR_CLASS

PairStyle(deepmd, PairDeepMD)

#else

#ifndef LMP_PAIR_NNP_H
#define LMP_PAIR_NNP_H

#ifdef DP_USE_CXX_API
#ifdef LMPPLUGIN
#include "DeepPot.h"
#else
#include "deepmd/DeepPot.h"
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

#include <deque>
#include <iostream>
#include <map>

#include "comm_brick.h"
#include "pair_base.h"
#define FLOAT_PREC double

namespace LAMMPS_NS {
class CommBrickDeepMD : public CommBrick {
  friend class PairDeepMD;
};
class PairDeepMD : public PairDeepBaseModel {
 public:
  PairDeepMD(class LAMMPS*);
  ~PairDeepMD() override;
  void settings(int, char**) override;
  void coeff(int, char**) override;
  void init_style() override;
  void compute(int, int) override;
  int pack_reverse_comm(int, int, double*) override;
  void unpack_reverse_comm(int, int*, double*) override;
  double eval_energy_with_fparam(const std::vector<double>& fparam_override);

  virtual bool supports_thermo() const { return true; }
  double get_free_energy_LAMMPS() const { return free_energy_val; }
  bool has_electronic_thermo() const { return electronic_thermo_available; }
  double get_ele_entropy_LAMMPS() const { return ele_entropy_val; }
  double get_internal_energy_LAMMPS() const { return internal_energy_val; }

 protected:
  // The first model of the ensemble, which drives the dynamics, and the
  // others, evaluated at the steps that write the model deviation.
  deepmd_compat::DeepPot deep_pot;
  std::deque<deepmd_compat::DeepPot> ensemble;
  // Assemble the send/recv swap metadata (a comm-only neighbor list; its
  // geometry fields are unused) for the device-resident message-passing path,
  // where ghost features are exchanged across ranks inside the forward pass.
  deepmd_compat::InputNlist make_comm_nlist();
  // The model carries a long-range module, which reads the cell of a
  // periodic system and no cell for a non-periodic one.
  bool long_range = false;

 private:
  CommBrickDeepMD* commdata_;
  bool out_internal_energy = false;
  bool electronic_thermo_available = false;
  double free_energy_val = 0.0;
  double ele_entropy_val = 0.0;
  double internal_energy_val = 0.0;
};

}  // namespace LAMMPS_NS

#endif
#endif
