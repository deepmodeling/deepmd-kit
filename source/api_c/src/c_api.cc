// SPDX-License-Identifier: LGPL-3.0-or-later
#include "c_api.h"

#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "DataModifier.h"
#include "DeepPot.h"
#include "DeepTensor.h"
#include "c_api_internal.h"
#include "common.h"

extern "C" {

DP_Nlist::DP_Nlist() {}
DP_Nlist::DP_Nlist(deepmd::InputNlist& nl) : nl(nl) {}

DP_Nlist* DP_NewNlist(int inum_,
                      int* ilist_,
                      int* numneigh_,
                      int** firstneigh_) {
  DP_NEW_OK(DP_Nlist,
            deepmd::InputNlist nl(inum_, ilist_, numneigh_, firstneigh_);
            DP_Nlist* new_nl = new DP_Nlist(nl); return new_nl;)
}
DP_Nlist* DP_NewNlist_comm(int inum_,
                           int* ilist_,
                           int* numneigh_,
                           int** firstneigh_,
                           int nswap,
                           int* sendnum,
                           int* recvnum,
                           int* firstrecv,
                           int** sendlist,
                           int* sendproc,
                           int* recvproc,
                           void* world,
                           int nprocs) {
  deepmd::InputNlist nl(inum_, ilist_, numneigh_, firstneigh_, nswap, sendnum,
                        recvnum, firstrecv, sendlist, sendproc, recvproc, world,
                        nprocs);
  DP_Nlist* new_nl = new DP_Nlist(nl);
  return new_nl;
}
void DP_NlistSetMask(DP_Nlist* nl, int mask) { nl->nl.set_mask(mask); }
void DP_NlistSetMapping(DP_Nlist* nl, int* mapping) {
  nl->nl.set_mapping(mapping);
}
void DP_DeleteNlist(DP_Nlist* nl) { delete nl; }

// DP Base Model
DP_DeepBaseModel::DP_DeepBaseModel()
    : dfparam(0), daparam(0), aparam_nall(false), has_default_fparam(false) {}
DP_DeepBaseModel::DP_DeepBaseModel(deepmd::DeepBaseModel& dpbase)
    : dpbase(dpbase) {
  dfparam = dpbase.dim_fparam();
  daparam = dpbase.dim_aparam();
  aparam_nall = dpbase.is_aparam_nall();
  has_default_fparam = dpbase.has_default_fparam();
}
void DP_DeleteDeepBaseModel(DP_DeepBaseModel* dpbase) { delete dpbase; }

// DP Base Model Devi
DP_DeepBaseModelDevi::DP_DeepBaseModelDevi()
    : dfparam(0), daparam(0), aparam_nall(false), has_default_fparam(false) {}
DP_DeepBaseModelDevi::DP_DeepBaseModelDevi(deepmd::DeepBaseModelDevi& dpbase)
    : dpbase(dpbase) {
  dfparam = dpbase.dim_fparam();
  daparam = dpbase.dim_aparam();
  aparam_nall = dpbase.is_aparam_nall();
  has_default_fparam = dpbase.has_default_fparam();
}
void DP_DeleteDeepBaseModelDevi(DP_DeepBaseModelDevi* dp) { delete dp; }

DP_DeepPot::DP_DeepPot() {}
DP_DeepPot::DP_DeepPot(deepmd::DeepPot& dp) : DP_DeepBaseModel(dp), dp(dp) {}
DP_DeepPot* DP_NewDeepPot(const char* c_model) {
  std::string model(c_model);
  DP_NEW_OK(DP_DeepPot, deepmd::DeepPot dp(model);
            DP_DeepPot* new_dp = new DP_DeepPot(dp); return new_dp;)
}

DP_DeepPot* DP_NewDeepPotWithParam(const char* c_model,
                                   const int gpu_rank,
                                   const char* c_file_content) {
  std::string model(c_model);
  std::string file_content(c_file_content);
  DP_NEW_OK(DP_DeepPot,
            if (file_content.size() > 0) throw deepmd::deepmd_exception(
                "file_content is broken in DP_NewDeepPotWithParam. Use "
                "DP_NewDeepPotWithParam2 instead.");
            deepmd::DeepPot dp(model, gpu_rank, file_content);
            DP_DeepPot* new_dp = new DP_DeepPot(dp); return new_dp;)
}

DP_DeepPot* DP_NewDeepPotWithParam2(const char* c_model,
                                    const int gpu_rank,
                                    const char* c_file_content,
                                    const int size_file_content) {
  std::string model(c_model);
  std::string file_content(c_file_content, c_file_content + size_file_content);
  DP_NEW_OK(DP_DeepPot, deepmd::DeepPot dp(model, gpu_rank, file_content);
            DP_DeepPot* new_dp = new DP_DeepPot(dp); return new_dp;)
}
void DP_DeleteDeepPot(DP_DeepPot* dp) { delete dp; }

DP_DeepPotModelDevi::DP_DeepPotModelDevi() {}
DP_DeepPotModelDevi::DP_DeepPotModelDevi(deepmd::DeepPotModelDevi& dp)
    : DP_DeepBaseModelDevi(dp), dp(dp) {}

DP_DeepPotModelDevi* DP_NewDeepPotModelDevi(const char** c_models,
                                            int n_models) {
  std::vector<std::string> model(c_models, c_models + n_models);
  DP_NEW_OK(DP_DeepPotModelDevi, deepmd::DeepPotModelDevi dp(model);
            DP_DeepPotModelDevi* new_dp = new DP_DeepPotModelDevi(dp);
            return new_dp;)
}

DP_DeepPotModelDevi* DP_NewDeepPotModelDeviWithParam(
    const char** c_models,
    const int n_models,
    const int gpu_rank,
    const char** c_file_contents,
    const int n_file_contents,
    const int* size_file_contents) {
  std::vector<std::string> model(c_models, c_models + n_models);
  std::vector<std::string> file_content;
  file_content.reserve(n_file_contents);
  for (int ii = 0; ii < n_file_contents; ++ii) {
    file_content.push_back(std::string(
        c_file_contents[ii], c_file_contents[ii] + size_file_contents[ii]));
  }
  DP_NEW_OK(DP_DeepPotModelDevi,
            deepmd::DeepPotModelDevi dp(model, gpu_rank, file_content);
            DP_DeepPotModelDevi* new_dp = new DP_DeepPotModelDevi(dp);
            return new_dp;)
}

void DP_DeleteDeepPotModelDevi(DP_DeepPotModelDevi* dp) { delete dp; }

DP_DeepSpin::DP_DeepSpin() {}
DP_DeepSpin::DP_DeepSpin(deepmd::DeepSpin& dp) : DP_DeepBaseModel(dp), dp(dp) {}
DP_DeepSpin* DP_NewDeepSpin(const char* c_model) {
  std::string model(c_model);
  DP_NEW_OK(DP_DeepSpin, deepmd::DeepSpin dp(model);
            DP_DeepSpin* new_dp = new DP_DeepSpin(dp); return new_dp;)
}
DP_DeepSpin* DP_NewDeepSpinWithParam2(const char* c_model,
                                      const int gpu_rank,
                                      const char* c_file_content,
                                      const int size_file_content) {
  std::string model(c_model);
  std::string file_content(c_file_content, c_file_content + size_file_content);
  DP_NEW_OK(DP_DeepSpin, deepmd::DeepSpin dp(model, gpu_rank, file_content);
            DP_DeepSpin* new_dp = new DP_DeepSpin(dp); return new_dp;)
}

void DP_DeleteDeepSpin(DP_DeepSpin* dp) { delete dp; }

DP_DeepSpinModelDevi::DP_DeepSpinModelDevi() {}
DP_DeepSpinModelDevi::DP_DeepSpinModelDevi(deepmd::DeepSpinModelDevi& dp)
    : DP_DeepBaseModelDevi(dp), dp(dp) {}

DP_DeepSpinModelDevi* DP_NewDeepSpinModelDevi(const char** c_models,
                                              int n_models) {
  std::vector<std::string> model(c_models, c_models + n_models);
  DP_NEW_OK(DP_DeepSpinModelDevi, deepmd::DeepSpinModelDevi dp(model);
            DP_DeepSpinModelDevi* new_dp = new DP_DeepSpinModelDevi(dp);
            return new_dp;)
}

DP_DeepSpinModelDevi* DP_NewDeepSpinModelDeviWithParam(
    const char** c_models,
    const int n_models,
    const int gpu_rank,
    const char** c_file_contents,
    const int n_file_contents,
    const int* size_file_contents) {
  std::vector<std::string> model(c_models, c_models + n_models);
  std::vector<std::string> file_content;
  file_content.reserve(n_file_contents);
  for (int ii = 0; ii < n_file_contents; ++ii) {
    file_content.push_back(std::string(
        c_file_contents[ii], c_file_contents[ii] + size_file_contents[ii]));
  }
  DP_NEW_OK(DP_DeepSpinModelDevi,
            deepmd::DeepSpinModelDevi dp(model, gpu_rank, file_content);
            DP_DeepSpinModelDevi* new_dp = new DP_DeepSpinModelDevi(dp);
            return new_dp;)
}

void DP_DeleteDeepSpinModelDevi(DP_DeepSpinModelDevi* dp) { delete dp; }

DP_DeepTensor::DP_DeepTensor() {}
DP_DeepTensor::DP_DeepTensor(deepmd::DeepTensor& dt) : dt(dt) {}

DP_DeepTensor* DP_NewDeepTensor(const char* c_model) {
  std::string model(c_model);
  DP_NEW_OK(DP_DeepTensor, deepmd::DeepTensor dt(model);
            DP_DeepTensor* new_dt = new DP_DeepTensor(dt); return new_dt;)
}

DP_DeepTensor* DP_NewDeepTensorWithParam(const char* c_model,
                                         const int gpu_rank,
                                         const char* c_name_scope) {
  std::string model(c_model);
  std::string name_scope(c_name_scope);
  DP_NEW_OK(DP_DeepTensor, deepmd::DeepTensor dt(model, gpu_rank, name_scope);
            DP_DeepTensor* new_dt = new DP_DeepTensor(dt); return new_dt;)
}

void DP_DeleteDeepTensor(DP_DeepTensor* dt) { delete dt; }

DP_DipoleChargeModifier::DP_DipoleChargeModifier() {}
DP_DipoleChargeModifier::DP_DipoleChargeModifier(
    deepmd::DipoleChargeModifier& dcm)
    : dcm(dcm) {}

DP_DipoleChargeModifier* DP_NewDipoleChargeModifier(const char* c_model) {
  std::string model(c_model);
  DP_NEW_OK(DP_DipoleChargeModifier, deepmd::DipoleChargeModifier dcm(model);
            DP_DipoleChargeModifier* new_dcm = new DP_DipoleChargeModifier(dcm);
            return new_dcm;)
}

DP_DipoleChargeModifier* DP_NewDipoleChargeModifierWithParam(
    const char* c_model, const int gpu_rank, const char* c_name_scope) {
  std::string model(c_model);
  std::string name_scope(c_name_scope);
  DP_NEW_OK(DP_DipoleChargeModifier,
            deepmd::DipoleChargeModifier dcm(model, gpu_rank, name_scope);
            DP_DipoleChargeModifier* new_dcm = new DP_DipoleChargeModifier(dcm);
            return new_dcm;)
}

void DP_DeleteDipoleChargeModifier(DP_DipoleChargeModifier* dcm) { delete dcm; }

}  // extern "C"

template <typename VALUETYPE>
inline void DP_DeepPotCompute_variant(DP_DeepPot* dp,
                                      const int nframes,
                                      const int natoms,
                                      const VALUETYPE* coord,
                                      const int* atype,
                                      const VALUETYPE* cell,
                                      const VALUETYPE* fparam,
                                      const VALUETYPE* aparam,
                                      double* energy,
                                      VALUETYPE* force,
                                      VALUETYPE* virial,
                                      VALUETYPE* atomic_energy,
                                      VALUETYPE* atomic_virial,
                                      const VALUETYPE* charge_spin = nullptr) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + nframes * natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + nframes * 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + nframes * dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam, aparam + nframes * natoms * dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepPot interface
  // (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  std::vector<double> e;
  std::vector<VALUETYPE> f, v, ae, av;

  if (atomic_energy || atomic_virial) {
    DP_REQUIRES_OK(dp, dp->dp.compute(e, f, v, ae, av, coord_, atype_, cell_,
                                      fparam_, aparam_, charge_spin_));
  } else {
    DP_REQUIRES_OK(dp, dp->dp.compute(e, f, v, coord_, atype_, cell_, fparam_,
                                      aparam_, charge_spin_));
  }
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_energy) {
    std::copy(ae.begin(), ae.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
}

template void DP_DeepPotCompute_variant<double>(DP_DeepPot* dp,
                                                const int nframes,
                                                const int natoms,
                                                const double* coord,
                                                const int* atype,
                                                const double* cell,
                                                const double* fparam,
                                                const double* aparam,
                                                double* energy,
                                                double* force,
                                                double* virial,
                                                double* atomic_energy,
                                                double* atomic_virial,
                                                const double* charge_spin);

template void DP_DeepPotCompute_variant<float>(DP_DeepPot* dp,
                                               const int nframes,
                                               const int natoms,
                                               const float* coord,
                                               const int* atype,
                                               const float* cell,
                                               const float* fparam,
                                               const float* aparam,
                                               double* energy,
                                               float* force,
                                               float* virial,
                                               float* atomic_energy,
                                               float* atomic_virial,
                                               const float* charge_spin);
// support spin
template <typename VALUETYPE>
inline void DP_DeepSpinCompute_variant(DP_DeepSpin* dp,
                                       const int nframes,
                                       const int natoms,
                                       const VALUETYPE* coord,
                                       const VALUETYPE* spin,
                                       const int* atype,
                                       const VALUETYPE* cell,
                                       const VALUETYPE* fparam,
                                       const VALUETYPE* aparam,
                                       double* energy,
                                       VALUETYPE* force,
                                       VALUETYPE* force_mag,
                                       VALUETYPE* virial,
                                       VALUETYPE* atomic_energy,
                                       VALUETYPE* atomic_virial,
                                       const VALUETYPE* charge_spin = nullptr) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + nframes * natoms * 3);
  std::vector<VALUETYPE> spin_(spin, spin + nframes * natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + nframes * 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + nframes * dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam, aparam + nframes * natoms * dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepSpin interface
  // (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  std::vector<double> e;
  std::vector<VALUETYPE> f, fm, v, ae, av;

  DP_REQUIRES_OK(dp, dp->dp.compute(e, f, fm, v, ae, av, coord_, spin_, atype_,
                                    cell_, fparam_, aparam_, charge_spin_));
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (force_mag) {
    std::copy(fm.begin(), fm.end(), force_mag);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_energy) {
    std::copy(ae.begin(), ae.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
}

template void DP_DeepSpinCompute_variant<double>(DP_DeepSpin* dp,
                                                 const int nframes,
                                                 const int natoms,
                                                 const double* coord,
                                                 const double* spin,
                                                 const int* atype,
                                                 const double* cell,
                                                 const double* fparam,
                                                 const double* aparam,
                                                 double* energy,
                                                 double* force,
                                                 double* force_mag,
                                                 double* virial,
                                                 double* atomic_energy,
                                                 double* atomic_virial,
                                                 const double* charge_spin);

template void DP_DeepSpinCompute_variant<float>(DP_DeepSpin* dp,
                                                const int nframes,
                                                const int natoms,
                                                const float* coord,
                                                const float* spin,
                                                const int* atype,
                                                const float* cell,
                                                const float* fparam,
                                                const float* aparam,
                                                double* energy,
                                                float* force,
                                                float* force_mag,
                                                float* virial,
                                                float* atomic_energy,
                                                float* atomic_virial,
                                                const float* charge_spin);

template <typename VALUETYPE>
inline void DP_DeepPotComputeNList_variant(
    DP_DeepPot* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const int* atype,
    const VALUETYPE* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin = nullptr) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + nframes * natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + nframes * 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + nframes * dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam,
                   aparam + nframes *
                                (dp->aparam_nall ? natoms : (natoms - nghost)) *
                                dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepPot interface
  // (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  std::vector<double> e;
  std::vector<VALUETYPE> f, v, ae, av;

  if (atomic_energy || atomic_virial) {
    DP_REQUIRES_OK(
        dp, dp->dp.compute(e, f, v, ae, av, coord_, atype_, cell_, nghost,
                           nlist->nl, ago, fparam_, aparam_, charge_spin_));
  } else {
    DP_REQUIRES_OK(
        dp, dp->dp.compute(e, f, v, coord_, atype_, cell_, nghost, nlist->nl,
                           ago, fparam_, aparam_, charge_spin_));
  }
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_energy) {
    std::copy(ae.begin(), ae.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
}

template void DP_DeepPotComputeNList_variant<double>(DP_DeepPot* dp,
                                                     const int nframes,
                                                     const int natoms,
                                                     const double* coord,
                                                     const int* atype,
                                                     const double* cell,
                                                     const int nghost,
                                                     const DP_Nlist* nlist,
                                                     const int ago,
                                                     const double* fparam,
                                                     const double* aparam,
                                                     double* energy,
                                                     double* force,
                                                     double* virial,
                                                     double* atomic_energy,
                                                     double* atomic_virial,
                                                     const double* charge_spin);

template void DP_DeepPotComputeNList_variant<float>(DP_DeepPot* dp,
                                                    const int nframes,
                                                    const int natoms,
                                                    const float* coord,
                                                    const int* atype,
                                                    const float* cell,
                                                    const int nghost,
                                                    const DP_Nlist* nlist,
                                                    const int ago,
                                                    const float* fparam,
                                                    const float* aparam,
                                                    double* energy,
                                                    float* force,
                                                    float* virial,
                                                    float* atomic_energy,
                                                    float* atomic_virial,
                                                    const float* charge_spin);

// support spin
template <typename VALUETYPE>
inline void DP_DeepSpinComputeNList_variant(
    DP_DeepSpin* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const VALUETYPE* spin,
    const int* atype,
    const VALUETYPE* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* force_mag,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin = nullptr) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + nframes * natoms * 3);
  std::vector<VALUETYPE> spin_(spin, spin + nframes * natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + nframes * 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + nframes * dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam,
                   aparam + nframes *
                                (dp->aparam_nall ? natoms : (natoms - nghost)) *
                                dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepSpin interface
  // (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  std::vector<double> e;
  std::vector<VALUETYPE> f, fm, v, ae, av;
  DP_REQUIRES_OK(dp, dp->dp.compute(e, f, fm, v, ae, av, coord_, spin_, atype_,
                                    cell_, nghost, nlist->nl, ago, fparam_,
                                    aparam_, charge_spin_));
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (force_mag) {
    std::copy(fm.begin(), fm.end(), force_mag);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_energy) {
    std::copy(ae.begin(), ae.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
}
template void DP_DeepSpinComputeNList_variant<double>(
    DP_DeepSpin* dp,
    const int nframes,
    const int natoms,
    const double* coord,
    const double* spin,
    const int* atype,
    const double* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const double* fparam,
    const double* aparam,
    double* energy,
    double* force,
    double* force_mag,
    double* virial,
    double* atomic_energy,
    double* atomic_virial,
    const double* charge_spin);
template void DP_DeepSpinComputeNList_variant<float>(DP_DeepSpin* dp,
                                                     const int nframes,
                                                     const int natoms,
                                                     const float* coord,
                                                     const float* spin,
                                                     const int* atype,
                                                     const float* cell,
                                                     const int nghost,
                                                     const DP_Nlist* nlist,
                                                     const int ago,
                                                     const float* fparam,
                                                     const float* aparam,
                                                     double* energy,
                                                     float* force,
                                                     float* force_mag,
                                                     float* virial,
                                                     float* atomic_energy,
                                                     float* atomic_virial,
                                                     const float* charge_spin);

template <typename VALUETYPE>
inline void DP_DeepPotComputeMixedType_variant(DP_DeepPot* dp,
                                               const int nframes,
                                               const int natoms,
                                               const VALUETYPE* coord,
                                               const int* atype,
                                               const VALUETYPE* cell,
                                               const VALUETYPE* fparam,
                                               const VALUETYPE* aparam,
                                               double* energy,
                                               VALUETYPE* force,
                                               VALUETYPE* virial,
                                               VALUETYPE* atomic_energy,
                                               VALUETYPE* atomic_virial) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + nframes * natoms * 3);
  std::vector<int> atype_(atype, atype + nframes * natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + nframes * 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + nframes * dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam, aparam + nframes * natoms * dp->daparam);
  }
  std::vector<double> e;
  std::vector<VALUETYPE> f, v, ae, av;

  DP_REQUIRES_OK(
      dp, dp->dp.compute_mixed_type(e, f, v, ae, av, nframes, coord_, atype_,
                                    cell_, fparam_, aparam_));
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_energy) {
    std::copy(ae.begin(), ae.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
}

template void DP_DeepPotComputeMixedType_variant<double>(DP_DeepPot* dp,
                                                         const int nframes,
                                                         const int natoms,
                                                         const double* coord,
                                                         const int* atype,
                                                         const double* cell,
                                                         const double* fparam,
                                                         const double* aparam,
                                                         double* energy,
                                                         double* force,
                                                         double* virial,
                                                         double* atomic_energy,
                                                         double* atomic_virial);

template void DP_DeepPotComputeMixedType_variant<float>(DP_DeepPot* dp,
                                                        const int nframes,
                                                        const int natoms,
                                                        const float* coord,
                                                        const int* atype,
                                                        const float* cell,
                                                        const float* fparam,
                                                        const float* aparam,
                                                        double* energy,
                                                        float* force,
                                                        float* virial,
                                                        float* atomic_energy,
                                                        float* atomic_virial);

template <typename VALUETYPE>
inline void flatten_vector(std::vector<VALUETYPE>& onedv,
                           const std::vector<std::vector<VALUETYPE>>& twodv) {
  onedv.clear();
  for (size_t ii = 0; ii < twodv.size(); ++ii) {
    onedv.insert(onedv.end(), twodv[ii].begin(), twodv[ii].end());
  }
}

namespace {

constexpr char model_devi_nframes_error[] =
    "DeePMD-kit Error: Model-deviation C APIs support exactly one frame.";

bool validate_model_devi_nframes(DP_DeepBaseModelDevi* dp, const int nframes) {
  if (nframes == 1) {
    return true;
  }

  // These helpers serve extern "C" entry points, so an unsupported frame
  // count must be reported through DP_*CheckOK instead of unwinding a C++
  // exception into a C caller. Keep this validation before constructing any
  // pointer ranges or accessing the model/neighbor list: invalid input must
  // remain safe even when those arguments are otherwise unusable.
  dp->exception = model_devi_nframes_error;
  return false;
}

}  // namespace

namespace deepmd {
namespace c_api_internal {

/**
 * @brief Copy a charge/spin condition supplied by a C caller.
 *
 * The C boundary carries a bare pointer, so the element count the caller
 * passes alongside it is the only thing standing between a short array and a
 * read past its end, or a long one and a silent truncation. Callers invoke
 * this inside DP_REQUIRES_OK so that a mismatch is reported through
 * DP_*CheckOK rather than unwinding into C.
 */
std::vector<double> copy_charge_spin(const double* charge_spin,
                                     const int numb_chg_spin,
                                     const int dim_chg_spin) {
  if (numb_chg_spin != dim_chg_spin) {
    throw deepmd::deepmd_exception(
        "the charge/spin condition carries " + std::to_string(numb_chg_spin) +
        " values but the model expects " + std::to_string(dim_chg_spin));
  }
  if (numb_chg_spin == 0) {
    return {};
  }
  if (charge_spin == nullptr) {
    throw deepmd::deepmd_exception(
        "the charge/spin condition pointer is null for a non-empty input");
  }
  return std::vector<double>(charge_spin, charge_spin + numb_chg_spin);
}

}  // namespace c_api_internal
}  // namespace deepmd

template <typename VALUETYPE>
void DP_DeepPotModelDeviCompute_variant(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const int* atype,
    const VALUETYPE* cell,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin = nullptr) {
  if (!validate_model_devi_nframes(dp, nframes)) {
    return;
  }
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam, aparam + nframes * natoms * dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepPot interface
  // (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  // different from DeepPot
  std::vector<double> e;
  std::vector<std::vector<VALUETYPE>> f, v, ae, av;

  if (atomic_energy || atomic_virial) {
    DP_REQUIRES_OK(dp, dp->dp.compute(e, f, v, ae, av, coord_, atype_, cell_,
                                      fparam_, aparam_, charge_spin_));
  } else {
    DP_REQUIRES_OK(dp, dp->dp.compute(e, f, v, coord_, atype_, cell_, fparam_,
                                      aparam_, charge_spin_));
  }
  // 2D vector to 2D array, flatten first
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::vector<VALUETYPE> f_flat;
    flatten_vector(f_flat, f);
    std::copy(f_flat.begin(), f_flat.end(), force);
  }
  if (virial) {
    std::vector<VALUETYPE> v_flat;
    flatten_vector(v_flat, v);
    std::copy(v_flat.begin(), v_flat.end(), virial);
  }
  if (atomic_energy) {
    std::vector<VALUETYPE> ae_flat;
    flatten_vector(ae_flat, ae);
    std::copy(ae_flat.begin(), ae_flat.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::vector<VALUETYPE> av_flat;
    flatten_vector(av_flat, av);
    std::copy(av_flat.begin(), av_flat.end(), atomic_virial);
  }
}

template void DP_DeepPotModelDeviCompute_variant<double>(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const double* coord,
    const int* atype,
    const double* cell,
    const double* fparam,
    const double* aparam,
    double* energy,
    double* force,
    double* virial,
    double* atomic_energy,
    double* atomic_virial,
    const double* charge_spin);

template void DP_DeepPotModelDeviCompute_variant<float>(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const float* coord,
    const int* atype,
    const float* cell,
    const float* fparam,
    const float* aparam,
    double* energy,
    float* force,
    float* virial,
    float* atomic_energy,
    float* atomic_virial,
    const float* charge_spin);

template <typename VALUETYPE>
void DP_DeepSpinModelDeviCompute_variant(
    DP_DeepSpinModelDevi* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const VALUETYPE* spin,
    const int* atype,
    const VALUETYPE* cell,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* force_mag,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin = nullptr) {
  if (!validate_model_devi_nframes(dp, nframes)) {
    return;
  }
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<VALUETYPE> spin_(spin, spin + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(aparam, aparam + nframes * natoms * dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepSpinModelDevi
  // interface (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  // different from DeepPot
  std::vector<double> e;
  std::vector<std::vector<VALUETYPE>> f, fm, v, ae, av;

  if (atomic_energy || atomic_virial) {
    DP_REQUIRES_OK(
        dp, dp->dp.compute(e, f, fm, v, ae, av, coord_, spin_, atype_, cell_,
                           fparam_, aparam_, charge_spin_));
  } else {
    DP_REQUIRES_OK(dp, dp->dp.compute(e, f, fm, v, coord_, spin_, atype_, cell_,
                                      fparam_, aparam_, charge_spin_));
  }
  // 2D vector to 2D array, flatten first
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::vector<VALUETYPE> f_flat;
    flatten_vector(f_flat, f);
    std::copy(f_flat.begin(), f_flat.end(), force);
  }
  if (force_mag) {
    std::vector<VALUETYPE> fm_flat;
    flatten_vector(fm_flat, fm);
    std::copy(fm_flat.begin(), fm_flat.end(), force_mag);
  }
  if (virial) {
    std::vector<VALUETYPE> v_flat;
    flatten_vector(v_flat, v);
    std::copy(v_flat.begin(), v_flat.end(), virial);
  }
  if (atomic_energy) {
    std::vector<VALUETYPE> ae_flat;
    flatten_vector(ae_flat, ae);
    std::copy(ae_flat.begin(), ae_flat.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::vector<VALUETYPE> av_flat;
    flatten_vector(av_flat, av);
    std::copy(av_flat.begin(), av_flat.end(), atomic_virial);
  }
}

template void DP_DeepSpinModelDeviCompute_variant<double>(
    DP_DeepSpinModelDevi* dp,
    const int nframes,
    const int natoms,
    const double* coord,
    const double* spin,
    const int* atype,
    const double* cell,
    const double* fparam,
    const double* aparam,
    double* energy,
    double* force,
    double* force_mag,
    double* virial,
    double* atomic_energy,
    double* atomic_virial,
    const double* charge_spin);

template void DP_DeepSpinModelDeviCompute_variant<float>(
    DP_DeepSpinModelDevi* dp,
    const int nframes,
    const int natoms,
    const float* coord,
    const float* spin,
    const int* atype,
    const float* cell,
    const float* fparam,
    const float* aparam,
    double* energy,
    float* force,
    float* force_mag,
    float* virial,
    float* atomic_energy,
    float* atomic_virial,
    const float* charge_spin);

template <typename VALUETYPE>
void DP_DeepPotModelDeviComputeNList_variant(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const int* atype,
    const VALUETYPE* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin = nullptr) {
  if (!validate_model_devi_nframes(dp, nframes)) {
    return;
  }
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(
        aparam,
        aparam + (dp->aparam_nall ? natoms : (natoms - nghost)) * dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepPot interface
  // (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  // different from DeepPot
  std::vector<double> e;
  std::vector<std::vector<VALUETYPE>> f, v, ae, av;

  if (atomic_energy || atomic_virial) {
    DP_REQUIRES_OK(
        dp, dp->dp.compute(e, f, v, ae, av, coord_, atype_, cell_, nghost,
                           nlist->nl, ago, fparam_, aparam_, charge_spin_));
  } else {
    DP_REQUIRES_OK(
        dp, dp->dp.compute(e, f, v, coord_, atype_, cell_, nghost, nlist->nl,
                           ago, fparam_, aparam_, charge_spin_));
  }
  // 2D vector to 2D array, flatten first
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::vector<VALUETYPE> f_flat;
    flatten_vector(f_flat, f);
    std::copy(f_flat.begin(), f_flat.end(), force);
  }
  if (virial) {
    std::vector<VALUETYPE> v_flat;
    flatten_vector(v_flat, v);
    std::copy(v_flat.begin(), v_flat.end(), virial);
  }
  if (atomic_energy) {
    std::vector<VALUETYPE> ae_flat;
    flatten_vector(ae_flat, ae);
    std::copy(ae_flat.begin(), ae_flat.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::vector<VALUETYPE> av_flat;
    flatten_vector(av_flat, av);
    std::copy(av_flat.begin(), av_flat.end(), atomic_virial);
  }
}

template void DP_DeepPotModelDeviComputeNList_variant<double>(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const double* coord,
    const int* atype,
    const double* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const double* fparam,
    const double* aparam,
    double* energy,
    double* force,
    double* virial,
    double* atomic_energy,
    double* atomic_virial,
    const double* charge_spin);

template void DP_DeepPotModelDeviComputeNList_variant<float>(
    DP_DeepPotModelDevi* dp,
    const int nframes,
    const int natoms,
    const float* coord,
    const int* atype,
    const float* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const float* fparam,
    const float* aparam,
    double* energy,
    float* force,
    float* virial,
    float* atomic_energy,
    float* atomic_virial,
    const float* charge_spin);

// support spin multi model.
template <typename VALUETYPE>
void DP_DeepSpinModelDeviComputeNList_variant(
    DP_DeepSpinModelDevi* dp,
    const int nframes,
    const int natoms,
    const VALUETYPE* coord,
    const VALUETYPE* spin,
    const int* atype,
    const VALUETYPE* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const VALUETYPE* fparam,
    const VALUETYPE* aparam,
    double* energy,
    VALUETYPE* force,
    VALUETYPE* force_mag,
    VALUETYPE* virial,
    VALUETYPE* atomic_energy,
    VALUETYPE* atomic_virial,
    const VALUETYPE* charge_spin = nullptr) {
  if (!validate_model_devi_nframes(dp, nframes)) {
    return;
  }
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<VALUETYPE> spin_(spin, spin + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> fparam_;
  if (fparam) {
    fparam_.assign(fparam, fparam + dp->dfparam);
  }
  std::vector<VALUETYPE> aparam_;
  if (aparam) {
    aparam_.assign(
        aparam,
        aparam + (dp->aparam_nall ? natoms : (natoms - nghost)) * dp->daparam);
  }
  // charge_spin is converted to double for the api_cc::DeepSpinModelDevi
  // interface (the compute backend stores/uses charge_spin as float64).
  std::vector<double> charge_spin_;
  if (charge_spin) {
    charge_spin_.assign(charge_spin,
                        charge_spin + nframes * dp->dp.dim_chg_spin());
  }
  // different from DeepPot
  std::vector<double> e;
  std::vector<std::vector<VALUETYPE>> f, fm, v, ae, av;
  if (atomic_energy || atomic_virial) {
    DP_REQUIRES_OK(dp, dp->dp.compute(e, f, fm, v, ae, av, coord_, spin_,
                                      atype_, cell_, nghost, nlist->nl, ago,
                                      fparam_, aparam_, charge_spin_));
  } else {
    DP_REQUIRES_OK(
        dp, dp->dp.compute(e, f, fm, v, coord_, spin_, atype_, cell_, nghost,
                           nlist->nl, ago, fparam_, aparam_, charge_spin_));
  }
  // 2D vector to 2D array, flatten first
  if (energy) {
    std::copy(e.begin(), e.end(), energy);
  }
  if (force) {
    std::vector<VALUETYPE> f_flat;
    flatten_vector(f_flat, f);
    std::copy(f_flat.begin(), f_flat.end(), force);
  }
  if (force_mag) {
    std::vector<VALUETYPE> f_mag_flat;
    flatten_vector(f_mag_flat, fm);
    std::copy(f_mag_flat.begin(), f_mag_flat.end(), force_mag);
  }
  if (virial) {
    std::vector<VALUETYPE> v_flat;
    flatten_vector(v_flat, v);
    std::copy(v_flat.begin(), v_flat.end(), virial);
  }
  if (atomic_energy) {
    std::vector<VALUETYPE> ae_flat;
    flatten_vector(ae_flat, ae);
    std::copy(ae_flat.begin(), ae_flat.end(), atomic_energy);
  }
  if (atomic_virial) {
    std::vector<VALUETYPE> av_flat;
    flatten_vector(av_flat, av);
    std::copy(av_flat.begin(), av_flat.end(), atomic_virial);
  }
}
template void DP_DeepSpinModelDeviComputeNList_variant<double>(
    DP_DeepSpinModelDevi* dp,
    const int nframes,
    const int natoms,
    const double* coord,
    const double* spin,
    const int* atype,
    const double* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const double* fparam,
    const double* aparam,
    double* energy,
    double* force,
    double* force_mag,
    double* virial,
    double* atomic_energy,
    double* atomic_virial,
    const double* charge_spin);
template void DP_DeepSpinModelDeviComputeNList_variant<float>(
    DP_DeepSpinModelDevi* dp,
    const int nframes,
    const int natoms,
    const float* coord,
    const float* spin,
    const int* atype,
    const float* cell,
    const int nghost,
    const DP_Nlist* nlist,
    const int ago,
    const float* fparam,
    const float* aparam,
    double* energy,
    float* force,
    float* force_mag,
    float* virial,
    float* atomic_energy,
    float* atomic_virial,
    const float* charge_spin);

template <typename VALUETYPE>
inline void DP_DeepTensorComputeTensor_variant(DP_DeepTensor* dt,
                                               const int natoms,
                                               const VALUETYPE* coord,
                                               const int* atype,
                                               const VALUETYPE* cell,
                                               VALUETYPE** tensor,
                                               int* size) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> t;

  DP_REQUIRES_OK(dt, dt->dt.compute(t, coord_, atype_, cell_));
  // do not know the size of tensor in advance...
  *tensor = new VALUETYPE[t.size()];
  std::copy(t.begin(), t.end(), *tensor);
  *size = t.size();
}

template void DP_DeepTensorComputeTensor_variant<double>(DP_DeepTensor* dt,
                                                         const int natoms,
                                                         const double* coord,
                                                         const int* atype,
                                                         const double* cell,
                                                         double** tensor,
                                                         int* size);

template void DP_DeepTensorComputeTensor_variant<float>(DP_DeepTensor* dt,
                                                        const int natoms,
                                                        const float* coord,
                                                        const int* atype,
                                                        const float* cell,
                                                        float** tensor,
                                                        int* size);

template <typename VALUETYPE>
inline void DP_DeepTensorComputeTensorNList_variant(DP_DeepTensor* dt,
                                                    const int natoms,
                                                    const VALUETYPE* coord,
                                                    const int* atype,
                                                    const VALUETYPE* cell,
                                                    const int nghost,
                                                    const DP_Nlist* nlist,
                                                    VALUETYPE** tensor,
                                                    int* size) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> t;

  DP_REQUIRES_OK(dt,
                 dt->dt.compute(t, coord_, atype_, cell_, nghost, nlist->nl));
  // do not know the size of tensor in advance...
  *tensor = new VALUETYPE[t.size()];
  std::copy(t.begin(), t.end(), *tensor);
  *size = t.size();
}

template void DP_DeepTensorComputeTensorNList_variant<double>(
    DP_DeepTensor* dt,
    const int natoms,
    const double* coord,
    const int* atype,
    const double* cell,
    const int nghost,
    const DP_Nlist* nlist,
    double** tensor,
    int* size);

template void DP_DeepTensorComputeTensorNList_variant<float>(
    DP_DeepTensor* dt,
    const int natoms,
    const float* coord,
    const int* atype,
    const float* cell,
    const int nghost,
    const DP_Nlist* nlist,
    float** tensor,
    int* size);

template <typename VALUETYPE>
inline void DP_DeepTensorCompute_variant(DP_DeepTensor* dt,
                                         const int natoms,
                                         const VALUETYPE* coord,
                                         const int* atype,
                                         const VALUETYPE* cell,
                                         VALUETYPE* global_tensor,
                                         VALUETYPE* force,
                                         VALUETYPE* virial,
                                         VALUETYPE** atomic_tensor,
                                         VALUETYPE* atomic_virial,
                                         int* size_at) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> t, f, v, at, av;

  if (atomic_virial || atomic_tensor) {
    DP_REQUIRES_OK(dt, dt->dt.compute(t, f, v, at, av, coord_, atype_, cell_));
  } else {
    DP_REQUIRES_OK(dt, dt->dt.compute(t, f, v, coord_, atype_, cell_));
  }
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (global_tensor) {
    std::copy(t.begin(), t.end(), global_tensor);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
  // do not know the size of atomic tensor in advance...
  if (atomic_tensor) {
    *atomic_tensor = new VALUETYPE[at.size()];
    std::copy(at.begin(), at.end(), *atomic_tensor);
  }
  if (size_at) {
    *size_at = at.size();
  }
}

template void DP_DeepTensorCompute_variant<double>(DP_DeepTensor* dt,
                                                   const int natoms,
                                                   const double* coord,
                                                   const int* atype,
                                                   const double* cell,
                                                   double* global_tensor,
                                                   double* force,
                                                   double* virial,
                                                   double** atomic_tensor,
                                                   double* atomic_virial,
                                                   int* size_at);

template void DP_DeepTensorCompute_variant<float>(DP_DeepTensor* dt,
                                                  const int natoms,
                                                  const float* coord,
                                                  const int* atype,
                                                  const float* cell,
                                                  float* global_tensor,
                                                  float* force,
                                                  float* virial,
                                                  float** atomic_tensor,
                                                  float* atomic_virial,
                                                  int* size_at);

template <typename VALUETYPE>
inline void DP_DeepTensorComputeNList_variant(DP_DeepTensor* dt,
                                              const int natoms,
                                              const VALUETYPE* coord,
                                              const int* atype,
                                              const VALUETYPE* cell,
                                              const int nghost,
                                              const DP_Nlist* nlist,
                                              VALUETYPE* global_tensor,
                                              VALUETYPE* force,
                                              VALUETYPE* virial,
                                              VALUETYPE** atomic_tensor,
                                              VALUETYPE* atomic_virial,
                                              int* size_at) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  std::vector<VALUETYPE> t, f, v, at, av;

  if (atomic_virial || atomic_tensor) {
    DP_REQUIRES_OK(dt, dt->dt.compute(t, f, v, at, av, coord_, atype_, cell_,
                                      nghost, nlist->nl));
  } else {
    DP_REQUIRES_OK(
        dt, dt->dt.compute(t, f, v, coord_, atype_, cell_, nghost, nlist->nl));
  }
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (global_tensor) {
    std::copy(t.begin(), t.end(), global_tensor);
  }
  if (force) {
    std::copy(f.begin(), f.end(), force);
  }
  if (virial) {
    std::copy(v.begin(), v.end(), virial);
  }
  if (atomic_virial) {
    std::copy(av.begin(), av.end(), atomic_virial);
  }
  // do not know the size of atomic tensor in advance...
  if (atomic_tensor) {
    *atomic_tensor = new VALUETYPE[at.size()];
    std::copy(at.begin(), at.end(), *atomic_tensor);
  }
  if (size_at) {
    *size_at = at.size();
  }
}

template void DP_DeepTensorComputeNList_variant<double>(DP_DeepTensor* dt,
                                                        const int natoms,
                                                        const double* coord,
                                                        const int* atype,
                                                        const double* cell,
                                                        const int nghost,
                                                        const DP_Nlist* nlist,
                                                        double* global_tensor,
                                                        double* force,
                                                        double* virial,
                                                        double** atomic_tensor,
                                                        double* atomic_virial,
                                                        int* size_at);

template void DP_DeepTensorComputeNList_variant<float>(DP_DeepTensor* dt,
                                                       const int natoms,
                                                       const float* coord,
                                                       const int* atype,
                                                       const float* cell,
                                                       const int nghost,
                                                       const DP_Nlist* nlist,
                                                       float* global_tensor,
                                                       float* force,
                                                       float* virial,
                                                       float** atomic_tensor,
                                                       float* atomic_virial,
                                                       int* size_at);

template <typename VALUETYPE>
inline void DP_DipoleChargeModifierComputeNList_variant(
    DP_DipoleChargeModifier* dcm,
    const int natoms,
    const VALUETYPE* coord,
    const int* atype,
    const VALUETYPE* cell,
    const int* pairs,
    const int npairs,
    const VALUETYPE* delef,
    const int nghost,
    const DP_Nlist* nlist,
    VALUETYPE* dfcorr_,
    VALUETYPE* dvcorr_) {
  // init C++ vectors from C arrays
  std::vector<VALUETYPE> coord_(coord, coord + natoms * 3);
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<VALUETYPE> cell_;
  if (cell) {
    // pbc
    cell_.assign(cell, cell + 9);
  }
  // pairs
  std::vector<std::pair<int, int>> pairs_;
  for (int i = 0; i < npairs; i++) {
    pairs_.push_back(std::make_pair(pairs[i * 2], pairs[i * 2 + 1]));
  }
  std::vector<VALUETYPE> delef_(delef, delef + (natoms - nghost) * 3);
  std::vector<VALUETYPE> df, dv;

  DP_REQUIRES_OK(dcm, dcm->dcm.compute(df, dv, coord_, atype_, cell_, pairs_,
                                       delef_, nghost, nlist->nl));
  // copy from C++ vectors to C arrays, if not NULL pointer
  if (dfcorr_) {
    std::copy(df.begin(), df.end(), dfcorr_);
  }
  if (dvcorr_) {
    std::copy(dv.begin(), dv.end(), dvcorr_);
  }
}

template void DP_DipoleChargeModifierComputeNList_variant<double>(
    DP_DipoleChargeModifier* dcm,
    const int natoms,
    const double* coord,
    const int* atype,
    const double* cell,
    const int* pairs,
    const int npairs,
    const double* delef,
    const int nghost,
    const DP_Nlist* nlist,
    double* dfcorr_,
    double* dvcorr_);

template void DP_DipoleChargeModifierComputeNList_variant<float>(
    DP_DipoleChargeModifier* dcm,
    const int natoms,
    const float* coord,
    const int* atype,
    const float* cell,
    const int* pairs,
    const int npairs,
    const float* delef,
    const int nghost,
    const DP_Nlist* nlist,
    float* dfcorr_,
    float* dvcorr_);

/**
 * @brief Convert std::string to const char
 * @param[in] str std::string to be converted
 * @return const char*
 */
const char* string_to_char(std::string& str) {
  // Remove trailing spaces
  str.erase(std::find_if(str.rbegin(), str.rend(),
                         [](unsigned char ch) { return !std::isspace(ch); })
                .base(),
            str.end());
  // copy from string to char*
  const std::string::size_type size = str.size();
  // +1 for '\0'
  char* buffer = new char[size + 1];
  std::copy(str.begin(), str.end(), buffer);
  buffer[size] = '\0';
  return buffer;
}

/**
 * @brief Convert std::string to const char without trimming.
 *
 * Unlike string_to_char, this helper preserves every byte of the input,
 * including trailing whitespace.  This is necessary for file-reading
 * functions (e.g. DP_ReadFileToChar2) where the reported size must
 * match the allocated buffer exactly; see issue #5620.
 *
 * @param[in] str std::string to be converted (not modified)
 * @return const char* heap-allocated buffer, caller must DP_DeleteChar
 */
const char* string_to_char_exact(const std::string& str) {
  // copy from string to char* without any trimming
  const std::string::size_type size = str.size();
  // +1 for '\0'
  char* buffer = new char[size + 1];
  std::copy(str.begin(), str.end(), buffer);
  buffer[size] = '\0';
  return buffer;
}

static std::vector<double> copy_optional_host_values(const double* values,
                                                     const int64_t size,
                                                     const char* name) {
  if (size < 0 || (size > 0 && values == nullptr)) {
    throw deepmd::deepmd_exception(
        std::string(name) +
        " requires a non-null pointer and non-negative size");
  }
  return size > 0 ? std::vector<double>(values, values + size)
                  : std::vector<double>();
}

template <typename EDGE_TYPE>
static void DP_DeepPotComputeEdgesGPU_variant(DP_DeepPot* dp,
                                              double* d_atom_energy,
                                              double* d_force,
                                              double* d_atom_virial,
                                              const double* d_coord,
                                              const int* d_atype,
                                              const int* d_edge_index,
                                              const EDGE_TYPE* d_edge_vec,
                                              const int nloc,
                                              const int nedge,
                                              const double* fparam,
                                              const int64_t fparam_size,
                                              const double* aparam,
                                              const int64_t aparam_size,
                                              const int nall_nodes,
                                              const DP_Nlist* comm_nlist) {
  try {
    const auto fparam_values =
        copy_optional_host_values(fparam, fparam_size, "fparam");
    const auto aparam_values =
        copy_optional_host_values(aparam, aparam_size, "aparam");
    const deepmd::InputNlist* communication =
        comm_nlist != nullptr ? &comm_nlist->nl : nullptr;
    dp->dp.compute_edges_gpu(d_atom_energy, d_force, d_atom_virial, d_coord,
                             d_atype, d_edge_index, d_edge_vec, nloc, nedge,
                             fparam_values, aparam_values, nall_nodes,
                             communication);
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
  }
}

extern "C" {

const char* DP_NlistCheckOK(DP_Nlist* nlist) {
  return string_to_char(nlist->exception);
}

void DP_DeepPotCompute(DP_DeepPot* dp,
                       const int natoms,
                       const double* coord,
                       const int* atype,
                       const double* cell,
                       double* energy,
                       double* force,
                       double* virial,
                       double* atomic_energy,
                       double* atomic_virial) {
  DP_DeepPotCompute_variant<double>(dp, 1, natoms, coord, atype, cell, NULL,
                                    NULL, energy, force, virial, atomic_energy,
                                    atomic_virial);
}

void DP_DeepPotComputef(DP_DeepPot* dp,
                        const int natoms,
                        const float* coord,
                        const int* atype,
                        const float* cell,
                        double* energy,
                        float* force,
                        float* virial,
                        float* atomic_energy,
                        float* atomic_virial) {
  DP_DeepPotCompute_variant<float>(dp, 1, natoms, coord, atype, cell, NULL,
                                   NULL, energy, force, virial, atomic_energy,
                                   atomic_virial);
}

void DP_DeepPotComputeNList(DP_DeepPot* dp,
                            const int natoms,
                            const double* coord,
                            const int* atype,
                            const double* cell,
                            const int nghost,
                            const DP_Nlist* nlist,
                            const int ago,
                            double* energy,
                            double* force,
                            double* virial,
                            double* atomic_energy,
                            double* atomic_virial) {
  DP_DeepPotComputeNList_variant<double>(
      dp, 1, natoms, coord, atype, cell, nghost, nlist, ago, NULL, NULL, energy,
      force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeNListf(DP_DeepPot* dp,
                             const int natoms,
                             const float* coord,
                             const int* atype,
                             const float* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             double* energy,
                             float* force,
                             float* virial,
                             float* atomic_energy,
                             float* atomic_virial) {
  DP_DeepPotComputeNList_variant<float>(
      dp, 1, natoms, coord, atype, cell, nghost, nlist, ago, NULL, NULL, energy,
      force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeEdgesGPU(DP_DeepPot* dp,
                               double* d_atom_energy,
                               double* d_force,
                               double* d_atom_virial,
                               const double* d_coord,
                               const int* d_atype,
                               const int* d_edge_index,
                               const double* d_edge_vec,
                               const int nloc,
                               const int nedge,
                               const double* fparam,
                               const int64_t fparam_size,
                               const double* aparam,
                               const int64_t aparam_size,
                               const int nall_nodes,
                               const DP_Nlist* comm_nlist) {
  DP_DeepPotComputeEdgesGPU_variant(dp, d_atom_energy, d_force, d_atom_virial,
                                    d_coord, d_atype, d_edge_index, d_edge_vec,
                                    nloc, nedge, fparam, fparam_size, aparam,
                                    aparam_size, nall_nodes, comm_nlist);
}

void DP_DeepPotComputeEdgesGPUFloat32(DP_DeepPot* dp,
                                      double* d_atom_energy,
                                      double* d_force,
                                      double* d_atom_virial,
                                      const double* d_coord,
                                      const int* d_atype,
                                      const int* d_edge_index,
                                      const float* d_edge_vec,
                                      const int nloc,
                                      const int nedge,
                                      const double* fparam,
                                      const int64_t fparam_size,
                                      const double* aparam,
                                      const int64_t aparam_size,
                                      const int nall_nodes,
                                      const DP_Nlist* comm_nlist) {
  DP_DeepPotComputeEdgesGPU_variant(dp, d_atom_energy, d_force, d_atom_virial,
                                    d_coord, d_atype, d_edge_index, d_edge_vec,
                                    nloc, nedge, fparam, fparam_size, aparam,
                                    aparam_size, nall_nodes, comm_nlist);
}

void DP_DPA4ComputeCanonicalGraphGPU(DP_DeepPot* dp,
                                     double* d_atom_energy,
                                     double* d_force,
                                     double* d_virial,
                                     double* d_atom_virial,
                                     const int64_t* d_atype,
                                     const void* d_source,
                                     DP_CanonicalIndexWidth index_width,
                                     const float* d_edge_vec,
                                     const int64_t* d_destination_row_ptr,
                                     const int64_t* d_source_row_ptr,
                                     const int64_t* d_source_order,
                                     const double* d_coord,
                                     void* world,
                                     const double* box,
                                     int64_t nloc,
                                     int64_t nall_nodes,
                                     int64_t edge_storage,
                                     void* stream) {
  DP_DPA4ComputeCanonicalGraphGPU2(
      dp, d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
      index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
      d_source_order, d_coord, world, nullptr, box, nloc, nall_nodes,
      edge_storage, stream);
}

// API 32 accepts only the original seven swap fields.
static DP_HaloExchange original_halo(const DP_HaloExchange* halo) {
  DP_HaloExchange swaps{};
  if (halo) {
    swaps.nswap = halo->nswap;
    swaps.sendproc = halo->sendproc;
    swaps.recvproc = halo->recvproc;
    swaps.sendnum = halo->sendnum;
    swaps.recvnum = halo->recvnum;
    swaps.firstrecv = halo->firstrecv;
    swaps.d_sendlist = halo->d_sendlist;
  }
  return swaps;
}

void DP_DPA4ComputeCanonicalGraphGPU2(DP_DeepPot* dp,
                                      double* d_atom_energy,
                                      double* d_force,
                                      double* d_virial,
                                      double* d_atom_virial,
                                      const int64_t* d_atype,
                                      const void* d_source,
                                      DP_CanonicalIndexWidth index_width,
                                      const float* d_edge_vec,
                                      const int64_t* d_destination_row_ptr,
                                      const int64_t* d_source_row_ptr,
                                      const int64_t* d_source_order,
                                      const double* d_coord,
                                      void* world,
                                      const DP_HaloExchange* halo,
                                      const double* box,
                                      const int64_t nloc,
                                      const int64_t nall_nodes,
                                      const int64_t edge_storage,
                                      void* stream) {
  auto swaps = original_halo(halo);
  DP_DPA4ComputeCanonicalGraphGPUStep(
      dp, d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
      index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
      d_source_order, d_coord, world, halo ? &swaps : nullptr, box, nloc,
      nall_nodes, edge_storage, stream, nullptr);
}

void DP_DPA4ComputeCanonicalGraphGPUStep(DP_DeepPot* dp,
                                         double* d_atom_energy,
                                         double* d_force,
                                         double* d_virial,
                                         double* d_atom_virial,
                                         const int64_t* d_atype,
                                         const void* d_source,
                                         DP_CanonicalIndexWidth index_width,
                                         const float* d_edge_vec,
                                         const int64_t* d_destination_row_ptr,
                                         const int64_t* d_source_row_ptr,
                                         const int64_t* d_source_order,
                                         const double* d_coord,
                                         void* world,
                                         const DP_HaloExchange* halo,
                                         const double* box,
                                         const int64_t nloc,
                                         const int64_t nall_nodes,
                                         const int64_t edge_storage,
                                         void* stream,
                                         const DP_CanonicalStep* step) {
  DP_REQUIRES_OK(
      dp, dp->dp.compute_canonical_graph_gpu(
              d_atom_energy, d_force, d_virial, d_atom_virial, d_atype,
              d_source, index_width, d_edge_vec, d_destination_row_ptr,
              d_source_row_ptr, d_source_order, d_coord, world, halo, box, nloc,
              nall_nodes, edge_storage, stream, step));
}

bool DP_DeepPotSupportsDeviceEdgeInference(DP_DeepPot* dp) {
  try {
    return dp->dp.supports_device_edge_inference();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepPotUsesFP32EdgeVectors(DP_DeepPot* dp) {
  try {
    return dp->dp.uses_fp32_edge_vectors();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepPotUsesCanonicalGraphInference(DP_DeepPot* dp) {
  try {
    return dp->dp.uses_canonical_graph_inference();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepPotCanonicalGraphRequiresSourceCSR(DP_DeepPot* dp) {
  try {
    return dp->dp.canonical_graph_requires_source_csr();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepPotCanonicalGraphRequiresHalo(DP_DeepPot* dp) {
  try {
    return dp->dp.canonical_graph_requires_halo();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepPotHasLongRange(DP_DeepPot* dp) {
  try {
    return dp->dp.has_long_range();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

// multiple frames
void DP_DeepPotCompute2(DP_DeepPot* dp,
                        const int nframes,
                        const int natoms,
                        const double* coord,
                        const int* atype,
                        const double* cell,
                        const double* fparam,
                        const double* aparam,
                        double* energy,
                        double* force,
                        double* virial,
                        double* atomic_energy,
                        double* atomic_virial) {
  DP_DeepPotCompute_variant<double>(dp, nframes, natoms, coord, atype, cell,
                                    fparam, aparam, energy, force, virial,
                                    atomic_energy, atomic_virial);
}
void DP_DeepSpinCompute2(DP_DeepSpin* dp,
                         const int nframes,
                         const int natoms,
                         const double* coord,
                         const double* spin,
                         const int* atype,
                         const double* cell,
                         const double* fparam,
                         const double* aparam,
                         double* energy,
                         double* force,
                         double* force_mag,
                         double* virial,
                         double* atomic_energy,
                         double* atomic_virial) {
  DP_DeepSpinCompute_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputef2(DP_DeepPot* dp,
                         const int nframes,
                         const int natoms,
                         const float* coord,
                         const int* atype,
                         const float* cell,
                         const float* fparam,
                         const float* aparam,
                         double* energy,
                         float* force,
                         float* virial,
                         float* atomic_energy,
                         float* atomic_virial) {
  DP_DeepPotCompute_variant<float>(dp, nframes, natoms, coord, atype, cell,
                                   fparam, aparam, energy, force, virial,
                                   atomic_energy, atomic_virial);
}

void DP_DeepSpinComputef2(DP_DeepSpin* dp,
                          const int nframes,
                          const int natoms,
                          const float* coord,
                          const float* spin,
                          const int* atype,
                          const float* cell,
                          const float* fparam,
                          const float* aparam,
                          double* energy,
                          float* force,
                          float* force_mag,
                          float* virial,
                          float* atomic_energy,
                          float* atomic_virial) {
  DP_DeepSpinCompute_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeNList2(DP_DeepPot* dp,
                             const int nframes,
                             const int natoms,
                             const double* coord,
                             const int* atype,
                             const double* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             const double* fparam,
                             const double* aparam,
                             double* energy,
                             double* force,
                             double* virial,
                             double* atomic_energy,
                             double* atomic_virial) {
  DP_DeepPotComputeNList_variant<double>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinComputeNList2(DP_DeepSpin* dp,
                              const int nframes,
                              const int natoms,
                              const double* coord,
                              const double* spin,
                              const int* atype,
                              const double* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const double* fparam,
                              const double* aparam,
                              double* energy,
                              double* force,
                              double* force_mag,
                              double* virial,
                              double* atomic_energy,
                              double* atomic_virial) {
  DP_DeepSpinComputeNList_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeNListf2(DP_DeepPot* dp,
                              const int nframes,
                              const int natoms,
                              const float* coord,
                              const int* atype,
                              const float* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const float* fparam,
                              const float* aparam,
                              double* energy,
                              float* force,
                              float* virial,
                              float* atomic_energy,
                              float* atomic_virial) {
  DP_DeepPotComputeNList_variant<float>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial);
}

// charge_spin-aware variants (version 3): same as the version-2 functions
// plus a per-frame charge_spin input (nframes x dim_chg_spin, always double).
void DP_DeepPotCompute3(DP_DeepPot* dp,
                        const int nframes,
                        const int natoms,
                        const double* coord,
                        const int* atype,
                        const double* cell,
                        const double* fparam,
                        const double* aparam,
                        const double* charge_spin,
                        double* energy,
                        double* force,
                        double* virial,
                        double* atomic_energy,
                        double* atomic_virial) {
  DP_DeepPotCompute_variant<double>(dp, nframes, natoms, coord, atype, cell,
                                    fparam, aparam, energy, force, virial,
                                    atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotComputef3(DP_DeepPot* dp,
                         const int nframes,
                         const int natoms,
                         const float* coord,
                         const int* atype,
                         const float* cell,
                         const float* fparam,
                         const float* aparam,
                         const float* charge_spin,
                         double* energy,
                         float* force,
                         float* virial,
                         float* atomic_energy,
                         float* atomic_virial) {
  DP_DeepPotCompute_variant<float>(dp, nframes, natoms, coord, atype, cell,
                                   fparam, aparam, energy, force, virial,
                                   atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotComputeNList3(DP_DeepPot* dp,
                             const int nframes,
                             const int natoms,
                             const double* coord,
                             const int* atype,
                             const double* cell,
                             const int nghost,
                             const DP_Nlist* nlist,
                             const int ago,
                             const double* fparam,
                             const double* aparam,
                             const double* charge_spin,
                             double* energy,
                             double* force,
                             double* virial,
                             double* atomic_energy,
                             double* atomic_virial) {
  DP_DeepPotComputeNList_variant<double>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotComputeNListf3(DP_DeepPot* dp,
                              const int nframes,
                              const int natoms,
                              const float* coord,
                              const int* atype,
                              const float* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const float* fparam,
                              const float* aparam,
                              const float* charge_spin,
                              double* energy,
                              float* force,
                              float* virial,
                              float* atomic_energy,
                              float* atomic_virial) {
  DP_DeepPotComputeNList_variant<float>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinComputeNListf2(DP_DeepSpin* dp,
                               const int nframes,
                               const int natoms,
                               const float* coord,
                               const float* spin,
                               const int* atype,
                               const float* cell,
                               const int nghost,
                               const DP_Nlist* nlist,
                               const int ago,
                               const float* fparam,
                               const float* aparam,
                               double* energy,
                               float* force,
                               float* force_mag,
                               float* virial,
                               float* atomic_energy,
                               float* atomic_virial) {
  DP_DeepSpinComputeNList_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial);
}

// charge_spin-aware spin variants (version 3): same as the version-2 spin
// functions plus a per-frame charge_spin input (nframes x dim_chg_spin).
void DP_DeepSpinCompute3(DP_DeepSpin* dp,
                         const int nframes,
                         const int natoms,
                         const double* coord,
                         const double* spin,
                         const int* atype,
                         const double* cell,
                         const double* fparam,
                         const double* aparam,
                         const double* charge_spin,
                         double* energy,
                         double* force,
                         double* force_mag,
                         double* virial,
                         double* atomic_energy,
                         double* atomic_virial) {
  DP_DeepSpinCompute_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinComputef3(DP_DeepSpin* dp,
                          const int nframes,
                          const int natoms,
                          const float* coord,
                          const float* spin,
                          const int* atype,
                          const float* cell,
                          const float* fparam,
                          const float* aparam,
                          const float* charge_spin,
                          double* energy,
                          float* force,
                          float* force_mag,
                          float* virial,
                          float* atomic_energy,
                          float* atomic_virial) {
  DP_DeepSpinCompute_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinComputeNList3(DP_DeepSpin* dp,
                              const int nframes,
                              const int natoms,
                              const double* coord,
                              const double* spin,
                              const int* atype,
                              const double* cell,
                              const int nghost,
                              const DP_Nlist* nlist,
                              const int ago,
                              const double* fparam,
                              const double* aparam,
                              const double* charge_spin,
                              double* energy,
                              double* force,
                              double* force_mag,
                              double* virial,
                              double* atomic_energy,
                              double* atomic_virial) {
  DP_DeepSpinComputeNList_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial,
      charge_spin);
}

void DP_DeepSpinComputeNListf3(DP_DeepSpin* dp,
                               const int nframes,
                               const int natoms,
                               const float* coord,
                               const float* spin,
                               const int* atype,
                               const float* cell,
                               const int nghost,
                               const DP_Nlist* nlist,
                               const int ago,
                               const float* fparam,
                               const float* aparam,
                               const float* charge_spin,
                               double* energy,
                               float* force,
                               float* force_mag,
                               float* virial,
                               float* atomic_energy,
                               float* atomic_virial) {
  DP_DeepSpinComputeNList_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial,
      charge_spin);
}

void DP_DPA4SpinComputeCanonicalGraphGPU(DP_DeepSpin* dp,
                                         double* d_atom_energy,
                                         double* d_force,
                                         double* d_force_mag,
                                         double* d_virial,
                                         double* d_atom_virial,
                                         const int64_t* d_atype,
                                         const void* d_source,
                                         DP_CanonicalIndexWidth index_width,
                                         const float* d_edge_vec,
                                         const int64_t* d_destination_row_ptr,
                                         const int64_t* d_source_row_ptr,
                                         const int64_t* d_source_order,
                                         const float* d_spin,
                                         int64_t nloc,
                                         int64_t nall_nodes,
                                         int64_t edge_storage,
                                         void* stream) {
  DP_DPA4SpinComputeCanonicalGraphGPU2(
      dp, d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
      d_source, index_width, d_edge_vec, d_destination_row_ptr,
      d_source_row_ptr, d_source_order, d_spin, nullptr, nullptr, nloc,
      nall_nodes, edge_storage, stream);
}

void DP_DPA4SpinComputeCanonicalGraphGPU2(DP_DeepSpin* dp,
                                          double* d_atom_energy,
                                          double* d_force,
                                          double* d_force_mag,
                                          double* d_virial,
                                          double* d_atom_virial,
                                          const int64_t* d_atype,
                                          const void* d_source,
                                          DP_CanonicalIndexWidth index_width,
                                          const float* d_edge_vec,
                                          const int64_t* d_destination_row_ptr,
                                          const int64_t* d_source_row_ptr,
                                          const int64_t* d_source_order,
                                          const float* d_spin,
                                          void* world,
                                          const DP_HaloExchange* halo,
                                          const int64_t nloc,
                                          const int64_t nall_nodes,
                                          const int64_t edge_storage,
                                          void* stream) {
  auto swaps = original_halo(halo);
  DP_DPA4SpinComputeCanonicalGraphGPUStep(
      dp, d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
      d_source, index_width, d_edge_vec, d_destination_row_ptr,
      d_source_row_ptr, d_source_order, d_spin, world, halo ? &swaps : nullptr,
      nloc, nall_nodes, edge_storage, stream, nullptr);
}

void DP_DPA4SpinComputeCanonicalGraphGPUStep(
    DP_DeepSpin* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_force_mag,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const float* d_spin,
    void* world,
    const DP_HaloExchange* halo,
    const int64_t nloc,
    const int64_t nall_nodes,
    const int64_t edge_storage,
    void* stream,
    const DP_CanonicalStep* step) {
  DP_REQUIRES_OK(
      dp, dp->dp.compute_canonical_graph_gpu(
              d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial,
              d_atype, d_source, index_width, d_edge_vec, d_destination_row_ptr,
              d_source_row_ptr, d_source_order, d_spin, world, halo, nloc,
              nall_nodes, edge_storage, stream, step));
}

bool DP_DeepSpinUsesCanonicalGraphInference(DP_DeepSpin* dp) {
  try {
    return dp->dp.uses_canonical_graph_inference();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepSpinCanonicalGraphRequiresSourceCSR(DP_DeepSpin* dp) {
  try {
    return dp->dp.canonical_graph_requires_source_csr();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepSpinCanonicalGraphRequiresHalo(DP_DeepSpin* dp) {
  try {
    return dp->dp.canonical_graph_requires_halo();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

bool DP_DeepSpinUsesNativeSpinScheme(DP_DeepSpin* dp) {
  try {
    return dp->dp.uses_native_spin_scheme();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

// end multiple frames

void DP_DeepPotComputeMixedType(DP_DeepPot* dp,
                                const int nframes,
                                const int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                const double* fparam,
                                const double* aparam,
                                double* energy,
                                double* force,
                                double* virial,
                                double* atomic_energy,
                                double* atomic_virial) {
  DP_DeepPotComputeMixedType_variant<double>(
      dp, nframes, natoms, coord, atype, cell, fparam, aparam, energy, force,
      virial, atomic_energy, atomic_virial);
}

void DP_DeepPotComputeMixedTypef(DP_DeepPot* dp,
                                 const int nframes,
                                 const int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 const float* fparam,
                                 const float* aparam,
                                 double* energy,
                                 float* force,
                                 float* virial,
                                 float* atomic_energy,
                                 float* atomic_virial) {
  DP_DeepPotComputeMixedType_variant<float>(
      dp, nframes, natoms, coord, atype, cell, fparam, aparam, energy, force,
      virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviCompute(DP_DeepPotModelDevi* dp,
                                const int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                double* energy,
                                double* force,
                                double* virial,
                                double* atomic_energy,
                                double* atomic_virial) {
  DP_DeepPotModelDeviCompute_variant<double>(dp, 1, natoms, coord, atype, cell,
                                             NULL, NULL, energy, force, virial,
                                             atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputef(DP_DeepPotModelDevi* dp,
                                 const int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 double* energy,
                                 float* force,
                                 float* virial,
                                 float* atomic_energy,
                                 float* atomic_virial) {
  DP_DeepPotModelDeviCompute_variant<float>(dp, 1, natoms, coord, atype, cell,
                                            NULL, NULL, energy, force, virial,
                                            atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviCompute2(DP_DeepPotModelDevi* dp,
                                 const int nframes,
                                 const int natoms,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 const double* fparam,
                                 const double* aparam,
                                 double* energy,
                                 double* force,
                                 double* virial,
                                 double* atomic_energy,
                                 double* atomic_virial) {
  DP_DeepPotModelDeviCompute_variant<double>(
      dp, nframes, natoms, coord, atype, cell, fparam, aparam, energy, force,
      virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputef2(DP_DeepPotModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  const float* fparam,
                                  const float* aparam,
                                  double* energy,
                                  float* force,
                                  float* virial,
                                  float* atomic_energy,
                                  float* atomic_virial) {
  DP_DeepPotModelDeviCompute_variant<float>(
      dp, nframes, natoms, coord, atype, cell, fparam, aparam, energy, force,
      virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinModelDeviCompute2(DP_DeepSpinModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const double* coord,
                                  const double* spin,
                                  const int* atype,
                                  const double* cell,
                                  const double* fparam,
                                  const double* aparam,
                                  double* energy,
                                  double* force,
                                  double* force_mag,
                                  double* virial,
                                  double* atomic_energy,
                                  double* atomic_virial) {
  DP_DeepSpinModelDeviCompute_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinModelDeviComputef2(DP_DeepSpinModelDevi* dp,
                                   const int nframes,
                                   const int natoms,
                                   const float* coord,
                                   const float* spin,
                                   const int* atype,
                                   const float* cell,
                                   const float* fparam,
                                   const float* aparam,
                                   double* energy,
                                   float* force,
                                   float* force_mag,
                                   float* virial,
                                   float* atomic_energy,
                                   float* atomic_virial) {
  DP_DeepSpinModelDeviCompute_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNList(DP_DeepPotModelDevi* dp,
                                     const int natoms,
                                     const double* coord,
                                     const int* atype,
                                     const double* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     double* energy,
                                     double* force,
                                     double* virial,
                                     double* atomic_energy,
                                     double* atomic_virial) {
  DP_DeepPotModelDeviComputeNList_variant<double>(
      dp, 1, natoms, coord, atype, cell, nghost, nlist, ago, NULL, NULL, energy,
      force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNListf(DP_DeepPotModelDevi* dp,
                                      const int natoms,
                                      const float* coord,
                                      const int* atype,
                                      const float* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      double* energy,
                                      float* force,
                                      float* virial,
                                      float* atomic_energy,
                                      float* atomic_virial) {
  DP_DeepPotModelDeviComputeNList_variant<float>(
      dp, 1, natoms, coord, atype, cell, nghost, nlist, ago, NULL, NULL, energy,
      force, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNList2(DP_DeepPotModelDevi* dp,
                                      const int nframes,
                                      const int natoms,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const double* fparam,
                                      const double* aparam,
                                      double* energy,
                                      double* force,
                                      double* virial,
                                      double* atomic_energy,
                                      double* atomic_virial) {
  DP_DeepPotModelDeviComputeNList_variant<double>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial);
}

void DP_DeepSpinModelDeviComputeNList2(DP_DeepSpinModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const double* spin,
                                       const int* atype,
                                       const double* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const double* fparam,
                                       const double* aparam,
                                       double* energy,
                                       double* force,
                                       double* force_mag,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial) {
  DP_DeepSpinModelDeviComputeNList_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial);
}

void DP_DeepPotModelDeviComputeNListf2(DP_DeepPotModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const float* fparam,
                                       const float* aparam,
                                       double* energy,
                                       float* force,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial) {
  DP_DeepPotModelDeviComputeNList_variant<float>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial);
}

// charge_spin-aware model-deviation variants (version 3).
void DP_DeepPotModelDeviCompute3(DP_DeepPotModelDevi* dp,
                                 const int nframes,
                                 const int natoms,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 const double* fparam,
                                 const double* aparam,
                                 const double* charge_spin,
                                 double* energy,
                                 double* force,
                                 double* virial,
                                 double* atomic_energy,
                                 double* atomic_virial) {
  DP_DeepPotModelDeviCompute_variant<double>(
      dp, nframes, natoms, coord, atype, cell, fparam, aparam, energy, force,
      virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotModelDeviComputef3(DP_DeepPotModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  const float* fparam,
                                  const float* aparam,
                                  const float* charge_spin,
                                  double* energy,
                                  float* force,
                                  float* virial,
                                  float* atomic_energy,
                                  float* atomic_virial) {
  DP_DeepPotModelDeviCompute_variant<float>(
      dp, nframes, natoms, coord, atype, cell, fparam, aparam, energy, force,
      virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotModelDeviComputeNList3(DP_DeepPotModelDevi* dp,
                                      const int nframes,
                                      const int natoms,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const double* fparam,
                                      const double* aparam,
                                      const double* charge_spin,
                                      double* energy,
                                      double* force,
                                      double* virial,
                                      double* atomic_energy,
                                      double* atomic_virial) {
  DP_DeepPotModelDeviComputeNList_variant<double>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepPotModelDeviComputeNListf3(DP_DeepPotModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const float* fparam,
                                       const float* aparam,
                                       const float* charge_spin,
                                       double* energy,
                                       float* force,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial) {
  DP_DeepPotModelDeviComputeNList_variant<float>(
      dp, nframes, natoms, coord, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinModelDeviComputeNListf2(DP_DeepSpinModelDevi* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const float* spin,
                                        const int* atype,
                                        const float* cell,
                                        const int nghost,
                                        const DP_Nlist* nlist,
                                        const int ago,
                                        const float* fparam,
                                        const float* aparam,
                                        double* energy,
                                        float* force,
                                        float* force_mag,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial) {
  DP_DeepSpinModelDeviComputeNList_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial);
}

// charge_spin-aware spin model deviation variants (version 3): same as the
// version-2 functions plus a per-frame charge_spin input (nframes x
// dim_chg_spin).
void DP_DeepSpinModelDeviCompute3(DP_DeepSpinModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const double* coord,
                                  const double* spin,
                                  const int* atype,
                                  const double* cell,
                                  const double* fparam,
                                  const double* aparam,
                                  const double* charge_spin,
                                  double* energy,
                                  double* force,
                                  double* force_mag,
                                  double* virial,
                                  double* atomic_energy,
                                  double* atomic_virial) {
  DP_DeepSpinModelDeviCompute_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinModelDeviComputef3(DP_DeepSpinModelDevi* dp,
                                   const int nframes,
                                   const int natoms,
                                   const float* coord,
                                   const float* spin,
                                   const int* atype,
                                   const float* cell,
                                   const float* fparam,
                                   const float* aparam,
                                   const float* charge_spin,
                                   double* energy,
                                   float* force,
                                   float* force_mag,
                                   float* virial,
                                   float* atomic_energy,
                                   float* atomic_virial) {
  DP_DeepSpinModelDeviCompute_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, fparam, aparam, energy,
      force, force_mag, virial, atomic_energy, atomic_virial, charge_spin);
}

void DP_DeepSpinModelDeviComputeNList3(DP_DeepSpinModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const double* spin,
                                       const int* atype,
                                       const double* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const double* fparam,
                                       const double* aparam,
                                       const double* charge_spin,
                                       double* energy,
                                       double* force,
                                       double* force_mag,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial) {
  DP_DeepSpinModelDeviComputeNList_variant<double>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial,
      charge_spin);
}

void DP_DeepSpinModelDeviComputeNListf3(DP_DeepSpinModelDevi* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const float* spin,
                                        const int* atype,
                                        const float* cell,
                                        const int nghost,
                                        const DP_Nlist* nlist,
                                        const int ago,
                                        const float* fparam,
                                        const float* aparam,
                                        const float* charge_spin,
                                        double* energy,
                                        float* force,
                                        float* force_mag,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial) {
  DP_DeepSpinModelDeviComputeNList_variant<float>(
      dp, nframes, natoms, coord, spin, atype, cell, nghost, nlist, ago, fparam,
      aparam, energy, force, force_mag, virial, atomic_energy, atomic_virial,
      charge_spin);
}

// base model methods
const char* DP_DeepBaseModelGetTypeMap(DP_DeepBaseModel* dpbase) {
  std::string type_map;
  dpbase->dpbase.get_type_map(type_map);
  return string_to_char(type_map);
}

const char* DP_DeepBaseModelGetCitationKey(const DP_DeepBaseModel* dpbase,
                                           size_t index) {
  const auto& keys = dpbase->dpbase.get_citation_keys();
  return index < keys.size() ? keys[index].c_str() : nullptr;
}

double DP_DeepBaseModelGetCutoff(DP_DeepBaseModel* dpbase) {
  return dpbase->dpbase.cutoff();
}

int DP_DeepBaseModelGetNumbTypes(DP_DeepBaseModel* dpbase) {
  return dpbase->dpbase.numb_types();
}

int DP_DeepBaseModelGetNumbTypesSpin(DP_DeepBaseModel* dpbase) {
  return dpbase->dpbase.numb_types_spin();
}

int DP_DeepBaseModelGetDimFParam(DP_DeepBaseModel* dpbase) {
  return dpbase->dfparam;
}

int DP_DeepBaseModelGetDimAParam(DP_DeepBaseModel* dpbase) {
  return dpbase->daparam;
}

bool DP_DeepBaseModelIsAParamNAll(DP_DeepBaseModel* dpbase) {
  return dpbase->aparam_nall;
}

bool DP_DeepBaseModelHasDefaultFParam(DP_DeepBaseModel* dpbase) {
  return dpbase->has_default_fparam;
}

bool DP_DeepBaseModelRequiresGlobalNatoms(DP_DeepBaseModel* dpbase) {
  return dpbase->dpbase.requires_global_natoms();
}

void DP_DeepBaseModelSetGlobalNatoms(DP_DeepBaseModel* dpbase, int64_t count) {
  DP_REQUIRES_OK(dpbase, dpbase->dpbase.set_global_natoms(count));
}

const char* DP_DeepBaseModelCheckOK(DP_DeepBaseModel* dpbase) {
  return string_to_char(dpbase->exception);
}

double DP_DeepBaseModelDeviGetCutoff(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->dpbase.cutoff();
}

int DP_DeepBaseModelDeviGetNumbTypes(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->dpbase.numb_types();
}

int DP_DeepBaseModelDeviGetNumbTypesSpin(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->dpbase.numb_types_spin();
}

int DP_DeepBaseModelDeviGetDimFParam(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->dfparam;
}

int DP_DeepBaseModelDeviGetDimAParam(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->daparam;
}

bool DP_DeepBaseModelDeviIsAParamNAll(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->aparam_nall;
}

bool DP_DeepBaseModelDeviHasDefaultFParam(DP_DeepBaseModelDevi* dpbase) {
  return dpbase->has_default_fparam;
}

const char* DP_DeepBaseModelDeviCheckOK(DP_DeepBaseModelDevi* dpbase) {
  return string_to_char(dpbase->exception);
}

// DeepPot methods
const char* DP_DeepPotGetTypeMap(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetTypeMap(static_cast<DP_DeepBaseModel*>(dp));
}

double DP_DeepPotGetCutoff(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetCutoff(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepPotGetNumbTypes(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetNumbTypes(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepPotGetNumbTypesSpin(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetNumbTypesSpin(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepPotGetDimFParam(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetDimFParam(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepPotGetDimAParam(DP_DeepPot* dp) {
  return DP_DeepBaseModelGetDimAParam(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepPotGetDimChgSpin(DP_DeepPot* dp) { return dp->dp.dim_chg_spin(); }

void DP_DeepPotSetChargeSpin(DP_DeepPot* dp,
                             const double* charge_spin,
                             const int numb_chg_spin) {
  DP_REQUIRES_OK(
      dp, dp->dp.set_charge_spin(deepmd::c_api_internal::copy_charge_spin(
              charge_spin, numb_chg_spin, dp->dp.dim_chg_spin())));
}

int DP_DeepSpinGetDimChgSpin(DP_DeepSpin* dp) { return dp->dp.dim_chg_spin(); }

void DP_DeepSpinSetChargeSpin(DP_DeepSpin* dp,
                              const double* charge_spin,
                              const int numb_chg_spin) {
  DP_REQUIRES_OK(
      dp, dp->dp.set_charge_spin(deepmd::c_api_internal::copy_charge_spin(
              charge_spin, numb_chg_spin, dp->dp.dim_chg_spin())));
}

bool DP_DeepPotIsAParamNAll(DP_DeepPot* dp) {
  return DP_DeepBaseModelIsAParamNAll(static_cast<DP_DeepBaseModel*>(dp));
}

bool DP_DeepPotHasDefaultFParam(DP_DeepPot* dp) {
  return DP_DeepBaseModelHasDefaultFParam(static_cast<DP_DeepBaseModel*>(dp));
}

const char* DP_DeepPotCheckOK(DP_DeepPot* dp) {
  return DP_DeepBaseModelCheckOK(static_cast<DP_DeepBaseModel*>(dp));
}

double DP_DeepPotModelDeviGetCutoff(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetCutoff(static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepPotModelDeviGetNumbTypes(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypes(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepPotModelDeviGetNumbTypesSpin(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypesSpin(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepPotModelDeviGetDimFParam(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimFParam(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepPotModelDeviGetDimAParam(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimAParam(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepPotModelDeviGetDimChgSpin(DP_DeepPotModelDevi* dp) {
  return dp->dp.dim_chg_spin();
}

bool DP_DeepPotModelDeviHasLongRange(DP_DeepPotModelDevi* dp) {
  try {
    return dp->dp.has_long_range();
  } catch (deepmd::deepmd_exception& ex) {
    dp->exception = std::string(ex.what());
    return false;
  }
}

void DP_DeepPotModelDeviSetChargeSpin(DP_DeepPotModelDevi* dp,
                                      const double* charge_spin,
                                      const int numb_chg_spin) {
  DP_REQUIRES_OK(
      dp, dp->dp.set_charge_spin(deepmd::c_api_internal::copy_charge_spin(
              charge_spin, numb_chg_spin, dp->dp.dim_chg_spin())));
}

bool DP_DeepPotModelDeviIsAParamNAll(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviIsAParamNAll(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

bool DP_DeepPotModelDeviHasDefaultFParam(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviHasDefaultFParam(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

const char* DP_DeepPotModelDeviCheckOK(DP_DeepPotModelDevi* dp) {
  return DP_DeepBaseModelDeviCheckOK(static_cast<DP_DeepBaseModelDevi*>(dp));
}

// DeepSpin methods
const char* DP_DeepSpinGetTypeMap(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetTypeMap(static_cast<DP_DeepBaseModel*>(dp));
}

double DP_DeepSpinGetCutoff(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetCutoff(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepSpinGetNumbTypes(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetNumbTypes(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepSpinGetNumbTypesSpin(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetNumbTypesSpin(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepSpinGetUseSpin(DP_DeepSpin* dp, int* flags, int capacity) {
  try {
    const auto values = dp->dp.get_use_spin();
    if (capacity < 0 || values.size() > static_cast<size_t>(capacity) ||
        (!flags && !values.empty())) {
      throw deepmd::deepmd_exception(
          "Output buffer too short for magnetic-type flags");
    }
    std::copy(values.begin(), values.end(), flags);
    return static_cast<int>(values.size());
  } catch (const deepmd::deepmd_exception& ex) {
    dp->exception = ex.what();
    return -1;
  }
}

int DP_DeepSpinGetDimFParam(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetDimFParam(static_cast<DP_DeepBaseModel*>(dp));
}

int DP_DeepSpinGetDimAParam(DP_DeepSpin* dp) {
  return DP_DeepBaseModelGetDimAParam(static_cast<DP_DeepBaseModel*>(dp));
}

bool DP_DeepSpinIsAParamNAll(DP_DeepSpin* dp) {
  return DP_DeepBaseModelIsAParamNAll(static_cast<DP_DeepBaseModel*>(dp));
}

bool DP_DeepSpinHasDefaultFParam(DP_DeepSpin* dp) {
  return DP_DeepBaseModelHasDefaultFParam(static_cast<DP_DeepBaseModel*>(dp));
}

const char* DP_DeepSpinCheckOK(DP_DeepSpin* dp) {
  return DP_DeepBaseModelCheckOK(static_cast<DP_DeepBaseModel*>(dp));
}

double DP_DeepSpinModelDeviGetCutoff(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetCutoff(static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepSpinModelDeviGetNumbTypes(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypes(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepSpinModelDeviGetNumbTypesSpin(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetNumbTypesSpin(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepSpinModelDeviGetDimFParam(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimFParam(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepSpinModelDeviGetDimAParam(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviGetDimAParam(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

int DP_DeepSpinModelDeviGetDimChgSpin(DP_DeepSpinModelDevi* dp) {
  return dp->dp.dim_chg_spin();
}

void DP_DeepSpinModelDeviSetChargeSpin(DP_DeepSpinModelDevi* dp,
                                       const double* charge_spin,
                                       const int numb_chg_spin) {
  DP_REQUIRES_OK(
      dp, dp->dp.set_charge_spin(deepmd::c_api_internal::copy_charge_spin(
              charge_spin, numb_chg_spin, dp->dp.dim_chg_spin())));
}

bool DP_DeepSpinModelDeviIsAParamNAll(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviIsAParamNAll(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

bool DP_DeepSpinModelDeviHasDefaultFParam(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviHasDefaultFParam(
      static_cast<DP_DeepBaseModelDevi*>(dp));
}

const char* DP_DeepSpinModelDeviCheckOK(DP_DeepSpinModelDevi* dp) {
  return DP_DeepBaseModelDeviCheckOK(static_cast<DP_DeepBaseModelDevi*>(dp));
}

void DP_DeepTensorComputeTensor(DP_DeepTensor* dt,
                                const int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                double** tensor,
                                int* size) {
  DP_DeepTensorComputeTensor_variant<double>(dt, natoms, coord, atype, cell,
                                             tensor, size);
}

void DP_DeepTensorComputeTensorf(DP_DeepTensor* dt,
                                 const int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 float** tensor,
                                 int* size) {
  DP_DeepTensorComputeTensor_variant<float>(dt, natoms, coord, atype, cell,
                                            tensor, size);
}

void DP_DeepTensorComputeTensorNList(DP_DeepTensor* dt,
                                     const int natoms,
                                     const double* coord,
                                     const int* atype,
                                     const double* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     double** tensor,
                                     int* size) {
  DP_DeepTensorComputeTensorNList_variant<double>(
      dt, natoms, coord, atype, cell, nghost, nlist, tensor, size);
}

void DP_DeepTensorComputeTensorNListf(DP_DeepTensor* dt,
                                      const int natoms,
                                      const float* coord,
                                      const int* atype,
                                      const float* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      float** tensor,
                                      int* size) {
  DP_DeepTensorComputeTensorNList_variant<float>(dt, natoms, coord, atype, cell,
                                                 nghost, nlist, tensor, size);
}

void DP_DeepTensorCompute(DP_DeepTensor* dt,
                          const int natoms,
                          const double* coord,
                          const int* atype,
                          const double* cell,
                          double* global_tensor,
                          double* force,
                          double* virial,
                          double** atomic_tensor,
                          double* atomic_virial,
                          int* size_at) {
  DP_DeepTensorCompute_variant<double>(dt, natoms, coord, atype, cell,
                                       global_tensor, force, virial,
                                       atomic_tensor, atomic_virial, size_at);
}

void DP_DeepTensorComputef(DP_DeepTensor* dt,
                           const int natoms,
                           const float* coord,
                           const int* atype,
                           const float* cell,
                           float* global_tensor,
                           float* force,
                           float* virial,
                           float** atomic_tensor,
                           float* atomic_virial,
                           int* size_at) {
  DP_DeepTensorCompute_variant<float>(dt, natoms, coord, atype, cell,
                                      global_tensor, force, virial,
                                      atomic_tensor, atomic_virial, size_at);
}

void DP_DeepTensorComputeNList(DP_DeepTensor* dt,
                               const int natoms,
                               const double* coord,
                               const int* atype,
                               const double* cell,
                               const int nghost,
                               const DP_Nlist* nlist,
                               double* global_tensor,
                               double* force,
                               double* virial,
                               double** atomic_tensor,
                               double* atomic_virial,
                               int* size_at) {
  DP_DeepTensorComputeNList_variant<double>(
      dt, natoms, coord, atype, cell, nghost, nlist, global_tensor, force,
      virial, atomic_tensor, atomic_virial, size_at);
}

void DP_DeepTensorComputeNListf(DP_DeepTensor* dt,
                                const int natoms,
                                const float* coord,
                                const int* atype,
                                const float* cell,
                                const int nghost,
                                const DP_Nlist* nlist,
                                float* global_tensor,
                                float* force,
                                float* virial,
                                float** atomic_tensor,
                                float* atomic_virial,
                                int* size_at) {
  DP_DeepTensorComputeNList_variant<float>(
      dt, natoms, coord, atype, cell, nghost, nlist, global_tensor, force,
      virial, atomic_tensor, atomic_virial, size_at);
}

double DP_DeepTensorGetCutoff(DP_DeepTensor* dt) { return dt->dt.cutoff(); }

int DP_DeepTensorGetNumbTypes(DP_DeepTensor* dt) { return dt->dt.numb_types(); }

int DP_DeepTensorGetOutputDim(DP_DeepTensor* dt) { return dt->dt.output_dim(); }

int* DP_DeepTensorGetSelTypes(DP_DeepTensor* dt) {
  return (int*)&(dt->dt.sel_types())[0];
}

int DP_DeepTensorGetNumbSelTypes(DP_DeepTensor* dt) {
  return dt->dt.sel_types().size();
}

const char* DP_DeepTensorGetTypeMap(DP_DeepTensor* dt) {
  std::string type_map;
  dt->dt.get_type_map(type_map);
  return string_to_char(type_map);
}

const char* DP_DeepTensorCheckOK(DP_DeepTensor* dt) {
  return string_to_char(dt->exception);
}

void DP_DipoleChargeModifierComputeNList(DP_DipoleChargeModifier* dcm,
                                         const int natom,
                                         const double* coord,
                                         const int* atype,
                                         const double* cell,
                                         const int* pairs,
                                         const int npairs,
                                         const double* delef_,
                                         const int nghost,
                                         const DP_Nlist* nlist,
                                         double* dfcorr_,
                                         double* dvcorr_) {
  DP_DipoleChargeModifierComputeNList_variant<double>(
      dcm, natom, coord, atype, cell, pairs, npairs, delef_, nghost, nlist,
      dfcorr_, dvcorr_);
}

void DP_DipoleChargeModifierComputeNListf(DP_DipoleChargeModifier* dcm,
                                          const int natom,
                                          const float* coord,
                                          const int* atype,
                                          const float* cell,
                                          const int* pairs,
                                          const int npairs,
                                          const float* delef_,
                                          const int nghost,
                                          const DP_Nlist* nlist,
                                          float* dfcorr_,
                                          float* dvcorr_) {
  DP_DipoleChargeModifierComputeNList_variant<float>(
      dcm, natom, coord, atype, cell, pairs, npairs, delef_, nghost, nlist,
      dfcorr_, dvcorr_);
}

double DP_DipoleChargeModifierGetCutoff(DP_DipoleChargeModifier* dcm) {
  return dcm->dcm.cutoff();
}

int DP_DipoleChargeModifierGetNumbTypes(DP_DipoleChargeModifier* dcm) {
  return dcm->dcm.numb_types();
}

int* DP_DipoleChargeModifierGetSelTypes(DP_DipoleChargeModifier* dcm) {
  return (int*)&(dcm->dcm.sel_types())[0];
}

int DP_DipoleChargeModifierGetNumbSelTypes(DP_DipoleChargeModifier* dcm) {
  return dcm->dcm.sel_types().size();
}

const char* DP_DipoleChargeModifierCheckOK(DP_DipoleChargeModifier* dcm) {
  return string_to_char(dcm->exception);
}

void DP_ConvertPbtxtToPb(const char* c_pbtxt, const char* c_pb) {
  std::string pbtxt(c_pbtxt);
  std::string pb(c_pb);
  deepmd::convert_pbtxt_to_pb(pbtxt, pb);
}

void DP_PrintSummary(const char* c_pre) {
  std::string pre(c_pre);
  deepmd::print_summary(pre);
}

const char* DP_ReadFileToChar(const char* c_model) {
  std::string model(c_model);
  std::string file_content;
  deepmd::read_file_to_string(model, file_content);
  // Preserve exact bytes — see issue #5620 for why trimming is wrong here.
  return string_to_char_exact(file_content);
}

const char* DP_ReadFileToChar2(const char* c_model, int* size) {
  std::string model(c_model);
  std::string file_content;
  try {
    deepmd::read_file_to_string(model, file_content);
  } catch (deepmd::deepmd_exception& ex) {
    // use negative size to indicate error
    std::string error_message = std::string(ex.what());
    *size = -error_message.size();
    return string_to_char(error_message);
  }
  // Record the exact file size before any conversion.  We must use
  // string_to_char_exact (not string_to_char) so that trailing
  // whitespace is preserved and the returned buffer has exactly *size
  // bytes — otherwise the C++ wrapper would reconstruct a string that
  // over-reads the shorter allocation.  See issue #5620.
  if (file_content.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    std::string error_message =
        "File is too large to be read into a char buffer via this API";
    *size = -static_cast<int>(error_message.size());
    return string_to_char(error_message);
  }
  *size = static_cast<int>(file_content.size());
  return string_to_char_exact(file_content);
}

void DP_SelectByType(const int natoms,
                     const int* atype,
                     const int nghost,
                     const int nsel_type,
                     const int* sel_type,
                     int* fwd_map,
                     int* nreal,
                     int* bkw_map,
                     int* nghost_real) {
  std::vector<int> atype_(atype, atype + natoms);
  std::vector<int> sel_type_(sel_type, sel_type + nsel_type);
  std::vector<int> fwd_map_, bkw_map_;
  int nghost_real_;
  deepmd::select_by_type(fwd_map_, bkw_map_, nghost_real_,
                         std::vector<double>(), atype_, nghost, sel_type_);
  if (fwd_map) {
    std::copy(fwd_map_.begin(), fwd_map_.end(), fwd_map);
  }
  if (bkw_map) {
    std::copy(bkw_map_.begin(), bkw_map_.end(), bkw_map);
  }
  if (nreal) {
    *nreal = bkw_map_.size();
  }
  if (nghost_real) {
    *nghost_real = nghost_real_;
  }
}

void DP_SelectMapInt(const int* in,
                     const int* fwd_map,
                     const int stride,
                     const int nall1,
                     const int nall2,
                     int* out) {
  std::vector<int> in_(in, in + stride * nall1);
  std::vector<int> fwd_map_(fwd_map, fwd_map + nall1);
  std::vector<int> out_(static_cast<size_t>(stride) * nall2);
  deepmd::select_map(out_, in_, fwd_map_, stride);
  if (out) {
    std::copy(out_.begin(), out_.end(), out);
  }
}

void DP_DeleteChar(const char* c_str) { delete[] c_str; }

}  // extern "C"
