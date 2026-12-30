// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deepmd_fparam_dedn.h"
#include "compute_deeptensor_atom.h"
#include "deepmd_version.h"
#include "lammpsplugin.h"
#ifdef LMP_KOKKOS
#include "pair_deepmd_kokkos.h"
#include "pair_dpa4spin_kokkos.h"
#endif
#include "pair_deepmd.h"
#include "pair_deepspin.h"
#include "pair_dpa4spin.h"
#include "version.h"

using namespace LAMMPS_NS;

namespace {
template <class Style>
void* create_pair(void* lmp) {
  return static_cast<Pair*>(new Style(static_cast<LAMMPS*>(lmp)));
}

template <class Style>
void* create_compute(void* lmp, int narg, char** arg) {
  return static_cast<Compute*>(new Style(static_cast<LAMMPS*>(lmp), narg, arg));
}
}  // namespace

extern "C" void lammpsplugin_init(void* lmp, void* handle, void* regfunc) {
  const auto register_plugin = reinterpret_cast<lammpsplugin_regfunc>(regfunc);
  const auto metadata = [&](const char* style, const char* name,
                            const char* info, const char* author) {
    lammpsplugin_t plugin{};
    plugin.version = LAMMPS_VERSION;
    plugin.style = style;
    plugin.name = name;
    plugin.info = info;
    plugin.author = author;
    plugin.handle = handle;
    return plugin;
  };
  const auto pair = [&](const char* name, const char* info, const char* author,
                        lammpsplugin_factory1* create) {
    auto plugin = metadata("pair", name, info, author);
    plugin.creator.v1 = create;
    register_plugin(&plugin, lmp);
  };
  const auto compute = [&](const char* name, const char* info,
                           const char* author, lammpsplugin_factory2* create) {
    auto plugin = metadata("compute", name, info, author);
    plugin.creator.v2 = create;
    register_plugin(&plugin, lmp);
  };

  pair("deepmd", "deepmd pair style " STR_GIT_SUMM, "Han Wang",
       create_pair<PairDeepMD>);
#ifdef LMP_KOKKOS
  // LAMMPS resolves all suffixes through plugin registration. The Kokkos
  // styles require CUDA. For host evaluation use deepmd or dpa4spin without
  // a suffix.
  constexpr auto deepmd_info = "deepmd Kokkos pair style " STR_GIT_SUMM;
  constexpr auto spin_info = "dpa4spin Kokkos pair style " STR_GIT_SUMM;
  for (const char* name : {"deepmd/kk", "deepmd/kk/device"}) {
    pair(name, deepmd_info, "Tiancheng Li",
         create_pair<PairDeepMDKokkos<LMPDeviceType>>);
  }
  pair("deepmd/kk/host", deepmd_info, "Tiancheng Li",
       create_pair<PairDeepMDKokkos<LMPHostType>>);
  for (const char* name : {"dpa4spin/kk", "dpa4spin/kk/device"}) {
    pair(name, spin_info, "Tiancheng Li",
         create_pair<PairDPA4SpinKokkos<LMPDeviceType>>);
  }
  pair("dpa4spin/kk/host", spin_info, "Tiancheng Li",
       create_pair<PairDPA4SpinKokkos<LMPHostType>>);
#endif
  pair("deepspin", "deepspin pair style " STR_GIT_SUMM, "Duo Zhang",
       create_pair<PairDeepSpin>);
  pair("dpa4spin", "dpa4spin pair style " STR_GIT_SUMM, "Tiancheng Li",
       create_pair<PairDPA4Spin>);
  compute("deeptensor/atom", "compute deeptensor/atom " STR_GIT_SUMM,
          "Han Wang", create_compute<ComputeDeeptensorAtom>);
  compute("deepmd/fparam/dedn", "compute deepmd/fparam/dedn " STR_GIT_SUMM,
          "Li Fu", create_compute<ComputeDeepmdFparamDedn>);
}
