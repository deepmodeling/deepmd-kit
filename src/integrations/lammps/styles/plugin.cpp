// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deepmd_fparam_dedn.h"
#include "compute_deeptensor_atom.h"
#include "error.h"
#include "lammps.h"
#include "lammpsplugin.h"
#include "pair_deepmd.h"
#include "version.h"

#ifdef LMP_KOKKOS
#include "kokkos/pair_style.h"
#endif

using namespace LAMMPS_NS;

namespace {
using Style = PairDeepMD::ModelStyle;

template <class PairType, Style style>
void* create_pair(void* host) {
  return static_cast<Pair*>(new PairType(static_cast<LAMMPS*>(host), style));
}

template <class ComputeType>
void* create_compute(void* host, int narg, char** arg) {
  return static_cast<Compute*>(
      new ComputeType(static_cast<LAMMPS*>(host), narg, arg));
}
}  // namespace

extern "C" void lammpsplugin_init(void* host, void* handle, void* regfunc) {
  char message[512]{};
  DP_Error error{message, sizeof(message), 0, 0};
  auto status = dp_initialize(DP_ABI_VERSION, DP_BUILD_ID, &error);
  if (status != DP_OK) {
    static_cast<LAMMPS*>(host)->error->all(
        FLERR, "Cannot load DeePMD SDK (status {}): {}", status, message);
  }
  const auto register_plugin = reinterpret_cast<lammpsplugin_regfunc>(regfunc);
  lammpsplugin_t plugin{};
  plugin.version = LAMMPS_VERSION;
  plugin.handle = handle;
  plugin.info = "DeePMD-kit " DP_BUILD_ID;
  auto pair = [&](const char* name, const char* author,
                  lammpsplugin_factory1* creator) {
    plugin.style = "pair";
    plugin.name = name;
    plugin.author = author;
    plugin.creator.v1 = creator;
    register_plugin(&plugin, host);
  };
  auto compute = [&](const char* name, const char* author,
                     lammpsplugin_factory2* creator) {
    plugin.style = "compute";
    plugin.name = name;
    plugin.author = author;
    plugin.creator.v2 = creator;
    register_plugin(&plugin, host);
  };
  pair("deepmd", "Han Wang", create_pair<PairDeepMDHost, Style::DeepMD>);
#ifdef DEEPMD_LMP_SPIN
  pair("deepspin", "Duo Zhang", create_pair<PairDeepMDHost, Style::DeepSpin>);
  pair("dpa4spin", "Tiancheng Li",
       create_pair<PairDeepMDHost, Style::DPA4Spin>);
#endif
#ifdef LMP_KOKKOS
  for (const char* name : {"deepmd/kk", "deepmd/kk/device"}) {
    pair(name, "Tiancheng Li", create_pair<PairDeepMDKokkos, Style::DeepMD>);
  }
#ifdef DEEPMD_LMP_SPIN
  for (const char* name : {"dpa4spin/kk", "dpa4spin/kk/device"}) {
    pair(name, "Tiancheng Li", create_pair<PairDeepMDKokkos, Style::DPA4Spin>);
  }
#endif
#endif
  compute("deeptensor/atom", "Han Wang", create_compute<ComputeDeeptensorAtom>);
  compute("deepmd/fparam/dedn", "Li Fu",
          create_compute<ComputeDeepmdFparamDedn>);
}
