// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cmath>

#include "atom.h"
#include "error.h"
#include "pair_deepmd.h"

using namespace LAMMPS_NS;

int64_t PairDeepMDHost::prepare_frame(const StepParameters& params) {
  return frame.prepare(list, type_idx_map, dist_unit_cvt_factor, params);
}

deepmd::Result PairDeepMDHost::submit_member(int index,
                                             const OutputRequest& request,
                                             const StepParameters& params) {
  return frame.evaluate(models[index], request, params);
}

const HostOutput& PairDeepMDHost::read_member(int index,
                                              deepmd::Result& result,
                                              const OutputRequest& request,
                                              bool) {
  auto& out = index == 0 ? driver : comparison;
  frame.read(result, "force", 3, out.force);
  if (request.has("force_mag")) {
    frame.read(result, "force_mag", 3, out.magnetic, &out.magnetic_valid);
  }
  if (request.has("virial")) {
    frame.read(result, "virial", 9, out.virial);
  }
  if (request.has("energy")) {
    frame.read(result, "energy", 1, out.energy);
  }
  if (request.has("atom_energy")) {
    frame.read(result, "atom_energy", 1, out.atom_energy);
  }
  if (request.has("atom_virial")) {
    frame.read(result, "atom_virial", 9, out.atom_virial);
  }
  result.release();
  return out;
}

void PairDeepMDHost::stage_forces() {
  const double factor = scale[1][1];
  for (int i = 0; i < atom->nlocal; ++i) {
    if (type_idx_map[atom->type[i] - 1] < 0) {
      continue;
    }
    const bool magnetic = !driver.magnetic.empty() && driver.magnetic_valid[i];
    for (int k = 0; k < 3; ++k) {
      const size_t offset = 3 * static_cast<size_t>(i) + k;
      auto& f = driver.force[offset];
      f = atom->f[i][k] + factor * f * force_unit_cvt_factor;
      if (!std::isfinite(f)) {
        throw deepmd::Error(DP_INVALID_PROGRAM,
                            "Nonfinite DeePMD force in LAMMPS units");
      }
      if (magnetic) {
        auto& fm = driver.magnetic[offset];
        fm = atom->fm[i][k] +
             factor * fm * atom->sp[i][3] * precession_unit_cvt_factor;
        if (!std::isfinite(fm)) {
          throw deepmd::Error(DP_INVALID_PROGRAM,
                              "Nonfinite DeePMD force_mag in LAMMPS units");
        }
      }
    }
  }
}

void PairDeepMDHost::tally() {
  for (int i = 0; i < atom->nlocal; ++i) {
    if (type_idx_map[atom->type[i] - 1] < 0) {
      continue;
    }
    const size_t offset = 3 * static_cast<size_t>(i);
    std::copy_n(driver.force.data() + offset, 3, atom->f[i]);
    if (!driver.magnetic.empty() && driver.magnetic_valid[i]) {
      std::copy_n(driver.magnetic.data() + offset, 3, atom->fm[i]);
    }
  }
  tally_scalars(driver);
}

double PairDeepMDHost::fparam_derivative(const ParameterReference& source,
                                         double delta) {
  if (models.size() != 1) {
    error->all(
        FLERR,
        "compute deepmd/fparam/dedn requires one model in pair_style deepmd.");
  }
  if (!initialized || !list) {
    error->all(
        FLERR,
        "deepmd/fparam/dedn requires run 0 after pair_style or pair_coeff");
  }
  auto params = step_parameters(&source);
  try {
    auto& model = models.front();
    OutputRequest request;
    request.add("energy");
    const auto slots = prepare_frame(params);
    model.bind(stream.device, domain->nonperiodic ? DP_OPEN : DP_PERIODIC,
               request, slots);
    const bool fp32 = model.input("fparam")->dtype == DP_FLOAT32;
    const auto rounded = [fp32](double x) -> double {
      return fp32 ? static_cast<float>(x) : x;
    };
    const auto x = params.frame[0];
    const double lower = rounded(x - delta), center = rounded(x),
                 upper = rounded(x + delta);
    const auto width = upper - lower;
    if (!(lower < center && center < upper && std::isfinite(width))) {
      error->all(
          FLERR,
          "compute deepmd/fparam/dedn requires distinct finite perturbations "
          "on both sides of the source. Check the source and adjust delta.");
    }
    const auto energy = [&](double value) {
      params.frame[0] = value;
      auto result = frame.evaluate(model, request, params);
      std::vector<double> e;
      frame.read(result, "energy", 1, e);
      result.release();
      return e[0];
    };
    const auto plus = energy(upper);
    return (plus - energy(lower)) * scale[1][1] * ener_unit_cvt_factor / width;
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
}
