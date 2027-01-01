// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <string_view>
#include <utility>

#include "atom.h"
#include "citeme.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair_deepmd.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;
using namespace std;

namespace {
// Compare the extent before the payload so every rank enters the same
// collectives, including ranks that omitted an optional value.
template <typename Sequence>
void require_same(LAMMPS* lmp,
                  const Sequence& values,
                  MPI_Datatype type,
                  const char* name) {
  int size = static_cast<int>(values.size());
  MPI_Bcast(&size, 1, MPI_INT, 0, lmp->world);
  auto reference = values;
  reference.resize(size);
  if (size) {
    MPI_Bcast(reference.data(), size, type, 0, lmp->world);
  }
  int mismatch = values != reference;
  MPI_Allreduce(MPI_IN_PLACE, &mismatch, 1, MPI_INT, MPI_MAX, lmp->world);
  if (mismatch) {
    lmp->error->all(FLERR, "Different {} on the simulation ranks.", name);
  }
}

enum class Option {
  Unknown,
  OutFreq,
  OutFile,
  Atomic,
  Relative,
  RelativeV,
  RelativeMag,
  FirstAtomId,
  ChargeSpin,
  Frame,
  Atom,
  FrameCompute,
  AtomCompute,
  FrameFix,
  AtomFix,
  Temperature
};

Option option_for(std::string_view word) {
  static constexpr std::pair<std::string_view, Option> options[] = {
      {"out_freq", Option::OutFreq},
      {"out_file", Option::OutFile},
      {"atomic", Option::Atomic},
      {"relative", Option::Relative},
      {"relative_v", Option::RelativeV},
      {"relative_mag", Option::RelativeMag},
      {"first_atom_id", Option::FirstAtomId},
      {"charge_spin", Option::ChargeSpin},
      {"fparam", Option::Frame},
      {"aparam", Option::Atom},
      {"fparam_from_compute", Option::FrameCompute},
      {"aparam_from_compute", Option::AtomCompute},
      {"fparam_from_fix", Option::FrameFix},
      {"aparam_from_fix", Option::AtomFix},
      {"ttm", Option::Temperature},
  };
  for (const auto& [name, option] : options) {
    if (word == name) {
      return option;
    }
  }
  return Option::Unknown;
}
}  // namespace

vector<string> PairDeepMD::model_paths(int narg, char** arg) const {
  int count = 0;
  while (count < narg && option_for(arg[count]) == Option::Unknown) {
    ++count;
  }
  if (count == 0) {
    error->all(FLERR, "Specify the model paths before the pair_style options.");
  }
  return vector<string>(arg, arg + count);
}

ModelDeviation::Options PairDeepMD::parse_options(int narg,
                                                  char** arg,
                                                  int iarg) {
  ModelDeviation::Options output;
  frame_source = {};
  atom_source = {};
  first_atom_id = 0;
  charge_spin.clear();
  const auto has_value = [&] {
    return iarg < narg && option_for(arg[iarg]) == Option::Unknown;
  };
  const auto value = [&](const string& message) {
    if (!has_value()) {
      error->all(FLERR, message);
    }
    return arg[iarg++];
  };
  const auto identifier = [&](const string& message) {
    // A file path, compute ID or fix ID may coincide with a keyword.
    if (iarg == narg) {
      error->all(FLERR, message);
    }
    return arg[iarg++];
  };
  const auto numbers = [&](const string& key, int count) {
    vector<double> values;
    values.reserve(count);
    while (has_value() && (static_cast<int>(values.size()) < count ||
                           utils::is_double(arg[iarg]))) {
      values.push_back(utils::numeric(FLERR, arg[iarg++], false, lmp));
    }
    if (static_cast<int>(values.size()) != count) {
      const string units = count == 1 ? " numeric value" : " numeric values";
      error->all(FLERR, key + " expects " + to_string(count) + units +
                            ", got " + to_string(values.size()) + ".");
    }
    return values;
  };
  const auto select = [&](bool frame, const string& key) -> ParameterSource& {
    const string parameter = frame ? "fparam" : "aparam";
    if ((frame ? dim_fparam : dim_aparam) == 0) {
      error->all(FLERR, key + " requires a model with " + parameter);
    }
    auto& source = frame ? frame_source : atom_source;
    if (!std::holds_alternative<std::monostate>(source)) {
      error->all(FLERR, "Multiple sources for " + parameter +
                            ". Remove the extra option '" + key + "'.");
    }
    return source;
  };

  while (iarg < narg) {
    const string key = arg[iarg++];
    const auto option = option_for(key);
    switch (option) {
      case Option::Atomic:
        output.atomic = true;
        break;
      case Option::OutFile:
        output.out_file = identifier("out_file requires a path.");
        break;
      case Option::OutFreq: {
        const string message =
            "out_freq must be a nonnegative integer. Use 0 to disable "
            "reporting.";
        output.out_freq = utils::inumeric(FLERR, value(message), false, lmp);
        if (output.out_freq < 0) {
          error->all(FLERR, message);
        }
        break;
      }
      case Option::Relative:
      case Option::RelativeV:
      case Option::RelativeMag: {
        if (option == Option::RelativeMag &&
            model_style == ModelStyle::DeepMD) {
          error->all(FLERR, "relative_mag requires a spin model.");
        }
        const auto message =
            key + (option == Option::RelativeV ? " requires a virial level."
                                               : " requires a force level.");
        const double level = utils::numeric(FLERR, value(message), false, lmp);
        if (!std::isfinite(level) || level <= 0.) {
          error->all(FLERR, key + " requires a finite positive level.");
        }
        if (option == Option::RelativeV) {
          output.relative_v = level;
        } else if (option == Option::RelativeMag) {
          output.relative_mag = level;
        } else {
          output.relative = level;
        }
        break;
      }
      case Option::FirstAtomId: {
        if (first_atom_id) {
          error->all(FLERR, "Specify first_atom_id only once per pair_style.");
        }
        const string message = "first_atom_id requires a positive atom ID.";
        first_atom_id = utils::tnumeric(FLERR, value(message), false, lmp);
        if (first_atom_id <= 0) {
          error->all(FLERR, message);
        }
        break;
      }
      case Option::ChargeSpin:
        if (!dim_chg_spin) {
          error->all(FLERR, "The model has no charge/spin condition");
        }
        if (!charge_spin.empty()) {
          error->all(FLERR, "Specify charge_spin only once per pair_style");
        }
        charge_spin = numbers(key, dim_chg_spin);
        break;
      case Option::Frame:
      case Option::Atom: {
        const bool frame = option == Option::Frame;
        auto& source = select(frame, key);
        source = numbers(key, frame ? dim_fparam : dim_aparam);
        break;
      }
      case Option::FrameCompute:
      case Option::AtomCompute:
      case Option::FrameFix:
      case Option::AtomFix: {
        if (option == Option::FrameFix && model_style == ModelStyle::DeepSpin) {
          error->all(FLERR,
                     "For deepspin, use fparam or fparam_from_compute "
                     "instead of fparam_from_fix.");
        }
        if (option == Option::AtomFix &&
            (model_style != ModelStyle::DPA4Spin || kokkosable)) {
          error->all(FLERR, "aparam_from_fix requires host dpa4spin.");
        }
        const bool frame =
            option == Option::FrameCompute || option == Option::FrameFix;
        const bool fix =
            option == Option::FrameFix || option == Option::AtomFix;
        const auto* id = identifier(
            key + (fix ? " expects a fix ID" : " expects a compute ID"));
        auto& source = select(frame, key);
        // A multi-value compute supplies the vector prefix. Only fixes
        // accept an explicit start column or broadcast a scalar.
        int column = !fix && frame && dim_fparam > 1 ? 0 : -1;
        if (option == Option::FrameFix && has_value()) {
          const string token = arg[iarg++];
          column = parameter_column(token, std::numeric_limits<int>::max());
          if (column < 0) {
            error->all(FLERR,
                       "fparam_from_fix expects a positive one-based "
                       "vector index, got '" +
                           token + "'.");
          }
        }
        using Kind = ParameterReference::Kind;
        source =
            ParameterReference{fix ? Kind::Fix : Kind::Compute, id, column};
        break;
      }
      case Option::Temperature: {
        if (model_style == ModelStyle::DPA4Spin) {
          error->all(FLERR, "ttm requires deepmd or deepspin.");
        }
#ifdef DEEPMD_LMP_TTM
        const auto* id =
            identifier("The ttm option requires the ID of a fix ttm command.");
        // The electron temperature supplies one value per atom, or one per
        // frame when the model has no atom parameters.
        if ((dim_aparam > 0 ? dim_aparam : dim_fparam) != 1) {
          error->all(FLERR, "ttm requires a scalar atom or frame parameter");
        }
        const auto& entry = *models.front().conditions;
        const auto* spec = quantity(entry.inputs, entry.input_count,
                                    dim_aparam ? "aparam" : "fparam");
        const std::string_view unit = spec->unit ? spec->unit : "";
        if (unit != "K" && unit != "eV") {
          error->all(FLERR,
                     "ttm requires an electronic temperature in K or thermal "
                     "energy in eV.");
        }
        select(dim_aparam == 0, key) =
            TemperatureSource{id, unit == "eV" ? 8.617333262145e-5 : 1.};
#else
        error->all(FLERR,
                   "For ttm, rebuild the DeePMD-kit LAMMPS interface with "
                   "the EXTRA-FIX sources for fix ttm.");
#endif
        break;
      }
      case Option::Unknown:
        error->all(FLERR, "Unexpected pair_style argument '" + key + "'.");
    }
  }
  return output;
}

void PairDeepMD::print_settings(const vector<string>& models,
                                int numb_types) const {
  if (comm->me != 0) {
    return;
  }
  std::ostringstream info;
  info << "  Model files (" << models.size() << "):";
  for (const auto& path : models) {
    info << " " << path;
  }
  info << "\n  Maximum cutoff (LAMMPS distance units): " << cutoff
       << "\n  Types in the first model: " << numb_types << "\n";
  const auto values = [&](const string& label, const vector<double>& data) {
    info << "  " << label << ":";
    for (double value : data) {
      info << " " << value;
    }
    info << "\n";
  };
  const auto source = [&](const string& name, const ParameterSource& config) {
    if (const auto* data = std::get_if<vector<double>>(&config)) {
      values(name, *data);
    } else if (const auto* ref = std::get_if<ParameterReference>(&config)) {
      const bool fix = ref->kind == ParameterReference::Kind::Fix;
      info << "  " << name << (fix ? "_from_fix: " : "_from_compute: ")
           << ref->id;
      if (fix && ref->column >= 0) {
        info << " " << ref->column + 1;
      }
      info << "\n";
    } else if (const auto* ttm = std::get_if<TemperatureSource>(&config)) {
      info << "  ttm (" << name << "): " << ttm->fix_id << "\n";
    }
  };
  if (!charge_spin.empty()) {
    values("charge_spin", charge_spin);
  }
  if (first_atom_id) {
    info << "  first_atom_id: " << first_atom_id << "\n";
  }
  source("fparam", frame_source);
  source("aparam", atom_source);
  utils::logmesg(lmp, info.str());
}

void PairDeepMD::read_type_names(int narg, char** arg) {
  if (narg < 2) {
    error->all(FLERR, "Incorrect args for pair coefficients");
  }
  const int n = atom->ntypes;
  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, n, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, n, jlo, jhi, error);
  if (ilo != 1 || jlo != 1 || ihi != n || jhi != n) {
    error->all(FLERR, "Set the scale for all atom types with pair_coeff * *.");
  }
  if (narg != 2 && narg - 2 != n) {
    error->all(FLERR,
               "pair_coeff expects one element or NULL per LAMMPS type, "
               "or no element list.");
  }
  type_names.assign(arg + 2, arg + narg);
}

void PairDeepMD::assign_type_pairs() {
  const int n = atom->ntypes;
  const bool remap = allocated;
  if (!remap) {
    allocated = 1;
    memory->create(setflag, n + 1, n + 1, "pair:setflag");
    memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
    memory->create(scale, n + 1, n + 1, "pair:scale");
  }
  // PairHybrid replaces the previous owner of each selected type pair.
  // Standalone and additive styles retain zero contributions for NULL types.
  const std::string_view style = force->pair_style;
  const bool exclusive =
      style == "hybrid" || style == "hybrid/omp" || style == "hybrid/kk";
  one_coeff = 0;
  for (int i = 1; i <= n; ++i) {
    const bool mapped = type_idx_map[i - 1] >= 0;
    // Only dropping a selected type requires PairHybrid to clear this
    // substyle's previous assignments. This operation requires literal * *.
    if (exclusive && remap && setflag[i][i] && !mapped) {
      one_coeff = 1;
    }
    for (int j = i; j <= n; ++j) {
      setflag[i][j] = !exclusive || (mapped && type_idx_map[j - 1] >= 0);
      scale[i][j] = 1.;
    }
  }
}

void PairDeepMD::settings(int narg, char** arg) {
  initialized = false;
  const auto paths = model_paths(narg, arg);
  models.clear();
  models.reserve(paths.size());
  type_idx_map.clear();
  try {
    for (const auto& path : paths) {
      auto& model = models.emplace_back(path);
      const auto& info = model.info();
      model.layout = comm->nprocs > 1 ? DP_DOMAIN : DP_CANDIDATES;
      if (lmp->citeme) {
        for (uint64_t j = 0; j < info.citation_count; ++j) {
          cite_deepmd(lmp->citeme, info.citations[j]);
        }
      }
      const std::string_view scheme = info.spin_scheme ? info.spin_scheme : "";
      const auto expected = model_style == ModelStyle::DeepMD     ? ""
                            : model_style == ModelStyle::DeepSpin ? "virtual"
                                                                  : "native";
      if (scheme != expected) {
        error->all(FLERR, "Model {} has incompatible spin scheme for {}", path,
                   force->pair_style);
      }
      const auto* entry =
          std::find_if(info.entries, info.entries + info.entry_count,
                       [&](const DP_EntryInfo& candidate) {
                         return candidate.layout == model.layout &&
                                candidate.device_kind == stream.device.kind;
                       });
      if (entry == info.entries + info.entry_count) {
        error->all(FLERR,
                   "Model {} has no external-neighbor entry for this device",
                   path);
      }
      model.conditions = entry;
      if (models.size() == 1) {
        dim_fparam = parameter_width(*entry, "fparam");
        dim_aparam = parameter_width(*entry, "aparam");
        dim_chg_spin = parameter_width(*entry, "charge_spin");
      }
      model.radius = info.cutoff;
    }
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
  auto options = parse_options(narg, arg, static_cast<int>(paths.size()));
  const auto& first = *models.front().conditions;
  const bool explicit_charge = !charge_spin.empty();
  if (dim_chg_spin && !explicit_charge) {
    const auto* spec = quantity(first.inputs, first.input_count, "charge_spin");
    const auto* state =
        spec->fixed_values ? spec->fixed_values : spec->default_values;
    if (state) {
      charge_spin.assign(state, state + dim_chg_spin);
    }
  }
  for (double value : charge_spin) {
    if (!std::isfinite(value) || value != std::trunc(value) ||
        value < -0x1p63 || value >= 0x1p63) {
      error->all(FLERR,
                 "charge_spin requires integer charge and multiplicity.");
    }
  }
  if (comm->nprocs > 1) {
    const bool atomic = !std::holds_alternative<std::monostate>(atom_source);
    require_same(lmp,
                 vector<int>{static_cast<int>(models.size()), options.out_freq,
                             options.atomic, atomic, dim_fparam, dim_aparam,
                             dim_chg_spin},
                 MPI_INT, "model counts, condition widths or report settings");
    require_same(lmp,
                 vector<double>{options.relative.value_or(0.),
                                options.relative_v.value_or(0.),
                                options.relative_mag.value_or(0.)},
                 MPI_DOUBLE, "model deviation thresholds");
    for (const auto& model : models) {
      require_same(lmp, string(model.info().identity), MPI_CHAR,
                   "DeePMD programs");
    }
    require_same(lmp, charge_spin, MPI_DOUBLE, "charge_spin values");
  }
  model_deviation.setup(std::move(options), paths,
                        model_style != ModelStyle::DeepMD, is_restart);
  if (!model_deviation.report.enabled()) {
    models.erase(models.begin() + 1, models.end());
  }
  for (size_t i = 1; i < models.size(); ++i) {
    const auto& other = *models[i].conditions;
    if (!compatible_conditions(first, other)) {
      error->all(
          FLERR,
          "Ensemble models require compatible condition dimensions and units.");
    }
    if (dim_fparam && std::holds_alternative<std::monostate>(frame_source) &&
        !same_default(first, other, "fparam")) {
      error->all(FLERR,
                 "Supply a common fparam for ensemble models with different "
                 "defaults.");
    }
    if (dim_chg_spin && !explicit_charge &&
        !same_default(first, other, "charge_spin")) {
      error->all(FLERR,
                 "Supply a common charge_spin for ensemble models with "
                 "different defaults.");
    }
  }
  if (dim_fparam && std::holds_alternative<std::monostate>(frame_source)) {
    const auto* spec = quantity(first.inputs, first.input_count, "fparam");
    if (spec->default_values) {
      frame_source = vector<double>(spec->default_values,
                                    spec->default_values + dim_fparam);
    }
  }
  model_cutoff = 0.;
  for (const auto& model : models) {
    model_cutoff = std::max(model_cutoff, model.radius);
  }
  set_units();
  print_settings(paths, models.front().info().type_count);
}

void PairDeepMD::resolve_types() {
  if (models.empty()) {
    error->all(FLERR, "Specify pair_style with model paths after read_restart");
  }
  const auto& first = models.front().info();
  for (auto& model : models) {
    const auto& info = model.info();
    model.types.assign(atom->ntypes, -1);
    for (int i = 0; i < atom->ntypes; ++i) {
      if (type_names.empty()) {
        if (i >= static_cast<int>(info.type_count) ||
            i >= static_cast<int>(first.type_count) ||
            std::strcmp(info.type_map[i], first.type_map[i]) != 0) {
          error->all(FLERR,
                     "Specify one element or NULL per LAMMPS type with "
                     "pair_coeff * *.");
        }
        model.types[i] = i;
      } else if (type_names[i] != "NULL") {
        const auto* end = info.type_map + info.type_count;
        const auto* name = std::find(info.type_map, end, type_names[i]);
        if (name == end) {
          error->all(FLERR, "pair_coeff: element {} not found in the model",
                     type_names[i]);
        }
        model.types[i] = static_cast<int>(name - info.type_map);
      }
    }
  }
  type_idx_map = models.front().types;
  model_deviation.select_types(type_idx_map);
}

void PairDeepMD::coeff(int narg, char** arg) {
  initialized = false;
  read_type_names(narg, arg);
  resolve_types();
  assign_type_pairs();
}

void PairDeepMD::init_style() {
  set_units();
  resolve_types();
  if (comm->nprocs > 1) {
    require_same(lmp, type_idx_map, MPI_INT, "atom type mappings");
  }
  const bool needs_first =
      std::any_of(models.begin(), models.end(),
                  [](const Model& model) { return model.needs_first_atom(); });
  if (needs_first && comm->nprocs > 1) {
    require_same(lmp, vector<tagint>{first_atom_id}, MPI_LMP_TAGINT,
                 "first_atom_id");
  }
  if (needs_first && (!first_atom_id || !atom->tag_enable)) {
    error->all(FLERR,
               "Enable atom IDs and specify first_atom_id for the first "
               "mapped atom before sorting or partitioning.");
  }
  if (!needs_first && first_atom_id) {
    error->all(FLERR, "No active DeePMD model uses first_atom_id.");
  }
  if ((model_style != ModelStyle::DeepMD) != static_cast<bool>(atom->sp_flag)) {
    error->all(FLERR,
               "Use deepmd for ordinary atoms and deepspin or dpa4spin with "
               "atom_style spin.");
  }
  if (domain->nonperiodic &&
      (domain->xperiodic || domain->yperiodic || domain->zperiodic)) {
    error->all(FLERR,
               "An external-neighbor entry requires entirely periodic or open "
               "boundaries.");
  }
  if (model_style == ModelStyle::DeepSpin) {
    offset_limit = max_virtual_offset() *
                   (1. + std::sqrt(std::numeric_limits<double>::epsilon()));
    for (auto& model : models) {
      model.radius = model.info().cutoff + 2. * offset_limit;
    }
    cutoff += 2. * offset_limit * dist_unit_cvt_factor;
  }
  neighbor->add_request(this, NeighConst::REQ_FULL);
  initialized = true;
}

void PairDeepMD::check_frame(const StepParameters& parameters) const {
  if (comm->nprocs > 1 && dim_fparam) {
    require_same(lmp, parameters.frame, MPI_DOUBLE, "fparam values");
  }
}
