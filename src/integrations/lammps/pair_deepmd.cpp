// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_deepmd.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <string_view>
#include <utility>

#include "atom.h"
#include "citeme.h"
#include "comm.h"
#include "deepmd_citations.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;
using namespace std;

// Unknown keys from a newer archive do not affect model compatibility.
void LAMMPS_NS::cite_deepmd(CiteMe* citeme, const std::string& key) {
  for (const auto& entry : citations) {
    if (key == entry.key) {
      citeme->add(entry.text);
      return;
    }
  }
}

PairDeepMD::PairDeepMD(LAMMPS* lmp, ModelStyle style)
    : Pair(lmp), model_style(style), model_deviation(lmp) {
  // Folded ghost forces no longer carry the periodic image offsets.
  no_virial_fdotr_compute = 1;
  restartinfo = 1;
  // Enable the compute centroid/stress/atom interface for the atomic virial.
  centroidstressflag = CENTROID_AVAIL;
  pppmflag = style != ModelStyle::DPA4Spin;
  respa_enable = 0;
  writedata = 0;

  if (lmp->citeme) {
    cite_deepmd(lmp->citeme, software_key);
  }
}

namespace {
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
        if (!unit.empty() && unit != "K" && unit != "eV") {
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

PairDeepMD::~PairDeepMD() {
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(scale);
  }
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
  if (narg - 2 > n) {
    if (model_style == ModelStyle::DPA4Spin) {
      error->all(FLERR,
                 "pair_coeff lists more elements than the system has atom "
                 "types.");
    }
    error->warning(FLERR, "pair_coeff ignores elements beyond the " +
                              to_string(n) + " atom types.");
  }
  type_names.assign(arg + 2, arg + 2 + std::min(narg - 2, n));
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

void PairDeepMD::read_restart(FILE*) { is_restart = true; }

void PairDeepMD::write_restart(FILE*) {
  // No pair state is stored in the restart; the model is reloaded from its
  // path.
}

double PairDeepMD::memory_usage() {
  return Pair::memory_usage() + model_deviation.memory_usage() +
         sizeof(int) * type_idx_map.capacity();
}

// LAMMPS permits a units command after pair_style until the box is created.
// Every run uses the final conversion factors and the original model cutoff.
void PairDeepMD::set_units() {
  if (model_style == ModelStyle::DPA4Spin &&
      strcmp(update->unit_style, "metal") != 0) {
    error->all(FLERR, "Pair style dpa4spin requires units metal");
  }
  if (strcmp(update->unit_style, "lj") == 0) {
    error->all(FLERR,
               "Pair deepmd does not support unit style lj. Use a physical "
               "unit style such as metal or real.");
  }
  ener_unit_cvt_factor = force->boltz / 8.617343e-5;
  dist_unit_cvt_factor = force->angstrom;
  force_unit_cvt_factor = ener_unit_cvt_factor / dist_unit_cvt_factor;
  // SPIN stores |S| (-dE/dS) / hbar in inverse LAMMPS time units. The
  // model derivative is in eV per unit moment, so only time is converted.
  constexpr double kSpinHBar = 6.5821191e-04;  // eV ps
  precession_unit_cvt_factor = 1. / (kSpinHBar * (1000. * force->femtosecond));
  cutoff = model_cutoff * dist_unit_cvt_factor;
}

void PairDeepMD::setup() {
  check_neighbor_coverage(lmp, list, type_idx_map);
  // Every substyle and compute has finished initialization before any
  // deviation report can truncate a file.
  if (model_deviation.enabled()) {
    // The prefix matches deepmd, deepspin and dpa4spin with any suffix.
    // With a unique match LAMMPS returns that style for every index.
    vector<ModelDeviation*> group{&model_deviation};
    if (force->pair != this && !force->pair_match("^d", 0)) {
      for (int n = 1; auto* style = force->pair_match("^d", 0, n); ++n) {
        auto* pair = dynamic_cast<PairDeepMD*>(style);
        if (pair && pair != this) {
          group.push_back(&pair->model_deviation);
        }
      }
    }
    model_deviation.open_reports(group);
  }
}

double PairDeepMD::init_one(int i, int j) {
  if (setflag[i][j] == 0) {
    scale[i][j] = 1.0;
  }
  scale[j][i] = scale[i][j];

  return cutoff;
}

void* PairDeepMD::extract(const char* str, int& dim) {
  if (pppmflag && strcmp(str, "cut_coul") == 0) {
    dim = 0;
    return (void*)&cutoff;
  }
  if (strcmp(str, "scale") == 0) {
    dim = 2;
    return (void*)scale;
  }
  return NULL;
}

namespace {
int parameter_width(const DP_EntryInfo& entry, std::string_view name) {
  const auto* spec = quantity(entry.inputs, entry.input_count, name);
  if (!spec) {
    return 0;
  }
  const std::string_view width = spec->axes[spec->rank - 1];
  int result = 0;
  const auto parsed =
      std::from_chars(width.data(), width.data() + width.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != width.data() + width.size() ||
      result <= 0) {
    throw deepmd::Error(DP_INVALID_PROGRAM,
                        "Expected a fixed positive parameter width.");
  }
  return result;
}

std::string_view unit_of(const DP_Quantity& spec) {
  return spec.unit ? spec.unit : "";
}

bool compatible_output(const DP_Quantity& spec) {
  using Names = std::initializer_list<std::string_view>;
  const auto axes = [&](Names expected) {
    return spec.rank == expected.size() &&
           std::equal(expected.begin(), expected.end(), spec.axes);
  };
  const std::string_view name = spec.name;
  const auto unit = unit_of(spec);
  if (spec.dtype != DP_FLOAT64 && spec.dtype != DP_FLOAT32) {
    return false;
  }
  if (name == "energy") {
    return unit == "eV" && axes({});
  }
  if (name == "force") {
    return unit == "eV/Å" && axes({"atom", "xyz"});
  }
  if (name == "force_mag") {
    return unit == "eV/μB" && axes({"atom", "xyz"});
  }
  if (name == "virial") {
    return unit == "eV" && axes({"xyz", "xyz"});
  }
  if (name == "atom_energy") {
    return unit == "eV" && axes({"atom"});
  }
  if (name == "atom_virial") {
    return unit == "eV" && axes({"atom", "xyz", "xyz"});
  }
  if (name == "dipole") {
    return axes({"atom", "xyz"});
  }
  if (name == "polar") {
    return axes({"atom", "xyz", "xyz"});
  }
  return false;
}

bool compatible_conditions(const DP_EntryInfo& left,
                           const DP_EntryInfo& right) {
  for (std::string_view name : {"fparam", "aparam", "charge_spin"}) {
    const auto* a = quantity(left.inputs, left.input_count, name);
    const auto* b = quantity(right.inputs, right.input_count, name);
    if (bool(a) != bool(b) ||
        (a && (unit_of(*a) != unit_of(*b) ||
               parameter_width(left, name) != parameter_width(right, name)))) {
      return false;
    }
  }
  return true;
}

bool same_default(const DP_EntryInfo& a,
                  const DP_EntryInfo& b,
                  std::string_view name) {
  const auto* left = quantity(a.inputs, a.input_count, name);
  const auto* right = quantity(b.inputs, b.input_count, name);
  const auto* x =
      left->fixed_values ? left->fixed_values : left->default_values;
  const auto* y =
      right->fixed_values ? right->fixed_values : right->default_values;
  return x && y && std::equal(x, x + parameter_width(a, name), y);
}
}  // namespace

void Model::bind(DP_Device device, int boundary, const OutputRequest& outputs) {
  const auto& program_info = info();
  const DP_EntryInfo* selected = nullptr;
  for (uint64_t i = 0; i < program_info.entry_count; ++i) {
    const auto& candidate = program_info.entries[i];
    if (candidate.layout != layout || candidate.device_kind != device.kind ||
        candidate.boundary != boundary || candidate.frame_count > 1 ||
        candidate.frame_min > 1) {
      continue;
    }
    if (conditions && !compatible_conditions(*conditions, candidate)) {
      continue;
    }
    if (!conditions &&
        (quantity(candidate.inputs, candidate.input_count, "spin") ||
         quantity(candidate.inputs, candidate.input_count, "aparam") ||
         quantity(candidate.inputs, candidate.input_count, "fparam") ||
         quantity(candidate.inputs, candidate.input_count, "charge_spin"))) {
      continue;
    }
    bool matched = true;
    for (size_t k = 0; k < outputs.count; ++k) {
      const auto* spec = quantity(candidate.outputs, candidate.output_count,
                                  outputs.fields[k].name);
      if (!spec || !compatible_output(*spec)) {
        matched = false;
        break;
      }
    }
    if (matched) {
      selected = &candidate;
      break;
    }
  }
  if (!selected) {
    throw deepmd::Error(DP_UNSUPPORTED,
                        "No external-neighbor entry supports the device, "
                        "boundary and requested outputs.");
  }
  if (selected != entry) {
    auto next = deepmd::Session(program, selected->entry_id, device);
    session.emplace(std::move(next));
    entry = selected;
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
  for (double value : charge_spin) {
    if (!std::isfinite(value) || value != std::trunc(value) ||
        value < -0x1p63 || value >= 0x1p63) {
      error->all(FLERR,
                 "charge_spin requires integer charge and multiplicity.");
    }
  }
  model_deviation.setup(std::move(options), paths,
                        model_style != ModelStyle::DeepMD, is_restart);
  if (!model_deviation.enabled()) {
    models.erase(models.begin() + 1, models.end());
  }
  const auto& first = *models.front().conditions;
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
    if (dim_chg_spin && charge_spin.empty() &&
        !same_default(first, other, "charge_spin")) {
      error->all(FLERR,
                 "Supply a common charge_spin for ensemble models with "
                 "different defaults.");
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
      } else if (i < static_cast<int>(type_names.size()) &&
                 type_names[i] != "NULL") {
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

double PairDeepMD::max_virtual_offset() const {
  double largest = 0.;
  for (const auto& model : models) {
    for (int i = 0; i < atom->nlocal; ++i) {
      const int type = model.types[atom->type[i] - 1];
      if (type < 0) {
        continue;
      }
      const double* s = atom->sp[i];
      const auto displacement =
          std::abs(model.info().virtual_scale[type] * s[3]) *
          std::hypot(s[0], s[1], s[2]);
      if (!std::isfinite(displacement)) {
        error->one(FLERR, "Nonfinite virtual spin displacement");
      }
      largest = std::max(largest, displacement);
    }
  }
  if (comm->nprocs > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX, world);
  }
  return largest;
}

void PairDeepMD::init_style() {
  set_units();
  resolve_types();
  if (comm->nprocs > 1) {
    // Equal paths on different nodes need not identify the same program.
    // Match the ordered members before a domain can enter model transfers.
    for (const auto& model : models) {
      const std::string identity(model.info().identity);
      int size = static_cast<int>(identity.size());
      MPI_Bcast(&size, 1, MPI_INT, 0, world);
      std::string reference = identity;
      reference.resize(size);
      MPI_Bcast(reference.data(), size, MPI_CHAR, 0, world);
      if (reference != identity) {
        error->one(FLERR, "Different DeePMD programs on the simulation ranks.");
      }
    }
  }
  const bool needs_first =
      std::any_of(models.begin(), models.end(),
                  [](const Model& model) { return model.needs_first_atom(); });
  if (needs_first && comm->nprocs > 1) {
    tagint expected = first_atom_id;
    MPI_Bcast(&expected, 1, MPI_LMP_TAGINT, 0, world);
    if (expected != first_atom_id) {
      error->one(FLERR, "Different first_atom_id on the simulation ranks.");
    }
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

void PairDeepMD::accept_member(int index,
                               deepmd::Result& result,
                               const OutputRequest& request,
                               bool report) {
  // Values, masks and the conversion to host units can still fail on one
  // domain after the model has completed its transfers.
  std::string failure;
  int rejected = -1;
  try {
    const auto& out = read_member(index, result, request, report);
    if (report) {
      model_deviation.store(index, out.force, out.virial, out.magnetic,
                            out.magnetic_valid);
    }
    if (index == 0) {
      // Reports compare the model values before scaling or accumulation.
      stage_forces();
      stage_scalars(request);
    }
  } catch (const deepmd::Error& e) {
    if (e.status == DP_RUNTIME_ERROR) {
      throw;
    }
    failure = e.what();
    rejected = comm->me;
  }
  if (comm->nprocs > 1 && MPI_Allreduce(MPI_IN_PLACE, &rejected, 1, MPI_INT,
                                        MPI_MAX, world) != MPI_SUCCESS) {
    error->one(FLERR, "Failed to confirm the DeePMD result on all domains.");
  }
  if (rejected >= 0) {
    int length = static_cast<int>(failure.size());
    MPI_Bcast(&length, 1, MPI_INT, rejected, world);
    failure.resize(length);
    MPI_Bcast(failure.data(), length, MPI_CHAR, rejected, world);
    error->all(FLERR, "DeePMD model {} at step {} on rank {}: {}", index + 1,
               update->ntimestep, rejected, failure);
  }
}

void PairDeepMD::compute(int eflag, int vflag) {
  if (vflag & VIRIAL_ATOM) {
    error->all(FLERR,
               "Six-component atomic virials are unsupported. Use compute "
               "centroid/stress/atom NULL pair.");
  }
  if (model_style == ModelStyle::DeepSpin &&
      max_virtual_offset() > offset_limit) {
    error->all(FLERR,
               "Virtual spin displacement exceeds the neighbor cutoff "
               "allowance. After changing moments, use run ... pre yes to "
               "rebuild the neighbor list and ghost atoms.");
  }
  const auto params = step_parameters();
  const bool report = model_deviation.due();
  const int count = report ? static_cast<int>(models.size()) : 1;
  try {
    prepare_frame();
    // Device force views borrow their result through the scatter. Keep the
    // lease local to this attempt, including rejection by another domain.
    std::optional<deepmd::Result> driving_result;
    for (int i = 0; i < count; ++i) {
      OutputRequest request;
      request.add("force");
      if (model_style != ModelStyle::DeepMD) {
        request.add("force_mag");
      }
      if (report || (vflag & (VIRIAL_PAIR | VIRIAL_FDOTR))) {
        request.add("virial");
      }
      if (i == 0 && (eflag & ENERGY_GLOBAL)) {
        request.add("energy");
      }
      if (i == 0 && (eflag & ENERGY_ATOM)) {
        request.add("atom_energy");
      }
      if (i == 0 && (vflag & VIRIAL_CENTROID)) {
        request.add("atom_virial");
      }
      models[i].bind(stream.device, domain->nonperiodic ? DP_OPEN : DP_PERIODIC,
                     request);
      auto result = submit_member(i, request, params);
      accept_member(i, result, request, report);
      if (i == 0 && stream.device.kind == DP_CUDA) {
        driving_result.emplace(std::move(result));
      }
    }
    // ev_init clears the pair's global and per-atom accumulators. Defer it
    // until all domains have accepted both the results and any report.
    if (report) {
      model_deviation.write(ener_unit_cvt_factor, force_unit_cvt_factor);
    }
    ev_init(eflag, vflag);
    tally();
    if (driving_result) {
      driving_result->release(&stream);
    }
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
}
