// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_base.h"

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
#include "deepmd_citations.h"
#include "deepmd_version.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;
using namespace std;

int LAMMPS_NS::deepmd_node_rank(MPI_Comm world) {
  int rank = 0;
  MPI_Comm_rank(world, &rank);

#if defined(MPI_VERSION) && MPI_VERSION >= 3
  // LAMMPS may run on a partition or an embedding-provided subcommunicator.
  // Split that communicator by shared-memory domain so independent LAMMPS
  // instances never enter collectives on MPI_COMM_WORLD.
  MPI_Comm node_comm;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                      &node_comm);
  int node_rank = 0;
  MPI_Comm_rank(node_comm, &node_rank);
  MPI_Comm_free(&node_comm);
  return node_rank;
#else
  // LAMMPS's serial MPI stubs predate MPI-3 and do not provide
  // MPI_Comm_split_type.  Their only communicator contains one rank, so its
  // communicator rank is also the correct node-local rank.
  return rank;
#endif
}

// Unknown keys from a newer archive do not affect model compatibility.
void LAMMPS_NS::cite_deepmd(CiteMe* citeme, const std::string& key) {
  for (const auto& entry : citations) {
    if (key == entry.key) {
      citeme->add(entry.text);
      return;
    }
  }
}

// CiteMe deduplicates entries across models, pair styles and runs.
void PairDeepBaseModel::cite_model(const vector<string>& keys) const {
  cite_deepmd(lmp->citeme, software_key);
  for (const auto& key : keys) {
    cite_deepmd(lmp->citeme, key);
  }
}

PairDeepBaseModel::PairDeepBaseModel(LAMMPS* lmp, ModelStyle style)
    : Pair(lmp), model_style(style), model_deviation(lmp) {
  // Folded ghost forces no longer carry the periodic image offsets.
  no_virial_fdotr_compute = 1;
  restartinfo = 1;
  // Enable the compute centroid/stress/atom interface for the atomic virial.
  centroidstressflag = CENTROID_AVAIL;
  pppmflag = style != ModelStyle::DPA4Spin;
  respa_enable = 0;
  writedata = 0;

  comm_reverse = 1;
  print_summary();
}

namespace {
enum class Option {
  Unknown,
  OutFreq,
  OutFile,
  Atomic,
  Relative,
  RelativeV,
  ChargeSpin,
  SpinVector,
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
      {"charge_spin", Option::ChargeSpin},
      {"fparam", Option::Frame},
      {"aparam", Option::Atom},
      {"fparam_from_compute", Option::FrameCompute},
      {"aparam_from_compute", Option::AtomCompute},
      {"fparam_from_fix", Option::FrameFix},
      {"aparam_from_fix", Option::AtomFix},
      {"ttm", Option::Temperature},
      {"virtual_len", Option::SpinVector},
      {"spin_norm", Option::SpinVector},
  };
  for (const auto& [name, option] : options) {
    if (word == name) {
      return option;
    }
  }
  return Option::Unknown;
}
}  // namespace

vector<string> PairDeepBaseModel::model_paths(int narg, char** arg) const {
  int count = 0;
  while (count < narg && option_for(arg[count]) == Option::Unknown) {
    ++count;
  }
  if (count == 0) {
    error->all(FLERR, "Specify the model paths before the pair_style options.");
  }
  return vector<string>(arg, arg + count);
}

ModelDeviation::Options PairDeepBaseModel::parse_options(int narg,
                                                         char** arg,
                                                         int iarg) {
  ModelDeviation::Options output;
  frame_source = {};
  atom_source = {};
  charge_spin.clear();
  bool spin_options = false;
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
  const auto numbers = [&](const string& key, int count, bool spin = false) {
    vector<double> values;
    values.reserve(count);
    while (has_value() && (static_cast<int>(values.size()) < count ||
                           utils::is_double(arg[iarg]))) {
      values.push_back(utils::numeric(FLERR, arg[iarg++], false, lmp));
    }
    if (static_cast<int>(values.size()) != count) {
      const string units = count == 1 ? " numeric value" : " numeric values";
      const string order =
          spin ? (count == 1 ? " per spin type" : " in spin type order") : "";
      error->all(FLERR, key + " expects " + to_string(count) + units + order +
                            ", got " + to_string(values.size()) + ".");
    }
    return values;
  };
  const auto select = [&](bool frame, const string& key) -> ParameterSource& {
    if (model_style == ModelStyle::DPA4Spin && kokkosable) {
      error->all(FLERR, "Frame and atomic parameters require host dpa4spin");
    }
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
      case Option::RelativeV: {
        const bool force_level = option == Option::Relative;
        const auto message = key + (force_level ? " requires a force level."
                                                : " requires a virial level.");
        const double level = utils::numeric(FLERR, value(message), false, lmp);
        if (!std::isfinite(level) || level < 0.) {
          error->all(FLERR, key + " requires a finite nonnegative level.");
        }
        (force_level ? output.relative : output.relative_v) = level;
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
      case Option::SpinVector:
        if (numb_types_spin == 0 || model_style == ModelStyle::DPA4Spin) {
          error->all(FLERR, "Illegal " + key +
                                ", the model carries its spin parameters and "
                                "takes no " +
                                key + " option");
        }
        numbers(key, numb_types_spin, true);
        spin_options = true;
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
        if (option == Option::AtomFix && model_style != ModelStyle::DPA4Spin) {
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
        select(dim_aparam == 0, key) = TemperatureSource{id};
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
  if (spin_options && comm->me == 0) {
    error->warning(
        FLERR,
        "The model defines the spin parameters. The pair style checks "
        "virtual_len and spin_norm but ignores their values.");
  }
  return output;
}

void PairDeepBaseModel::print_settings(const vector<string>& models,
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
  source("fparam", frame_source);
  source("aparam", atom_source);
  utils::logmesg(lmp, info.str());
}

void PairDeepBaseModel::print_summary() const {
  if (comm->me != 0) {
    return;
  }
  std::ostringstream info;
  info << "DeePMD-kit SDK\n"
       << deepmd_compat::get_summary("  ") << "DeePMD-kit LAMMPS interface\n"
       << "  source:             " << STR_GIT_SUMM << "\n"
       << "  source branch:      " << STR_GIT_BRANCH << "\n"
       << "  source commit:      " << STR_GIT_HASH << "\n"
       << "  source commit at:   " << STR_GIT_DATE << "\n";
  utils::logmesg(lmp, info.str());
}

PairDeepBaseModel::~PairDeepBaseModel() {
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(scale);
  }
}

void PairDeepBaseModel::read_type_names(int narg, char** arg) {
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

void PairDeepBaseModel::assign_type_pairs() {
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

void PairDeepBaseModel::map_types(const vector<string>& model_types) {
  const int n = atom->ntypes;
  const int count = static_cast<int>(model_types.size());
  type_idx_map.assign(n, -1);
  if (type_names.empty()) {
    if (model_style == ModelStyle::DPA4Spin && count < n) {
      error->all(
          FLERR,
          "Without element names, LAMMPS type i maps to model index i - 1. "
          "The system has " +
              to_string(n) + " types and the model has " + to_string(count) +
              " elements. Specify one element or NULL per type.");
    }
    if (count > n) {
      error->warning(
          FLERR, "pair_coeff * * maps the system atom types onto the first " +
                     to_string(n) + " of the model's " + to_string(count) +
                     " element types; list the elements explicitly to avoid "
                     "a possible mislabeling.");
    }
    // Check every positional index against the ensemble before treating
    // indices outside all models as NULL.
    for (int i = 0; i < n; ++i) {
      type_idx_map[i] = i;
    }
    return;
  }
  for (std::size_t i = 0; i < type_names.size(); ++i) {
    const auto& name = type_names[i];
    if (name == "NULL") {
      continue;
    }
    const auto found = std::find(model_types.begin(), model_types.end(), name);
    if (found == model_types.end()) {
      error->all(FLERR,
                 "pair_coeff: element " + name + " not found in the model");
    }
    type_idx_map[i] = static_cast<int>(found - model_types.begin());
  }
}

void PairDeepBaseModel::read_restart(FILE*) { is_restart = true; }

void PairDeepBaseModel::write_restart(FILE*) {
  // No pair state is stored in the restart; the model is reloaded from its
  // path.
}

double PairDeepBaseModel::memory_usage() {
  return Pair::memory_usage() + model_deviation.memory_usage() +
         sizeof(int) * type_idx_map.capacity();
}

// LAMMPS permits a units command after pair_style until the box is created.
// Every run uses the final conversion factors and the original model cutoff.
void PairDeepBaseModel::set_units() {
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

void PairDeepBaseModel::prepare_tallies(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "Six-component atomic virials are unsupported. To compute the "
               "nine-component centroid stress from pair interactions, use "
               "'compute cv all centroid/stress/atom NULL pair'.");
  }
}

void PairDeepBaseModel::init_style() {
  set_units();
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

void PairDeepBaseModel::setup() {
  // Every substyle and compute has finished initialization before any
  // deviation report can truncate a file.
  if (model_deviation.enabled()) {
    // The prefix matches deepmd, deepspin and dpa4spin with any suffix.
    // With a unique match LAMMPS returns that style for every index.
    vector<ModelDeviation*> group{&model_deviation};
    if (force->pair != this && !force->pair_match("^d", 0)) {
      for (int n = 1; auto* style = force->pair_match("^d", 0, n); ++n) {
        auto* pair = dynamic_cast<PairDeepBaseModel*>(style);
        if (pair && pair != this) {
          group.push_back(&pair->model_deviation);
        }
      }
    }
    model_deviation.open_reports(group);
  }
}

double PairDeepBaseModel::init_one(int i, int j) {
  if (setflag[i][j] == 0) {
    scale[i][j] = 1.0;
  }
  scale[j][i] = scale[i][j];

  return cutoff;
}

void* PairDeepBaseModel::extract(const char* str, int& dim) {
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
