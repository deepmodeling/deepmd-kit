// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "force.h"
#include "model_frame.h"
#include "neighbor.h"
#include "pair_base.h"

namespace LAMMPS_NS {

// Each pair_style command replaces the ensemble and its run parameters.
// LAMMPS keeps the pair_coeff selection and scale when it reuses the style.
template <class Model>
class PairModelHost : public PairDeepBaseModel {
 public:
  using PairDeepBaseModel::PairDeepBaseModel;

  void settings(int narg, char** arg) override {
    initialized = false;
    const auto paths = model_paths(narg, arg);
    if (primary) {
      retire_models();
    }
    type_idx_map.clear();
    load_models(paths);
    set_units();
    auto options = parse_options(narg, arg, static_cast<int>(paths.size()));

    // The charge state is fixed for the whole run. Compressed models
    // specialize their tables to this state before the first evaluation.
    if (!charge_spin.empty()) {
      try {
        primary->set_charge_spin(charge_spin);
        for (auto& model : ensemble) {
          model.set_charge_spin(charge_spin);
        }
      } catch (deepmd_compat::deepmd_exception& e) {
        error->one(FLERR, e.what());
      }
    } else if (comm->me == 0 && std::any_of(ensemble.begin(), ensemble.end(),
                                            [&](const Model& model) {
                                              return model.dim_chg_spin() !=
                                                     dim_chg_spin;
                                            })) {
      error->warning(FLERR,
                     "Ensemble models have different charge_spin dimensions. "
                     "Each conditioned model uses its own default.");
    }

    model_deviation.setup(std::move(options), paths,
                          model_style != ModelStyle::DeepMD, is_restart);
    // PairHybrid collects the largest communication width during settings.
    comm_reverse = model_deviation.width();
    comm_reverse_off = model_deviation.width() + 9;
    print_settings(paths, primary->numb_types());
  }

  void coeff(int narg, char** arg) override {
    initialized = false;
    read_type_names(narg, arg);
    resolve_types();
    assign_type_pairs();
  }

  void init_style() override {
    // An intervening pair_coeff may replace the selection completely.
    // Resolve retained names only once the selection for this run is final.
    if (type_idx_map.empty()) {
      resolve_types();
    }
    PairDeepBaseModel::init_style();
    global_atoms.setup(type_idx_map, *primary, ensemble,
                       model_deviation.enabled());
    primary_build = ensemble_build = -1;
    initialized = true;
  }

  void compute(int eflag, int vflag) override {
    prepare_tallies(eflag, vflag);
    HostModelFrame::Output out;
    const bool report = model_deviation.due();
    const auto params = step_parameters();
    auto frame = host_frame();
    evaluate_host(frame, params, out,
                  {eflag_atom ? &out.atomic_energy : nullptr,
                   cvflag_atom ? &out.atomic_virial : nullptr},
                  report);
    if (report || !force->newton_pair) {
      reverse_outputs(out, report ? &model_deviation : nullptr);
    }
    if (report) {
      model_deviation.write(ener_unit_cvt_factor, force_unit_cvt_factor);
    }
    tally(out);
  }

  // Exchange this model's fields before tallying so a hybrid substyle never
  // returns another substyle's ghost contributions. Fields use model units.
  int pack_reverse_comm(int n, int first, double* buf) override {
    if (n == 0) {
      return 0;
    }
    int columns = 0;
    for (int i = 0; i < field_count; ++i) {
      columns += fields[i].width;
    }
    reverse_message_size(error, n, columns);
    int offset = 0;
    for (int i = 0; i < field_count; ++i) {
      const auto& field = fields[i];
      const auto start = static_cast<std::size_t>(first) * field.width;
      std::copy_n(field.values + start, n * field.width, buf + offset);
      offset += n * field.width;
    }
    return offset;
  }

  void unpack_reverse_comm(int n, int* list, double* buf) override {
    for (int i = 0; i < field_count; ++i) {
      const auto& field = fields[i];
      for (int j = 0; j < n; ++j) {
        double* row =
            field.values + static_cast<std::size_t>(list[j]) * field.width;
        for (int k = 0; k < field.width; ++k) {
          row[k] += *buf++;
        }
      }
    }
  }

 protected:
  // LAMMPS reuses the neighbor list across runs, even when settings or
  // coefficients have changed. Its address alone cannot validate the model.
  bool initialized = false;

  HostModelFrame host_frame() {
    return {lmp, list, type_idx_map, dist_unit_cvt_factor, long_range};
  }

  void evaluate_host(HostModelFrame& frame,
                     const StepParameters& params,
                     HostModelFrame::Output& out,
                     deepmd::AtomicOutputs<double> atomic,
                     bool report) {
    // The host supplies the age of the candidate rows. Each model checks its
    // own projection, including retained atoms and periodic image owners.
    const int age = primary_build == neighbor->ncalls ? neighbor->ago : 0;
    if (age == 0) {
      ensemble_build = -1;
    }
    try {
      // Membership can change between builds. Only models that normalize
      // over a filtered system need a count of the retained owners.
      const int owned = global_atoms.needs_membership() ? frame.mapped_owners()
                                                        : atom->nlocal;
      global_atoms.update(*primary, ensemble, atom->natoms, owned, world,
                          comm->nprocs > 1, true);
      frame.evaluate(*primary, out, atomic, age, params.frame, params.atomic);
      primary_build = neighbor->ncalls;
      if (!report) {
        return;
      }
      model_deviation.store(0, out.force, out.virial, out.magnetic);
      const int ensemble_age = ensemble_build == primary_build ? age : 0;
      HostModelFrame::Output other;
      for (std::size_t i = 0; i < ensemble.size(); ++i) {
        frame.evaluate(ensemble[i], other, {nullptr, nullptr}, ensemble_age,
                       params.frame, params.atomic);
        model_deviation.store(i + 1, other.force, other.virial, other.magnetic);
      }
      ensemble_build = primary_build;
    } catch (const deepmd_compat::deepmd_exception& e) {
      error->one(FLERR, e.what());
    }
  }

  // On repeated settings, PairModelKokkos fences the step stream before
  // releasing the models. Captured graphs can borrow device input and output
  // views until the last submission completes. At final destruction the
  // device views own their allocations and the SDK waits for its last
  // submission before releasing the execution state.
  virtual void retire_models() {
    ensemble.clear();
    primary.reset();
  }

  // Only the first model drives the dynamics. Further members evaluate
  // the same frame at the steps that write the model deviation.
  std::unique_ptr<Model> primary;
  std::deque<Model> ensemble;
  // A nonperiodic long-range model reads no cell.
  bool long_range = false;

 private:
  // Neighbor::ncalls identifies a build within a run even after a timestep
  // reset. Intermittent models can miss the step at which ago was zero.
  bigint primary_build = -1;
  bigint ensemble_build = -1;

  void load_models(const std::vector<std::string>& paths) {
    const int device = model_device();
    primary = std::make_unique<Model>();
    for (std::size_t i = 0; i < paths.size(); ++i) {
      Model& model = i == 0 ? *primary : ensemble.emplace_back();
      try {
        model.init(paths[i], device);
      } catch (const deepmd_compat::deepmd_exception& e) {
        error->one(FLERR, e.what());
      }
      if (i == 0) {
        numb_types_spin = model.numb_types_spin();
        dim_fparam = model.dim_fparam();
        dim_aparam = model.dim_aparam();
        dim_chg_spin = model.dim_chg_spin();
        model_cutoff = model.cutoff();
      } else if (model.dim_fparam() != dim_fparam ||
                 model.dim_aparam() != dim_aparam) {
        error->all(FLERR, std::string("pair style ") + force->pair_style +
                              ": ensemble models must have the same frame "
                              "and atomic parameter dimensions.");
      } else {
        model_cutoff = std::max(model_cutoff, model.cutoff());
      }
      if (lmp->citeme) {
        cite_model(model.get_citation_keys());
      }
    }
  }

  // The element list of a spin model describes the physical atoms even
  // when numb_types() includes additional virtual spin sites. Unnamed
  // models support only positional indices.
  static std::vector<std::string> model_type_names(Model& model) {
    std::string text;
    model.get_type_map(text);
    std::istringstream input(text);
    std::vector<std::string> names;
    for (std::string name; input >> name;) {
      names.push_back(name);
    }
    if (names.empty()) {
      names.resize(model.numb_types());
    }
    return names;
  }

  // Every model receives the type indices selected by pair_coeff for the first
  // model. Unselected elements may differ. An out-of-range positional index
  // is compatible only if every model ignores it.
  void check_ensemble_types(const std::vector<std::string>& first_types) {
    for (auto& model : ensemble) {
      const auto other_types = model_type_names(model);
      for (std::size_t ii = 0; ii < type_idx_map.size(); ++ii) {
        if (type_idx_map[ii] < 0) {
          continue;  // NULL in pair_coeff
        }
        const std::size_t type = type_idx_map[ii];
        const bool present = type < first_types.size();
        if (present != (type < other_types.size()) ||
            (present && first_types[type] != other_types[type])) {
          error->all(
              FLERR,
              "Incompatible model ensemble: pair_coeff maps atom type " +
                  std::to_string(ii + 1) + " to model index " +
                  std::to_string(type) +
                  ", which must designate the same element in every model.");
        }
      }
    }
  }

  // Pair Newton enables the atom and centroid reverse exchanges in LAMMPS.
  // Otherwise only the folded owner rows enter the shared tallies, even if
  // bond Newton still triggers a reverse exchange of the atom arrays.
  void tally(const HostModelFrame::Output& out) {
    const double factor = scale[1][1];
    const double energy_unit = ener_unit_cvt_factor;
    const double force_unit = force_unit_cvt_factor;
    const std::size_t count =
        force->newton_pair ? atom->nlocal + atom->nghost : atom->nlocal;
    for (std::size_t i = 0; i < count; ++i) {
      for (int d = 0; d < 3; ++d) {
        atom->f[i][d] += factor * out.force[3 * i + d] * force_unit;
        if (!out.magnetic.empty()) {
          atom->fm[i][d] += factor * out.magnetic[3 * i + d] * atom->sp[i][3] *
                            precession_unit_cvt_factor;
        }
      }
    }
    if (eflag_global) {
      eng_vdwl += factor * out.energy * energy_unit;
    }
    if (vflag_global) {
      add_model_virial(virial, out.virial.data(), factor, energy_unit, 6);
    }
    if (eflag_atom) {
      for (int i = 0; i < atom->nlocal; ++i) {
        eatom[i] += factor * out.atomic_energy[i] * energy_unit;
      }
    }
    if (cvflag_atom) {
      for (std::size_t i = 0; i < count; ++i) {
        add_model_virial(cvatom[i], out.atomic_virial.data() + 9 * i, factor,
                         energy_unit, 9);
      }
    }
  }

  void resolve_types() {
    if (!primary) {
      error->all(FLERR,
                 "Specify pair_style with model paths after read_restart");
    }
    const auto types = model_type_names(*primary);
    map_types(types);
    check_ensemble_types(types);
    std::string excluded;
    for (std::size_t i = 0; i < type_idx_map.size(); ++i) {
      auto& type = type_idx_map[i];
      if (type >= static_cast<int>(types.size())) {
        type = -1;
      }
      if (type < 0) {
        excluded += " " + std::to_string(i + 1);
      }
    }
    if (!excluded.empty() && (model_style == ModelStyle::DPA4Spin ||
                              type_names.size() < type_idx_map.size())) {
      error->warning(FLERR, std::string("pair style ") + force->pair_style +
                                " ignores atom type(s)" + excluded +
                                ". Specify an element or NULL for each type.");
    }
  }

  struct Field {
    double* values;
    int width;
  };
  std::array<Field, 3> fields;
  int field_count = 0;

  void reverse_outputs(HostModelFrame::Output& out, ModelDeviation* ensemble) {
    // The ensemble already contains the driving model. On other steps the
    // callbacks borrow its force buffers directly, including on empty ranks.
    if (ensemble) {
      fields[field_count++] = {ensemble->rows().data(), ensemble->width()};
    } else {
      fields[field_count++] = {out.force.data(), 3};
      if (this->atom->sp_flag) {
        fields[field_count++] = {out.magnetic.data(), 3};
      }
    }
    if (!this->force->newton_pair && this->cvflag_atom) {
      fields[field_count++] = {out.atomic_virial.data(), 9};
    }
    comm->reverse_comm(this);
    field_count = 0;
    if (ensemble && !this->force->newton_pair) {
      ensemble->driving_forces(out.force, out.magnetic);
    }
  }
};

}  // namespace LAMMPS_NS
