// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

#include "comm.h"
#include "domain.h"
#include "force.h"
#include "pair_base.h"
#ifdef DP_USE_CXX_API
#ifdef LMPPLUGIN
#include "DeepPot.h"
#include "DeepSpin.h"
#include "DeepTensor.h"
#else
#include "deepmd/DeepPot.h"
#include "deepmd/DeepSpin.h"
#include "deepmd/DeepTensor.h"
#endif
#endif

namespace LAMMPS_NS {

// LAMMPS stores the tilt factors in yz, xz, xy order. The model reads
// lattice vectors as rows and positions relative to the cell origin.
inline std::array<double, 9> model_cell(const Domain& domain, double length) {
  const auto* h = domain.h;
  return {h[0] / length,
          0.,
          0.,
          h[5] / length,
          h[1] / length,
          0.,
          h[4] / length,
          h[3] / length,
          h[2] / length};
}

// The first six centroid components also define the global virial order.
constexpr int kModelVirial[9] = {0, 4, 8, 3, 6, 7, 1, 2, 5};
constexpr double kSpinHBar = 6.5821191e-04;  // eV ps

inline void add_model_virial(double* target,
                             const double* values,
                             double scale,
                             double energy_unit,
                             int count) {
  for (int k = 0; k < count; ++k) {
    target[k] += scale * values[kModelVirial[k]] * energy_unit;
  }
}

template <class Model>
class PairModelHost;

// One host neighbor list and owner mapping serve the driving model and
// every member of its ensemble. The list borrows the mapping until the
// last evaluation of the frame.
class HostModelFrame : protected Pointers {
 public:
  // Only the owned input arrays may outlive the borrowed neighbor list.
  struct Inputs {
    std::vector<int> mapping, types;
    std::vector<double> coord, spin, cell;

    bool operator==(const Inputs& other) const {
      return cell == other.cell && types == other.types &&
             mapping == other.mapping && coord == other.coord &&
             spin == other.spin;
    }

    std::size_t memory_usage() const {
      return sizeof(int) * (mapping.capacity() + types.capacity()) +
             sizeof(double) *
                 (coord.capacity() + spin.capacity() + cell.capacity());
    }
  };

  Inputs inputs;

  HostModelFrame(LAMMPS* lmp,
                 NeighList* list,
                 const std::vector<int>& type_map,
                 double length,
                 bool long_range = false,
                 Inputs storage = {})
      : Pointers(lmp),
        inputs(std::move(storage)),
        rows(*list, atom->nlocal),
        neighbors(BrickNeighborList::make<deepmd_compat::InputNlist>(
            comm, error, &world, &rows)) {
    auto& [mapping, types, coord, spin, cell] = inputs;
    types.resize(atom->nlocal + atom->nghost);
    coord.resize(3 * types.size());
    spin.resize(atom->sp_flag ? coord.size() : 0);
    neighbors.set_mask(NEIGHMASK);
    BrickNeighborList::map_owners(atom, comm, mapping);
    if (!mapping.empty()) {
      neighbors.set_mapping(mapping.data());
    }
    if (long_range && domain->nonperiodic) {
      cell.clear();
    } else {
      const auto box = model_cell(*domain, length);
      cell.assign(box.begin(), box.end());
    }
    for (std::size_t i = 0; i < types.size(); ++i) {
      types[i] = type_map[atom->type[i] - 1];
      for (int d = 0; d < 3; ++d) {
        coord[3 * i + d] = (atom->x[i][d] - domain->boxlo[d]) / length;
        if (atom->sp_flag) {
          spin[3 * i + d] = atom->sp[i][d] * atom->sp[i][3];
        }
      }
    }
  }

  template <class Model>
  int update(Model& model,
             std::deque<Model>& ensemble,
             GlobalAtomCount& count,
             ModelDeviation& deviation,
             bool same_list = false) {
    // A newly built list has age zero throughout the step. Only its first
    // evaluation rebuilds the topology unless the owner mapping changes.
    const int age = count.update_host(
        model, ensemble, atom->natoms, inputs.types, atom->nlocal,
        same_list ? 1 : neighbor->ago, world, comm->nprocs > 1, inputs.mapping);
    if (age == 0) {
      deviation.invalidate_neighbors();
    }
    return age;
  }

  struct Output {
    double energy = 0.;
    std::vector<double> force, magnetic, virial, atomic_energy, atomic_virial;

    std::size_t memory_usage() const {
      return sizeof(double) *
             (force.capacity() + magnetic.capacity() + virial.capacity() +
              atomic_energy.capacity() + atomic_virial.capacity());
    }
  };

  void evaluate(deepmd_compat::DeepTensor& model, std::vector<double>& atomic) {
    model.compute(atomic, inputs.coord, inputs.types, inputs.cell, atom->nghost,
                  neighbors);
  }

  void evaluate(deepmd_compat::DeepPot& model,
                Output& out,
                bool atomic,
                int age,
                const std::vector<double>& frame_params,
                const std::vector<double>& atom_params,
                const std::vector<double>& charge) {
    const auto& [mapping, types, coord, spin, cell] = inputs;
    if (atomic) {
      model.compute(out.energy, out.force, out.virial, out.atomic_energy,
                    out.atomic_virial, coord, types, cell, atom->nghost,
                    neighbors, age, frame_params, atom_params, charge);
    } else {
      model.compute(out.energy, out.force, out.virial, coord, types, cell,
                    atom->nghost, neighbors, age, frame_params, atom_params,
                    charge);
    }
  }

  void evaluate(deepmd_compat::DeepSpin& model,
                Output& out,
                bool atomic,
                int age,
                const std::vector<double>& frame_params,
                const std::vector<double>& atom_params,
                const std::vector<double>& charge) {
    const auto& [mapping, types, coord, spin, cell] = inputs;
    // A node-free native-spin domain contributes zero and still participates
    // in the pair exchange and ensemble reductions.
    if (types.empty() && model.uses_native_spin_scheme()) {
      out = {};
      out.virial.assign(9, 0.);
      return;
    }
    if (atomic) {
      model.compute(out.energy, out.force, out.magnetic, out.virial,
                    out.atomic_energy, out.atomic_virial, coord, spin, types,
                    cell, atom->nghost, neighbors, age, frame_params,
                    atom_params, charge);
    } else {
      model.compute(out.energy, out.force, out.magnetic, out.virial, coord,
                    spin, types, cell, atom->nghost, neighbors, age,
                    frame_params, atom_params, charge);
    }
  }

  template <class Model>
  Output compute(PairModelHost<Model>* pair,
                 Model& model,
                 std::deque<Model>& ensemble,
                 ModelDeviation& deviation,
                 int age,
                 const std::vector<double>& frame_params,
                 const std::vector<double>& atom_params,
                 const std::vector<double>& charge = {}) {
    Output result;
    const bool report = deviation.due();
    try {
      evaluate(model, result, pair->eflag_atom || pair->cvflag_atom, age,
               frame_params, atom_params, charge);
      if (report) {
        deviation.store(0, result.force, result.virial, result.magnetic);
        const int ensemble_age = deviation.ensemble_ago();
        Output other;
        for (std::size_t i = 0; i < ensemble.size(); ++i) {
          evaluate(ensemble[i], other, false, ensemble_age, frame_params,
                   atom_params, charge);
          deviation.store(i + 1, other.force, other.virial, other.magnetic);
        }
      }
    } catch (deepmd_compat::deepmd_exception& e) {
      error->one(FLERR, e.what());
    }
    if (report || !force->newton_pair) {
      pair->reverse_outputs(result, report ? &deviation : nullptr);
    }
    if (report) {
      deviation.write();
    }
    return result;
  }

  // Pair Newton enables the atom and centroid reverse exchanges in LAMMPS.
  // Otherwise only the folded owner rows enter the shared tallies, even if
  // bond Newton still triggers a reverse exchange of the atom arrays.
  void tally(Pair* pair,
             const Output& out,
             int eflag,
             int vflag,
             double scale,
             double energy_unit,
             double force_unit) const {
    const std::size_t count =
        force->newton_pair ? inputs.types.size() : atom->nlocal;
    for (std::size_t i = 0; i < count; ++i) {
      for (int d = 0; d < 3; ++d) {
        atom->f[i][d] += scale * out.force[3 * i + d] * force_unit;
        if (!out.magnetic.empty()) {
          // SPIN stores -dE/dS in the precession convention, scaled by
          // the moment magnitude divided by the reduced Planck constant.
          atom->fm[i][d] += scale * out.magnetic[3 * i + d] * atom->sp[i][3] *
                            (force_unit / kSpinHBar);
        }
      }
    }
    if (eflag) {
      pair->eng_vdwl += scale * out.energy * energy_unit;
    }
    if (vflag) {
      add_model_virial(pair->virial, out.virial.data(), scale, energy_unit, 6);
    }
    if (pair->eflag_atom) {
      for (int i = 0; i < atom->nlocal; ++i) {
        pair->eatom[i] += scale * out.atomic_energy[i] * energy_unit;
      }
    }
    if (pair->cvflag_atom) {
      for (std::size_t i = 0; i < count; ++i) {
        add_model_virial(pair->cvatom[i], out.atomic_virial.data() + 9 * i,
                         scale, energy_unit, 9);
      }
    }
  }

 private:
  HostNeighborRows rows;
  deepmd_compat::InputNlist neighbors;
};

// Each pair_style command replaces the ensemble and its run parameters.
// LAMMPS keeps the pair_coeff selection and scale when it reuses the style.
template <class Model>
class PairModelHost : public PairDeepBaseModel {
 public:
  using PairDeepBaseModel::PairDeepBaseModel;

  void settings(int narg, char** arg) override {
    const auto is_key = keywords();
    std::vector<std::string> paths;
    while (static_cast<int>(paths.size()) < narg &&
           !is_key(arg[paths.size()])) {
      paths.emplace_back(arg[paths.size()]);
    }
    if (paths.empty()) {
      error->all(FLERR,
                 "Illegal pair_style command: specify the model paths "
                 "before the keywords.");
    }

    if (primary) {
      retire_models();
    }
    reset_options();
    const int device = model_device();
    const double radius = load_ensemble(
        paths, primary, ensemble,
        [&](Model& model, const std::string& path) {
          try {
            model.init(path, device);
          } catch (deepmd_compat::deepmd_exception& e) {
            error->one(FLERR, e.what());
          }
        },
        force->pair_style, lmp);
    cutoff = radius * dist_unit_cvt_factor;
    numb_types_spin = primary->numb_types_spin();
    dim_fparam = primary->dim_fparam();
    dim_aparam = primary->dim_aparam();
    dim_chg_spin = primary->dim_chg_spin();
    parse_options(narg, arg, static_cast<int>(paths.size()), is_key);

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
    }

    model_deviation.setup(static_cast<int>(paths.size()),
                          model_style != ModelStyle::DeepMD, is_restart,
                          ener_unit_cvt_factor, force_unit_cvt_factor);
    // PairHybrid collects the largest communication width during settings.
    comm_reverse = model_deviation.width();
    comm_reverse_off = model_deviation.width() + 9;
    print_settings(paths, primary->numb_types());
  }

  void coeff(int narg, char** arg) override {
    set_coefficients(narg, arg);
    resolve_types();
  }

  void init_style() override {
    // An intervening pair_coeff may replace the selection completely.
    // Resolve retained names only once the selection for this run is final.
    if (type_idx_map.empty()) {
      resolve_types();
    }
    PairDeepBaseModel::init_style();
    global_atoms.setup(type_idx_map, *primary, ensemble);
  }

  // Exchange this model's fields before tallying so a hybrid substyle never
  // returns another substyle's ghost contributions. Fields use model units.
  int pack_reverse_comm(int n, int first, double* buf) override {
    if (n == 0) {
      return 0;
    }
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
  // A captured model can refer to the pair's device buffers. Release every
  // model before the device style retires those buffers.
  virtual void retire_models() {
    ensemble.clear();
    primary.reset();
  }

  // Only the first model drives the dynamics. Further members evaluate
  // the same frame at the steps that write the model deviation.
  std::unique_ptr<Model> primary;
  std::deque<Model> ensemble;

 private:
  void resolve_types() {
    if (!primary) {
      error->all(FLERR,
                 "Specify pair_style with model paths after read_restart");
    }
    const auto types = model_type_names(*primary);
    map_types(types);
    check_ensemble_types(type_idx_map, types, ensemble, error);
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
                                ": they map to no model element.");
    }
  }

  friend class HostModelFrame;
  struct Field {
    double* values;
    int width;
  };
  std::array<Field, 3> fields;
  int field_count = 0;

  void exchange_fields() {
#if LAMMPS_VERSION_NUMBER >= 20220324
    this->comm->reverse_comm(this);
#else
    this->comm->reverse_comm_pair(this);
#endif
    field_count = 0;
  }

 protected:
  void reverse_field(double* values, int width) {
    fields[field_count++] = {values, width};
    exchange_fields();
  }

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
    exchange_fields();
    if (ensemble && !this->force->newton_pair) {
      ensemble->driving_forces(out.force, out.magnetic);
    }
  }
};

}  // namespace LAMMPS_NS
