// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "brick_neighbor_list.h"
#include "model_common.h"
#ifdef DP_USE_CXX_API
#include "deepmd/DeepPot.h"
#include "deepmd/DeepSpin.h"
#include "deepmd/DeepTensor.h"
#endif

namespace LAMMPS_NS {

// One host neighbor list and owner mapping serve the driving model and
// every member of its ensemble. The list borrows the mapping until the
// last evaluation of the frame.
class HostModelFrame : protected Pointers {
 public:
  HostModelFrame(LAMMPS* lmp,
                 NeighList* list,
                 const std::vector<int>& type_map,
                 double length,
                 bool long_range = false)
      : Pointers(lmp),
        rows(*list, atom->nlocal),
        neighbors(BrickNeighborList::make<deepmd_compat::InputNlist>(
            comm, error, &world, &rows)) {
    types.resize(atom->nlocal + atom->nghost);
    coord.resize(3 * types.size());
    spin.resize(atom->sp_flag ? coord.size() : 0);
    neighbors.set_mask(NEIGHMASK);
    BrickNeighborList::map_owners(atom, comm, mapping);
    if (!mapping.empty()) {
      neighbors.set_mapping(mapping.data());
    }
    if (!long_range || !domain->nonperiodic) {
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

  int mapped_owners() const {
    return static_cast<int>(std::count_if(types.begin(),
                                          types.begin() + atom->nlocal,
                                          [](int type) { return type >= 0; }));
  }

  struct Output {
    double energy = 0.;
    std::vector<double> force, magnetic, virial, atomic_energy, atomic_virial;
  };

  void evaluate(deepmd_compat::DeepTensor& model, std::vector<double>& atomic) {
    model.compute(atomic, coord, types, cell, atom->nghost, neighbors);
  }

  void evaluate(deepmd_compat::DeepPot& model,
                Output& out,
                deepmd::AtomicOutputs<double> atomic,
                int age,
                const std::vector<double>& frame_params,
                const std::vector<double>& atom_params) {
    model.compute(out.energy, out.force, out.virial, atomic, coord, types, cell,
                  atom->nghost, neighbors, age, frame_params, atom_params);
  }

  void evaluate(deepmd_compat::DeepSpin& model,
                Output& out,
                deepmd::AtomicOutputs<double> atomic,
                int age,
                const std::vector<double>& frame_params,
                const std::vector<double>& atom_params) {
    model.compute(out.energy, out.force, out.magnetic, out.virial, atomic,
                  coord, spin, types, cell, atom->nghost, neighbors, age,
                  frame_params, atom_params);
  }

 private:
  std::vector<int> mapping, types;
  std::vector<double> coord, spin, cell;
  HostNeighborRows rows;
  deepmd_compat::InputNlist neighbors;
};

}  // namespace LAMMPS_NS
