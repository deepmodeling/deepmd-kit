// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LMP_DEEPMD_COMPACT_EVALUATION_H
#define LMP_DEEPMD_COMPACT_EVALUATION_H

#include <ostream>
#include <string>
#include <vector>

#include "brick_neighbor_list.h"
#include "lmptype.h"
#include "pointers.h"

namespace LAMMPS_NS {

class ModelDeviation;
class NeighList;

// Compact subsystem selection, single-rank packing, and backend neighbor-list
// cache consistency for ``pair_style deepmd``.
//
// When enabled via ``center_group`` and ``environment_cutoff``, every atom in
// the center group and every model atom within the cutoff (optionally promoted
// to whole molecules) remains active; excluded atoms receive model type -1 on
// the generic backend path or are omitted before crossing the LAMMPS/DeepMD
// API boundary on the single-rank packed path.
//
// Owning selection, packing, and backend cache-representation tracking here
// guarantees that force evaluation (``PairDeepMD::compute``) and auxiliary
// energy evaluation (``PairDeepMD::eval_energy_with_fparam``) always agree on
// compact membership, index space, and cache invalidation.
class CompactEvaluation : protected Pointers {
 public:
  // Resolved index space and backend neighbor-list age for a single model call.
  struct EvaluationPlan {
    bool packed = false;
    int nlocal = 0;
    int nghost = 0;
    int nall = 0;
    int ago = 0;
  };

  explicit CompactEvaluation(LAMMPS* lmp);

  // Whether ``word`` names a compact-evaluation option on the pair_style line.
  static bool is_option(const std::string& word);
  // Restore default options and clear selection, packing, and cache state
  // before a ``pair_style`` line is parsed.
  void reset();
  // Consume the option at ``arg[iarg]``: ``center_group``,
  // ``environment_cutoff``, or ``include_molecule``. Returns the number of
  // words consumed, or zero when ``arg[iarg]`` names another keyword.
  int parse(int narg, char** arg, int iarg, bool (*is_key)(const std::string&));
  // Enforce cross-option requirements after the ``pair_style`` loop finishes.
  void validate_settings() const;
  // Write active compact-evaluation settings to the rank-0 startup banner.
  void print_info(std::ostream& out, const std::string& pre) const;

  bool enabled() const { return enabled_; }
  // Neighbor cutoff covering both the model and the compact environment radius.
  double cutoff(double model_neighbor_cutoff) const;

  // Validate LAMMPS state (exclusions, atom IDs, center group, molecule IDs,
  // long-range models, and fix dplr) and refresh center atom tags at
  // init_style.
  void init_style(bool has_long_range);

  // Internal diagnostic hook for ``PairDeepMD::extract``:
  // ``"compact_packing"`` exposes a scalar double (1.0 when the most recent
  // evaluation used LAMMPS-side compact packing, 0.0 for the generic
  // representation or before evaluation). Setting the environment variable
  // ``DP_LAMMPS_DISABLE_COMPACT_PACKING`` forces the generic path without
  // changing compact selection semantics.
  void* extract(const char* name, int& dim);

  // Prepare model types, shifted coordinates, owner mapping, and backend cache
  // age for one evaluation. Invalidates packed topology and ``model_deviation``
  // ensemble caches whenever compact membership or index representation
  // changes.
  EvaluationPlan prepare_evaluation(NeighList* list,
                                    const std::vector<int>& type_idx_map,
                                    int model_ntypes,
                                    double dist_unit_cvt_factor,
                                    bool allow_packing,
                                    ModelDeviation& model_deviation,
                                    std::vector<int>& model_types,
                                    std::vector<double>& coords);

  // Assemble the DeepMD neighbor-list handle matching ``plan``.
  template <class Nlist>
  Nlist make_nlist(const EvaluationPlan& plan, NeighList* list) {
    if (plan.packed) {
      Nlist packed_list(packing_nlocal_, packing_ilist_.data(),
                        packing_numneigh_.data(), packing_firstneigh_.data());
      packed_list.set_mask(NEIGHMASK);
      if (!packing_mapping_.empty()) {
        packed_list.set_mapping(packing_mapping_.data());
      }
      return packed_list;
    }
    auto lmp_list = BrickNeighborList::make<Nlist>(comm, error, &world, list);
    lmp_list.set_mask(NEIGHMASK);
    if (!generic_mapping_.empty()) {
      lmp_list.set_mapping(generic_mapping_.data());
    }
    return lmp_list;
  }

  // Expand packed per-atom outputs back to full LAMMPS atom order, leaving
  // unselected atom slots at zero.
  void scatter_output(std::vector<double>& values,
                      int stride,
                      int full_nall) const;

  // Accumulate model forces into LAMMPS ``atom->f``. Packed outputs are added
  // directly to their original atom slots without allocating a full array.
  void accumulate_forces(double** f,
                         const std::vector<double>& dforce,
                         bool is_packed,
                         double factor,
                         int full_nall) const;

  // Selection mask and global selected atom count for
  // ``ModelDeviation::write``. Returns nullptr / 0 when compact evaluation is
  // disabled.
  const std::vector<unsigned char>* selected() const {
    return enabled_ ? &selected_ : nullptr;
  }
  bigint selected_natoms() const { return enabled_ ? selected_natoms_ : 0; }

 private:
  std::vector<tagint> allgather_unique_tagints(
      std::vector<tagint> local_values) const;
  void refresh_center_tags();
  void validate_neighbor_list(const NeighList* list,
                              const std::vector<int>& type_idx_map,
                              int model_ntypes) const;
  bool apply_selection(const NeighList* list,
                       const std::vector<int>& type_idx_map,
                       int model_ntypes,
                       std::vector<int>& model_types);
  bool can_use_packing(const NeighList* list, bool allow_packing) const;
  void rebuild_packing(const NeighList* list);
  void pack_inputs(const std::vector<int>& full_types,
                   double dist_unit_cvt_factor,
                   std::vector<int>& packed_types,
                   std::vector<double>& packed_coordinates) const;

  bool enabled_;
  bool include_molecule_;
  bool center_group_set_;
  bool environment_cutoff_set_;
  bool include_molecule_set_;
  bool center_group_dynamic_;
  int center_group_bit_;
  double environment_cutoff_;
  std::string center_group_id_;

  bigint selected_natoms_;
  std::vector<tagint> center_tags_;
  // Center membership is stable between neighbor rebuilds for a static group.
  // Cache it in LAMMPS atom order so the per-step cutoff search walks only
  // pair neighbor rows owned by center atoms.
  std::vector<unsigned char> is_center_;
  std::vector<unsigned char> selected_;

  // Single-rank compact packing removes excluded atoms before crossing the
  // LAMMPS/DeepMD API boundary. The atom map and filtered neighbor rows are
  // stable until LAMMPS rebuilds its neighbor list or compact membership
  // changes; only coordinates are refreshed on ordinary MD steps.
  bool packing_disabled_;
  bool packing_valid_;
  // DeepPot caches native neighbor data when ``ago`` is nonzero. Track whether
  // that cache holds full LAMMPS indices (0) or compact packed indices (1) so
  // force and auxiliary callers sharing ``deep_pot`` cannot cross-reuse it.
  int cache_representation_;
  // Scalar-double storage matches LAMMPS extract_pair's Python interface.
  double packing_state_;
  int packing_nlocal_;
  int packing_nghost_;
  std::vector<int> packing_old_to_new_;
  std::vector<int> packing_new_to_old_;
  std::vector<int> packing_ilist_;
  std::vector<int> packing_numneigh_;
  std::vector<std::vector<int> > packing_neighbors_;
  std::vector<int*> packing_firstneigh_;
  std::vector<int> packing_mapping_;
  std::vector<int> generic_mapping_;
};

}  // namespace LAMMPS_NS

#endif
