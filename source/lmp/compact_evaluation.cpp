// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compact_evaluation.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "group.h"
#include "model_deviation.h"
#include "modify_lookup.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "utils.h"

using namespace LAMMPS_NS;

namespace {
// LAMMPS 2025 added leading (file, line) arguments to Domain::minimum_image.
// Dispatch via SFINAE so both legacy (e.g. 23Jun2022) and current headers
// build.
template <class DomainT>
auto apply_minimum_image(DomainT* domain,
                         const char* file,
                         int line,
                         double& dx,
                         double& dy,
                         double& dz,
                         int)
    -> decltype(domain->minimum_image(file, line, dx, dy, dz), void()) {
  domain->minimum_image(file, line, dx, dy, dz);
}

template <class DomainT>
auto apply_minimum_image(
    DomainT* domain, const char*, int, double& dx, double& dy, double& dz, long)
    -> decltype(domain->minimum_image(dx, dy, dz), void()) {
  domain->minimum_image(dx, dy, dz);
}
}  // namespace

CompactEvaluation::CompactEvaluation(LAMMPS* lmp)
    : Pointers(lmp),
      packing_disabled_(std::getenv("DP_LAMMPS_DISABLE_COMPACT_PACKING") !=
                        nullptr) {
  reset();
}

bool CompactEvaluation::is_option(const std::string& word) {
  return word == "center_group" || word == "environment_cutoff" ||
         word == "include_molecule";
}

void CompactEvaluation::reset() {
  enabled_ = false;
  include_molecule_ = true;
  center_group_set_ = false;
  environment_cutoff_set_ = false;
  include_molecule_set_ = false;
  center_group_dynamic_ = false;
  center_group_bit_ = 0;
  environment_cutoff_ = 0.0;
  center_group_id_.clear();

  selected_natoms_ = 0;
  center_tags_.clear();
  is_center_.clear();
  selected_.clear();

  packing_valid_ = false;
  cache_representation_ = -1;
  packing_state_ = 0.0;
  packing_nlocal_ = 0;
  packing_nghost_ = 0;
  packing_old_to_new_.clear();
  packing_new_to_old_.clear();
  packing_ilist_.clear();
  packing_numneigh_.clear();
  packing_neighbors_.clear();
  packing_firstneigh_.clear();
  packing_mapping_.clear();
  generic_mapping_.clear();
}

int CompactEvaluation::parse(int narg,
                             char** arg,
                             int iarg,
                             bool (*is_key)(const std::string&)) {
  const std::string word(arg[iarg]);
  if (word == "center_group") {
    if (center_group_set_) {
      error->all(FLERR, "center_group may be specified only once");
    }
    if (iarg + 1 >= narg || is_key(arg[iarg + 1])) {
      error->all(FLERR, "Illegal center_group, group ID is not provided");
    }
    enabled_ = true;
    center_group_id_ = arg[iarg + 1];
    center_group_set_ = true;
    return 2;
  }
  if (word == "environment_cutoff") {
    if (environment_cutoff_set_) {
      error->all(FLERR, "environment_cutoff may be specified only once");
    }
    if (iarg + 1 >= narg || is_key(arg[iarg + 1])) {
      error->all(FLERR, "Illegal environment_cutoff, value is not provided");
    }
    environment_cutoff_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (!std::isfinite(environment_cutoff_) || environment_cutoff_ <= 0.0) {
      error->all(FLERR,
                 "environment_cutoff must be a finite value greater than "
                 "zero");
    }
    environment_cutoff_set_ = true;
    return 2;
  }
  if (word == "include_molecule") {
    if (include_molecule_set_) {
      error->all(FLERR, "include_molecule may be specified only once");
    }
    if (iarg + 1 >= narg || is_key(arg[iarg + 1])) {
      error->all(FLERR, "Illegal include_molecule, yes/no is not provided");
    }
    include_molecule_ = utils::logical(FLERR, arg[iarg + 1], false, lmp) != 0;
    include_molecule_set_ = true;
    return 2;
  }
  return 0;
}

void CompactEvaluation::validate_settings() const {
  if (enabled_ && !environment_cutoff_set_) {
    error->all(FLERR,
               "center_group requires environment_cutoff in pair_style "
               "deepmd");
  }
  if (!enabled_ && (environment_cutoff_set_ || include_molecule_set_)) {
    error->all(FLERR,
               "environment_cutoff and include_molecule require center_group "
               "in pair_style deepmd");
  }
}

void CompactEvaluation::print_info(std::ostream& out,
                                   const std::string& pre) const {
  if (!enabled_) {
    return;
  }
  out << pre << "compact center group: " << center_group_id_ << std::endl
      << pre << "environment cutoff: " << environment_cutoff_ << std::endl
      << pre << "include molecules:  " << (include_molecule_ ? "yes" : "no")
      << std::endl;
}

double CompactEvaluation::cutoff(double model_neighbor_cutoff) const {
  if (!enabled_) {
    return model_neighbor_cutoff;
  }
  return std::max(model_neighbor_cutoff, environment_cutoff_);
}

void* CompactEvaluation::extract(const char* name, int& dim) {
  if (std::strcmp(name, "compact_packing") == 0) {
    dim = 0;
    return &packing_state_;
  }
  return nullptr;
}

void CompactEvaluation::init_style(bool has_long_range) {
  packing_valid_ = false;
  if (!enabled_) {
    return;
  }
  if (has_long_range) {
    error->all(FLERR,
               "compact pair_style deepmd does not support models with a "
               "long-range module");
  }
  // Compact selection reconstructs the environment from the pair neighbor
  // list. User exclusions remove otherwise eligible pairs before that list
  // reaches this style, and unlike special_bonds there is no bounded topology
  // list from which every excluded partner can be recovered.
  if (neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol) {
    error->all(
        FLERR,
        "compact pair_style deepmd does not support neigh_modify exclude");
  }
  // Inclusion groups leave neighbor rows outside atom->nfirst uninitialized.
  // Compact centers and whole-molecule promotion can select those atoms, so
  // rebuilding their environment requires a list covering every local atom.
  if (neighbor->includegroup) {
    error->all(
        FLERR,
        "compact pair_style deepmd does not support neigh_modify include");
  }
  if (!atom->tag_enable) {
    error->all(FLERR,
               "compact pair_style deepmd requires atom IDs to be enabled");
  }
  const int center_group_index = group->find(center_group_id_.c_str());
  if (center_group_index < 0) {
    error->all(FLERR, "center_group " + center_group_id_ +
                          " for pair_style deepmd does not exist");
  }
  center_group_bit_ = group->bitmask[center_group_index];
  center_group_dynamic_ = group->dynamic[center_group_index] != 0;
  if (include_molecule_ && !atom->molecule_flag) {
    error->all(FLERR,
               "include_molecule yes requires an atom style with molecule "
               "IDs");
  }
  if (deepmd_has_fix_by_style(modify, "dplr")) {
    error->all(FLERR, "compact pair_style deepmd does not support fix dplr");
  }
  refresh_center_tags();
}

std::vector<tagint> CompactEvaluation::allgather_unique_tagints(
    std::vector<tagint> local_values) const {
  std::sort(local_values.begin(), local_values.end());
  local_values.erase(std::unique(local_values.begin(), local_values.end()),
                     local_values.end());
  if (comm->nprocs == 1) {
    return local_values;
  }

  // LAMMPS serial MPI stubs declare send buffers as void*, so MPI send
  // scalars must remain mutable even though the collective does not alter them.
  int local_count = static_cast<int>(local_values.size());
  std::vector<int> counts(comm->nprocs, 0);
  std::vector<int> displacements(comm->nprocs, 0);
  MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  int total_count = 0;
  for (int rank = 0; rank < comm->nprocs; ++rank) {
    displacements[rank] = total_count;
    total_count += counts[rank];
  }
  if (total_count == 0) {
    return {};
  }

  std::vector<tagint> gathered(total_count);
  MPI_Allgatherv(local_values.data(), local_count, MPI_LMP_TAGINT,
                 gathered.data(), counts.data(), displacements.data(),
                 MPI_LMP_TAGINT, world);
  std::sort(gathered.begin(), gathered.end());
  gathered.erase(std::unique(gathered.begin(), gathered.end()), gathered.end());
  return gathered;
}

void CompactEvaluation::refresh_center_tags() {
  std::vector<tagint> local_center_tags;
  local_center_tags.reserve(atom->nlocal);
  for (int ii = 0; ii < atom->nlocal; ++ii) {
    if (atom->mask[ii] & center_group_bit_) {
      local_center_tags.push_back(atom->tag[ii]);
    }
  }
  center_tags_ = allgather_unique_tagints(std::move(local_center_tags));
  if (center_tags_.empty()) {
    error->all(FLERR, "center_group for pair_style deepmd is empty");
  }
}

void CompactEvaluation::validate_neighbor_list(
    const NeighList* list,
    const std::vector<int>& type_idx_map,
    int model_ntypes) const {
  if (!enabled_ || list == nullptr) {
    return;
  }
  if (list->iskip == nullptr && list->ijskip == nullptr) {
    return;
  }
  // Under pair_style hybrid, assigning a type pair between model-mapped types
  // to another sub-style sets iskip/ijskip so LAMMPS omits those pairs from
  // this style's neighbor list. Compact environment discovery walks this list
  // and would silently drop atoms that full-system evaluation still evaluates.
  // Skipping types mapped to NULL (not represented by the model) is safe.
  const int ntypes = atom->ntypes;
  const auto is_model_type = [&](int lmp_type) {
    const int idx = lmp_type - 1;
    return idx >= 0 && static_cast<size_t>(idx) < type_idx_map.size() &&
           type_idx_map[idx] >= 0 && type_idx_map[idx] < model_ntypes;
  };
  for (int itype = 1; itype <= ntypes; ++itype) {
    if (!is_model_type(itype)) {
      continue;
    }
    if (list->iskip && list->iskip[itype]) {
      error->all(FLERR,
                 "compact pair_style deepmd does not support hybrid neighbor "
                 "lists that skip model atom types or pairs");
    }
    if (list->ijskip) {
      for (int jtype = 1; jtype <= ntypes; ++jtype) {
        if (is_model_type(jtype) && list->ijskip[itype][jtype]) {
          error->all(FLERR,
                     "compact pair_style deepmd does not support hybrid "
                     "neighbor lists that skip model atom types or pairs");
        }
      }
    }
  }
}

bool CompactEvaluation::apply_selection(const NeighList* list,
                                        const std::vector<int>& type_idx_map,
                                        int model_ntypes,
                                        std::vector<int>& model_types) {
  if (!enabled_) {
    return false;
  }

  if (center_tags_.empty() || center_group_dynamic_ || neighbor->ago == 0) {
    refresh_center_tags();
  }

  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  double** const x = atom->x;
  tagint* const tag = atom->tag;
  tagint* const molecule = atom->molecule;
  const auto is_model_atom = [&model_types, model_ntypes](int index) {
    return model_types[index] >= 0 && model_types[index] < model_ntypes;
  };

  // Atom order and the ghost set remain stable between neighbor rebuilds.
  // Dynamic groups are the exception because their membership may change on
  // any step even when the neighbor topology does not.
  if (is_center_.size() != static_cast<size_t>(nall) || center_group_dynamic_ ||
      neighbor->ago == 0) {
    is_center_.resize(nall);
    for (int ii = 0; ii < nall; ++ii) {
      is_center_[ii] =
          std::binary_search(center_tags_.begin(), center_tags_.end(), tag[ii]);
    }
  }

  int invalid_center_local = 0;
  for (int ii = 0; ii < nlocal; ++ii) {
    if (is_center_[ii] && !is_model_atom(ii)) {
      invalid_center_local = 1;
    }
  }
  int invalid_center = 0;
  MPI_Allreduce(&invalid_center_local, &invalid_center, 1, MPI_INT, MPI_MAX,
                world);
  if (invalid_center) {
    error->all(FLERR,
               "center_group for pair_style deepmd contains an atom whose "
               "type is not represented by the DeepMD model");
  }

  if (list == nullptr) {
    error->all(FLERR,
               "compact pair_style deepmd requires an available pair "
               "neighbor list");
  }
  // NeighList::post_constructor populates iskip/ijskip after Pair::init_list,
  // so validate the finalized skip tables here before reading neighbor rows.
  validate_neighbor_list(list, type_idx_map, model_ntypes);

  // The DeepMD full neighbor list already contains every ordinary atom pair
  // within the environment cutoff (plus skin), including the correct ghost
  // image in triclinic cells. Walking only center rows avoids an O(Ncenter*N)
  // all-atom scan on every step. Pairs removed by special_bonds are handled
  // separately below so compact selection remains independent of force-field
  // exclusions.
  const double environment_cutsq = environment_cutoff_ * environment_cutoff_;
  std::vector<tagint> local_selection_keys;
  int invalid_molecule_local = 0;
  const auto select_environment_atom = [&](int center, int environment,
                                           bool use_minimum_image) {
    if (is_center_[environment] || !is_model_atom(environment)) {
      return;
    }
    double dx = x[environment][0] - x[center][0];
    double dy = x[environment][1] - x[center][1];
    double dz = x[environment][2] - x[center][2];
    if (use_minimum_image) {
      ::apply_minimum_image(domain, FLERR, dx, dy, dz, 0);
    }
    if (dx * dx + dy * dy + dz * dz >= environment_cutsq) {
      return;
    }
    if (include_molecule_) {
      if (molecule[environment] <= 0) {
        invalid_molecule_local = 1;
        return;
      }
      local_selection_keys.push_back(molecule[environment]);
    } else {
      local_selection_keys.push_back(tag[environment]);
    }
  };

  for (int ii = 0; ii < nlocal; ++ii) {
    if (!is_center_[ii]) {
      continue;
    }
    const int jnum = list->numneigh[ii];
    int* const jlist = list->firstneigh[ii];
    for (int jj = 0; jj < jnum; ++jj) {
      select_environment_atom(ii, jlist[jj] & NEIGHMASK, false);
    }
  }

  // Both zero-valued special_bonds factors remove the corresponding pair
  // from the neighbor list. Recover only those few pairs by tag. Building
  // the tag lookup is deferred until a non-center excluded partner is found;
  // the usual DPRc case has an entire bonded QM molecule in center_group and
  // therefore pays no hash-table cost.
  if (atom->molecular != Atom::ATOMIC && atom->special && atom->nspecial) {
    // Note: duplicate ghost tags map to the first encountered periodic image.
    // Callers must only read image-invariant fields (tag, molecule) or apply
    // minimum-image distance conventions to the returned index.
    std::unordered_map<tagint, int> tag_to_index;
    const auto find_atom_by_tag = [&](tagint atom_tag) {
      if (tag_to_index.empty()) {
        tag_to_index.reserve(nall);
        for (int jj = 0; jj < nall; ++jj) {
          tag_to_index.emplace(tag[jj], jj);
        }
      }
      const auto found = tag_to_index.find(atom_tag);
      return found == tag_to_index.end() ? -1 : found->second;
    };

    for (int ii = 0; ii < nlocal; ++ii) {
      if (!is_center_[ii]) {
        continue;
      }
      for (int level = 1; level <= 3; ++level) {
        if (force->special_lj[level] != 0.0 ||
            force->special_coul[level] != 0.0) {
          continue;
        }
        const int begin = level == 1 ? 0 : atom->nspecial[ii][level - 2];
        const int end = atom->nspecial[ii][level - 1];
        for (int jj = begin; jj < end; ++jj) {
          const tagint special_tag = atom->special[ii][jj];
          if (std::binary_search(center_tags_.begin(), center_tags_.end(),
                                 special_tag)) {
            continue;
          }
          const int special_index = find_atom_by_tag(special_tag);
          if (special_index >= 0) {
            select_environment_atom(ii, special_index, true);
          }
        }
      }
    }
  }
  int invalid_molecule = 0;
  MPI_Allreduce(&invalid_molecule_local, &invalid_molecule, 1, MPI_INT, MPI_MAX,
                world);
  if (invalid_molecule) {
    error->all(FLERR,
               "include_molecule yes requires positive molecule IDs for all "
               "environment atoms selected by pair_style deepmd");
  }

  const std::vector<tagint> selected_keys =
      allgather_unique_tagints(std::move(local_selection_keys));
  std::vector<unsigned char> selected(nall, 0);
  int selected_nlocal = 0;
  for (int ii = 0; ii < nall; ++ii) {
    const tagint key = include_molecule_ ? molecule[ii] : tag[ii];
    const bool selected_environment =
        std::binary_search(selected_keys.begin(), selected_keys.end(), key);
    const bool active =
        is_model_atom(ii) && (is_center_[ii] || selected_environment);
    selected[ii] = active;
    if (!active) {
      model_types[ii] = -1;
    } else if (ii < nlocal) {
      ++selected_nlocal;
    }
  }

  // Combine the selected atom count and membership-change flag into a single
  // MPI_Allreduce; summing the per-rank 0/1 flags tests whether any rank
  // observed a change. Keep the send buffer mutable for LAMMPS STUBS/mpi.h.
  bigint local_summary[2] = {
      static_cast<bigint>(selected_nlocal),
      static_cast<bigint>(selected_ != selected ? 1 : 0),
  };
  bigint global_summary[2] = {0, 0};
  MPI_Allreduce(local_summary, global_summary, 2, MPI_LMP_BIGINT, MPI_SUM,
                world);
  selected_natoms_ = global_summary[0];
  if (selected_natoms_ == 0) {
    error->all(FLERR, "compact pair_style deepmd selected no model atoms");
  }

  selected_ = std::move(selected);
  const bool selection_changed = global_summary[1] != 0;
  if (selection_changed) {
    // Invalidate packed topology immediately so neither force evaluation nor
    // auxiliary energy evaluation can later reuse stale packed indices.
    packing_valid_ = false;
  }
  return selection_changed;
}

bool CompactEvaluation::can_use_packing(const NeighList* list,
                                        bool allow_packing) const {
  // MPI communication metadata must be remapped together with the atom and
  // neighbor indices. Keep the optimized path deliberately single-rank for
  // now; callers also pass allow_packing = false when per-atom parameters
  // (compute/TTM) require native atom indexing or when an auxiliary energy
  // call stays on the generic path.
  return enabled_ && allow_packing && !packing_disabled_ && list != nullptr &&
         comm->nprocs == 1;
}

void CompactEvaluation::rebuild_packing(const NeighList* list) {
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  if (selected_.size() != static_cast<size_t>(nall)) {
    error->all(FLERR,
               "internal error while packing compact pair_style deepmd "
               "selection");
  }

  packing_old_to_new_.assign(nall, -1);
  packing_new_to_old_.clear();
  packing_new_to_old_.reserve(nall);

  // DeepMD requires owned atoms before ghosts so nghost unambiguously defines
  // the local/ghost boundary in the packed coordinate and type arrays.
  for (int old_index = 0; old_index < nlocal; ++old_index) {
    if (!selected_[old_index]) {
      continue;
    }
    packing_old_to_new_[old_index] =
        static_cast<int>(packing_new_to_old_.size());
    packing_new_to_old_.push_back(old_index);
  }
  packing_nlocal_ = static_cast<int>(packing_new_to_old_.size());
  for (int old_index = nlocal; old_index < nall; ++old_index) {
    if (!selected_[old_index]) {
      continue;
    }
    packing_old_to_new_[old_index] =
        static_cast<int>(packing_new_to_old_.size());
    packing_new_to_old_.push_back(old_index);
  }
  packing_nghost_ =
      static_cast<int>(packing_new_to_old_.size()) - packing_nlocal_;

  packing_ilist_.resize(packing_nlocal_);
  packing_numneigh_.resize(packing_nlocal_);
  packing_neighbors_.clear();
  packing_neighbors_.resize(packing_nlocal_);
  for (int new_index = 0; new_index < packing_nlocal_; ++new_index) {
    packing_ilist_[new_index] = new_index;
    const int old_index = packing_new_to_old_[new_index];
    const int old_numneigh = list->numneigh[old_index];
    int* const old_neighbors = list->firstneigh[old_index];
    auto& packed_neighbors = packing_neighbors_[new_index];
    packed_neighbors.reserve(old_numneigh);
    for (int jj = 0; jj < old_numneigh; ++jj) {
      const int old_neighbor = old_neighbors[jj] & NEIGHMASK;
      if (old_neighbor < 0 || old_neighbor >= nall) {
        error->all(FLERR,
                   "invalid neighbor index while packing compact pair_style "
                   "deepmd data");
      }
      const int new_neighbor = packing_old_to_new_[old_neighbor];
      if (new_neighbor >= 0) {
        packed_neighbors.push_back(new_neighbor);
      }
    }
    packing_numneigh_[new_index] = static_cast<int>(packed_neighbors.size());
  }

  packing_firstneigh_.resize(packing_nlocal_);
  for (int ii = 0; ii < packing_nlocal_; ++ii) {
    packing_firstneigh_[ii] = packing_neighbors_[ii].data();
  }

  packing_mapping_.clear();
  if (atom->map_style != Atom::MAP_NONE) {
    packing_mapping_.assign(packing_new_to_old_.size(), -1);
    for (int new_index = 0;
         new_index < static_cast<int>(packing_new_to_old_.size());
         ++new_index) {
      const int old_index = packing_new_to_old_[new_index];
      const int old_owner = atom->map(atom->tag[old_index]);
      if (old_owner >= 0 && old_owner < nall) {
        packing_mapping_[new_index] = packing_old_to_new_[old_owner];
      }
    }
  }
  packing_valid_ = true;
}

void CompactEvaluation::pack_inputs(
    const std::vector<int>& full_types,
    double dist_unit_cvt_factor,
    std::vector<int>& packed_types,
    std::vector<double>& packed_coordinates) const {
  const int packed_nall = static_cast<int>(packing_new_to_old_.size());
  packed_types.resize(packed_nall);
  packed_coordinates.resize(3 * packed_nall);
  for (int new_index = 0; new_index < packed_nall; ++new_index) {
    const int old_index = packing_new_to_old_[new_index];
    packed_types[new_index] = full_types[old_index];
    for (int dd = 0; dd < 3; ++dd) {
      packed_coordinates[3 * new_index + dd] =
          (atom->x[old_index][dd] - domain->boxlo[dd]) / dist_unit_cvt_factor;
    }
  }
}

CompactEvaluation::EvaluationPlan CompactEvaluation::prepare_evaluation(
    NeighList* list,
    const std::vector<int>& type_idx_map,
    int model_ntypes,
    double dist_unit_cvt_factor,
    bool allow_packing,
    ModelDeviation& model_deviation,
    std::vector<int>& model_types,
    std::vector<double>& coords) {
  const int nlocal = atom->nlocal;
  const int nghost = atom->nghost;
  const int nall = nlocal + nghost;

  std::vector<int> full_types(nall);
  for (int ii = 0; ii < nall; ++ii) {
    full_types[ii] = type_idx_map[atom->type[ii] - 1];
  }
  const bool selection_changed =
      apply_selection(list, type_idx_map, model_ntypes, full_types);
  const bool packed = can_use_packing(list, allow_packing);

  EvaluationPlan plan;
  plan.packed = packed;
  if (packed) {
    if (!packing_valid_ || selection_changed || neighbor->ago == 0) {
      rebuild_packing(list);
    }
    pack_inputs(full_types, dist_unit_cvt_factor, model_types, coords);
    generic_mapping_.clear();
    plan.nlocal = packing_nlocal_;
    plan.nghost = packing_nghost_;
    plan.nall = static_cast<int>(packing_new_to_old_.size());
  } else {
    model_types.swap(full_types);
    coords.resize(static_cast<size_t>(nall) * 3, 0.0);
    for (int ii = 0; ii < nall; ++ii) {
      for (int dd = 0; dd < 3; ++dd) {
        coords[3 * ii + dd] =
            (atom->x[ii][dd] - domain->boxlo[dd]) / dist_unit_cvt_factor;
      }
    }
    // Owner mapping for message-passing .pt2 models that gather ghost features
    // through the LAMMPS atom map; unused by other models.
    generic_mapping_.clear();
    if (comm->nprocs == 1 && atom->map_style != Atom::MAP_NONE) {
      generic_mapping_.assign(nall, -1);
      for (int ii = 0; ii < nall; ++ii) {
        generic_mapping_[ii] = atom->map(atom->tag[ii]);
      }
    }
    plan.nlocal = nlocal;
    plan.nghost = nghost;
    plan.nall = nall;
  }

  plan.ago = neighbor->ago;
  bool invalidate_ensemble = false;
  if (selection_changed) {
    plan.ago = 0;
    invalidate_ensemble = true;
  }

  packing_state_ = packed ? 1.0 : 0.0;
  const int representation = packed ? 1 : 0;
  if (cache_representation_ != representation) {
    // The same DeepPot instance serves packed force evaluations and generic
    // auxiliary energy evaluations. Their atom indices are incompatible even
    // when the compact membership and LAMMPS neighbor list are unchanged.
    plan.ago = 0;
    cache_representation_ = representation;
    invalidate_ensemble = true;
  }
  if (invalidate_ensemble) {
    model_deviation.start_run();
  }
  return plan;
}

void CompactEvaluation::scatter_output(std::vector<double>& values,
                                       int stride,
                                       int full_nall) const {
  const size_t packed_size = packing_new_to_old_.size() * stride;
  if (values.size() != packed_size) {
    error->all(FLERR,
               "unexpected DeepMD output size from compact packed "
               "evaluation");
  }
  std::vector<double> full_values(static_cast<size_t>(full_nall) * stride, 0.0);
  for (int new_index = 0;
       new_index < static_cast<int>(packing_new_to_old_.size()); ++new_index) {
    const int old_index = packing_new_to_old_[new_index];
    for (int dd = 0; dd < stride; ++dd) {
      full_values[stride * old_index + dd] = values[stride * new_index + dd];
    }
  }
  values.swap(full_values);
}

void CompactEvaluation::accumulate_forces(double** f,
                                          const std::vector<double>& dforce,
                                          bool is_packed,
                                          double factor,
                                          int full_nall) const {
  if (is_packed) {
    for (int new_index = 0;
         new_index < static_cast<int>(packing_new_to_old_.size());
         ++new_index) {
      const int old_index = packing_new_to_old_[new_index];
      for (int dd = 0; dd < 3; ++dd) {
        f[old_index][dd] += factor * dforce[3 * new_index + dd];
      }
    }
  } else {
    for (int ii = 0; ii < full_nall; ++ii) {
      for (int dd = 0; dd < 3; ++dd) {
        f[ii][dd] += factor * dforce[3 * ii + dd];
      }
    }
  }
}
