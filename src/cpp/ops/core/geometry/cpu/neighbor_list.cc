// SPDX-License-Identifier: LGPL-3.0-or-later
#include "neighbor_list.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>

#include "geometry/cell_grid.h"
#include "geometry/neighbors.h"

namespace {

using deepmd::geometry::collapse_index;
using deepmd::geometry::compute_pbc_shift;
using deepmd::geometry::expand_index;
using deepmd::geometry::search_radius;
using Index = std::array<int, 3>;
using Rows = std::vector<std::vector<int>>;
using Region = SimulationRegion<double>;

struct CellRange {
  Index begin, end;

  CellRange(const std::vector<int>& start, const std::vector<int>& stop) {
    std::copy_n(start.begin(), 3, begin.begin());
    std::copy_n(stop.begin(), 3, end.begin());
  }

  explicit CellRange(const std::vector<int>& cells) : begin{} {
    std::copy_n(cells.begin(), 3, end.begin());
  }

  Index extent() const {
    return {end[0] - begin[0], end[1] - begin[1], end[2] - begin[2]};
  }

  bool contains(const Index& cell) const {
    for (int d = 0; d < 3; ++d) {
      if (cell[d] < begin[d] || cell[d] >= end[d]) {
        return false;
      }
    }
    return true;
  }
};

struct ClampedIndices {
  int count = 0;
  int atom, axis, index;

  void record(int i, int d, int value) {
    if (count++ == 0) {
      atom = i;
      axis = d;
      index = value;
    }
  }

  void report(const char* kind, const CellRange& bounds) const {
    if (count) {
      std::cerr << "Clamped " << count << ' ' << kind << " cell indices. Atom "
                << atom << " on axis " << axis << " had index " << index
                << " outside [" << bounds.begin[axis] << ", "
                << bounds.end[axis] << ").\n";
    }
  }
};

Rows group_by_cell(const std::vector<double>& coord,
                   int nloc,
                   const Region& region,
                   const std::vector<int>& grid,
                   const CellRange& local,
                   const CellRange& extended,
                   const std::vector<int>* selection = nullptr) {
  const Index size = extended.extent();
  const int count = size[0] * size[1] * size[2];
  const int atoms = selection ? selection->size() : coord.size() / 3;
  Rows cells(count);
  if (count == 0) {
    return cells;
  }
  ClampedIndices owners, images;
  for (int k = 0; k < atoms; ++k) {
    const int i = selection ? (*selection)[k] : k;
    const bool image = i >= nloc;
    const auto& bounds = image ? extended : local;
    double fractional[3];
    region.phys2Inter(fractional, coord.data() + std::size_t(i) * 3);
    Index index;
    for (int d = 0; d < 3; ++d) {
      const int cell = static_cast<int>(std::floor(fractional[d] * grid[d]));
      const int bounded =
          std::max(bounds.begin[d], std::min(cell, bounds.end[d] - 1));
      if (bounded != cell) {
        // Rounding a translated atom onto the lower face can place it one
        // cell below the extended grid.
        const double lower = static_cast<double>(bounds.begin[d]) / grid[d];
        const double tol =
            std::abs(lower) * std::numeric_limits<double>::epsilon() * 5.;
        if (!image || cell >= bounds.end[d] ||
            std::abs(fractional[d] - lower) > tol) {
          (image ? images : owners).record(i, d, cell);
        }
      }
      index[d] = bounded - extended.begin[d];
    }
    cells[collapse_index(index.data(), size.data())].push_back(i);
  }
  owners.report("local", local);
  images.report("image", extended);
  return cells;
}

void prepare_rows(Rows& rows, int nloc, double density, double volume) {
  rows.resize(nloc);
  const int estimate = 4. / 3. * 3.14 * volume * density * 1.5 + 20;
  for (auto& row : rows) {
    row.clear();
    row.reserve(estimate);
  }
}

struct Search {
  Rows& inner;
  Rows* outer;
  double inner2;
  double outer2;
  Index radius;

  Search(Rows& inner,
         Rows* outer,
         int nloc,
         double r0,
         double r1,
         const Region& region,
         const Index& grid)
      : inner(inner),
        outer(outer),
        inner2(r0 > 0 ? r0 * r0 : 0),
        outer2(r1 * r1) {
    assert(r0 <= r1);
    double heights[3];
    region.toFaceDistance(heights);
    for (int d = 0; d < 3; ++d) {
      radius[d] = search_radius(r1, heights[d] / grid[d]);
    }
    const double density = nloc / region.getVolume();
    const double inner_volume = r0 * inner2;
    prepare_rows(inner, nloc, density, inner_volume);
    if (outer) {
      prepare_rows(*outer, nloc, density, r1 * outer2 - inner_volume);
    }
  }

  template <bool Symmetric>
  void add(int i, int j, double r2) const {
    Rows* rows = r2 < inner2 ? &inner : (r2 < outer2 ? outer : nullptr);
    if (!rows) {
      return;
    }
    if (static_cast<std::size_t>(i) < rows->size()) {
      (*rows)[i].push_back(j);
    }
    if (Symmetric && static_cast<std::size_t>(j) < rows->size()) {
      (*rows)[j].push_back(i);
    }
  }
};

template <class Visit>
void visit_cells(const Index& begin, const Index& end, Visit visit) {
  Index cell;
  for (cell[0] = begin[0]; cell[0] < end[0]; ++cell[0]) {
    for (cell[1] = begin[1]; cell[1] < end[1]; ++cell[1]) {
      for (cell[2] = begin[2]; cell[2] < end[2]; ++cell[2]) {
        visit(cell);
      }
    }
  }
}

template <class Visit>
void visit_neighbors(const Index& center, const Index& radius, Visit visit) {
  Index begin, end;
  for (int d = 0; d < 3; ++d) {
    begin[d] = center[d] - radius[d];
    end[d] = center[d] + radius[d] + 1;
  }
  visit_cells(begin, end, visit);
}

struct Translation {
  const Index& shift;
  const double* box;

  void apply(double* diff) const {
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < 3; ++k) {
        diff[d] += shift[k] * box[3 * k + d];
      }
    }
  }
};

template <bool Symmetric>
void visit_pairs(const Search& search,
                 const std::vector<double>& coord,
                 const std::vector<int>& centers,
                 const std::vector<int>& targets,
                 bool same_cell,
                 const Translation* translation = nullptr) {
  for (int i : centers) {
    for (int j : targets) {
      if (same_cell && (Symmetric ? j <= i : j == i)) {
        continue;
      }
      double diff[3];
      for (int d = 0; d < 3; ++d) {
        diff[d] = coord[std::size_t(i) * 3 + d] - coord[std::size_t(j) * 3 + d];
      }
      if (translation) {
        translation->apply(diff);
      }
      search.add<Symmetric>(i, j, deepmd::dot3(diff, diff));
    }
  }
}

void search_extended(const Search& search,
                     const std::vector<double>& coord,
                     const std::vector<double>& bin_positions,
                     const CellRange& local,
                     const CellRange& extended,
                     const Region& region,
                     const std::vector<int>& grid) {
  const Index size = extended.extent();
  for (int d = 0; d < 3; ++d) {
    assert(local.begin[d] - search.radius[d] >= extended.begin[d]);
    assert(local.end[d] + search.radius[d] <= extended.end[d]);
  }
  const Rows cells = group_by_cell(bin_positions, search.inner.size(), region,
                                   grid, local, extended);
  // Shift absolute cell indices by extended.begin before flattening into
  // the extended grid. Each local pair is emitted in both directions once.
  const auto index = [&](Index cell) {
    for (int d = 0; d < 3; ++d) {
      cell[d] -= extended.begin[d];
    }
    return collapse_index(cell.data(), size.data());
  };
  visit_cells(local.begin, local.end, [&](const Index& center) {
    const int i = index(center);
    if (cells[i].empty()) {
      return;
    }
    visit_neighbors(center, search.radius, [&](const Index& target) {
      const int j = index(target);
      if (j < i && local.contains(target)) {
        return;
      }
      visit_pairs<true>(search, coord, cells[i], cells[j], i == j);
    });
  });
}

template <bool Symmetric>
void search_periodic(const Search& search,
                     const std::vector<double>& coord,
                     const Region& region,
                     const Index& grid,
                     const Rows& centers,
                     const Rows& targets) {
  for (int d = 0; d < 3; ++d) {
    assert(search.radius[d] <= grid[d] / 2);
  }
  const int count = centers.size();
  // Directed rows belong to one center cell. A symmetric traversal also
  // writes target rows and therefore visits the center cells serially.
#pragma omp parallel for if (!Symmetric)
  for (int i = 0; i < count; ++i) {
    Index center;
    expand_index(center.data(), i, grid.data());
    visit_neighbors(center, search.radius, [&](const Index& target) {
      Index shift, wrapped;
      for (int d = 0; d < 3; ++d) {
        shift[d] = compute_pbc_shift(target[d], grid[d]);
        wrapped[d] = target[d] + shift[d] * grid[d];
      }
      const int j = collapse_index(wrapped.data(), grid.data());
      if (Symmetric && j < i) {
        return;
      }
      const Translation translation{shift, region.getBoxTensor()};
      visit_pairs<Symmetric>(search, coord, centers[i], targets[j], i == j,
                             &translation);
    });
  }
}

}  // namespace

void deepmd::build_open_neighbors(Rows& neighbors,
                                  const std::vector<double>& coord,
                                  double cutoff) {
  const int atoms = coord.size() / 3;
  if (!atoms) {
    neighbors.clear();
    return;
  }
  // Translation rounds each endpoint independently. Bin the shifted
  // positions but evaluate the cutoff on the original displacements.
  std::vector<double> bin_positions(coord.size());
  double box[9]{};
  for (int d = 0; d < 3; ++d) {
    double low = coord[d], high = low;
    for (std::size_t i = d; i < coord.size(); i += 3) {
      low = std::min(low, coord[i]);
      high = std::max(high, coord[i]);
    }
    box[4 * d] = high - low + 2 * cutoff;
    for (std::size_t i = d; i < coord.size(); i += 3) {
      bin_positions[i] = coord[i] - low + cutoff;
    }
  }
  SimulationRegion<double> region;
  region.reinitBox(box);
  // The box is an indexing aid. Coarsen its longest axes until storage
  // scales with the atom count, independently of any vacuum between sites.
  std::vector<int> cells(3);
  for (int d = 0; d < 3; ++d) {
    const double length = box[4 * d];
    const double width =
        cutoff + 16 * std::numeric_limits<double>::epsilon() * length;
    cells[d] =
        std::max(1, static_cast<int>(std::min<double>(atoms, length / width)));
  }
  while (cells[0] > atoms / cells[1] / cells[2]) {
    auto& longest = *std::max_element(cells.begin(), cells.end());
    longest = 1 + (longest - 1) / 2;
  }
  const CellRange local(cells);
  const Search search(neighbors, nullptr, atoms, cutoff, cutoff, region,
                      local.end);
  CellRange extended = local;
  for (int d = 0; d < 3; ++d) {
    extended.begin[d] -= search.radius[d];
    extended.end[d] += search.radius[d];
  }
  search_extended(search, coord, bin_positions, local, extended, region, cells);
}

void deepmd::build_image_neighbors(Rows& neighbors,
                                   const std::vector<double>& coord,
                                   int nloc,
                                   double cutoff,
                                   const SimulationRegion<double>& region,
                                   const std::vector<int>& cells,
                                   const std::vector<int>& ghosts) {
  const CellRange local(cells);
  CellRange extended = local;
  for (int d = 0; d < 3; ++d) {
    extended.begin[d] -= ghosts[d];
    extended.end[d] += ghosts[d];
  }
  Search search(neighbors, nullptr, nloc, cutoff, cutoff, region, local.end);
  // The halo depth includes endpoint rounding in fractional coordinates.
  std::copy_n(ghosts.begin(), 3, search.radius.begin());
  search_extended(search, coord, coord, local, extended, region, cells);
}

void build_nlist(Rows& inner,
                 Rows& outer,
                 const std::vector<double>& coord,
                 const int& nloc,
                 const double& rc0,
                 const double& rc1,
                 const std::vector<int>& nat_stt,
                 const std::vector<int>& nat_end,
                 const std::vector<int>& ext_stt,
                 const std::vector<int>& ext_end,
                 const Region& region,
                 const std::vector<int>& global_grid) {
  const CellRange local(nat_stt, nat_end);
  const CellRange extended(ext_stt, ext_end);
  const Index grid = {global_grid[0], global_grid[1], global_grid[2]};
  const Search search(inner, &outer, nloc, rc0, rc1, region, grid);
  search_extended(search, coord, coord, local, extended, region, global_grid);
}

void build_nlist(Rows& inner,
                 Rows& outer,
                 const std::vector<double>& coord,
                 const double& rc0,
                 const double& rc1,
                 const std::vector<int>& grid,
                 const Region& region) {
  const int nloc = coord.size() / 3;
  const CellRange local(grid);
  const Search search(inner, &outer, nloc, rc0, rc1, region, local.end);
  const Rows cells = group_by_cell(coord, nloc, region, grid, local, local);
#ifdef HALF_NEIGHBOR_LIST
  constexpr bool symmetric = true;
#else
  constexpr bool symmetric = false;
#endif
  search_periodic<symmetric>(search, coord, region, local.end, cells, cells);
}

void build_nlist(Rows& inner,
                 Rows& outer,
                 const std::vector<double>& coord,
                 const std::vector<int>& sel0,
                 const std::vector<int>& sel1,
                 const double& rc0,
                 const double& rc1,
                 const std::vector<int>& grid,
                 const Region& region) {
  const int nloc = coord.size() / 3;
  const CellRange local(grid);
  const Search search(inner, &outer, nloc, rc0, rc1, region, local.end);
  const Rows centers =
      group_by_cell(coord, nloc, region, grid, local, local, &sel0);
  const Rows targets =
      group_by_cell(coord, nloc, region, grid, local, local, &sel1);
  search_periodic<false>(search, coord, region, local.end, centers, targets);
}

void build_nlist(std::vector<std::vector<int>>& nlist0,
                 std::vector<std::vector<int>>& nlist1,
                 const std::vector<double>& posi3,
                 const double& rc0_,
                 const double& rc1_,
                 const SimulationRegion<double>* region) {
  double rc0(rc0_);
  double rc1(rc1_);
  assert(rc0 <= rc1);
  double rc02 = rc0 * rc0;
  // negative rc0 means not applying rc0
  if (rc0 < 0) {
    rc02 = 0;
  }
  double rc12 = rc1 * rc1;

  const std::size_t natoms = posi3.size() / 3;
  nlist0.clear();
  nlist1.clear();
  nlist0.resize(natoms);
  nlist1.resize(natoms);
  for (std::size_t ii = 0; ii < natoms; ++ii) {
    nlist0[ii].reserve(60);
    nlist1[ii].reserve(60);
  }
  for (std::size_t ii = 0; ii < natoms; ++ii) {
    for (std::size_t jj = ii + 1; jj < natoms; ++jj) {
      double diff[3];
      if (region != NULL) {
        region->diffNearestNeighbor(posi3[jj * 3 + 0], posi3[jj * 3 + 1],
                                    posi3[jj * 3 + 2], posi3[ii * 3 + 0],
                                    posi3[ii * 3 + 1], posi3[ii * 3 + 2],
                                    diff[0], diff[1], diff[2]);
      } else {
        diff[0] = posi3[jj * 3 + 0] - posi3[ii * 3 + 0];
        diff[1] = posi3[jj * 3 + 1] - posi3[ii * 3 + 1];
        diff[2] = posi3[jj * 3 + 2] - posi3[ii * 3 + 2];
      }
      double r2 = deepmd::dot3(diff, diff);
      if (r2 < rc02) {
        nlist0[ii].push_back(jj);
        nlist0[jj].push_back(ii);
      } else if (r2 < rc12) {
        nlist1[ii].push_back(jj);
        nlist1[jj].push_back(ii);
      }
    }
  }
}

void copy_coord(std::vector<double>& out_c,
                std::vector<int>& out_t,
                std::vector<int>& mapping,
                std::vector<int>& ncell,
                std::vector<int>& ngcell,
                const std::vector<double>& in_c,
                const std::vector<int>& in_t,
                const double& rc,
                const SimulationRegion<double>& region) {
  assert(in_c.size() == 3 * in_t.size());
  const int nloc = in_t.size();

  const deepmd::geometry::CellGrid grid(region, rc);
  ncell.assign(grid.cells.begin(), grid.cells.end());
  ngcell.assign(grid.halo.begin(), grid.halo.end());
  const CellRange local(ncell);
  const Rows cells = group_by_cell(in_c, nloc, region, ncell, local, local);
  // Count copies of each occupied cell on both sides of every face before
  // allocating coordinates. The extended atom index must fit the list ABI.
  std::int64_t total = 0;
  for (int i = 0; i < grid.local_count; ++i) {
    if (cells[i].empty()) {
      continue;
    }
    Index cell;
    expand_index(cell.data(), i, ncell.data());
    std::int64_t copies = cells[i].size();
    for (int d = 0; d < 3; ++d) {
      const int left = (ngcell[d] + cell[d]) / ncell[d];
      const int right = (ngcell[d] + ncell[d] - 1 - cell[d]) / ncell[d];
      copies *= 1 + left + right;
    }
    total += copies;
  }
  if (total > std::numeric_limits<int>::max()) {
    throw deepmd::deepmd_exception_nlist_capacity(
        "The number of periodic images exceeds the integer index range.");
  }
  out_c.reserve(total * 3);
  out_t.reserve(total);
  mapping.reserve(total);
  // Preserve the original order and map each subsequent image to its owner.
  out_c = in_c;
  out_t = in_t;
  mapping.resize(nloc);
  std::iota(mapping.begin(), mapping.end(), 0);

  CellRange extended = local;
  for (int d = 0; d < 3; ++d) {
    extended.begin[d] -= grid.halo[d];
    extended.end[d] += grid.halo[d];
  }
  visit_cells(extended.begin, extended.end, [&](Index cell) {
    if (local.contains(cell)) {
      return;
    }
    double image[3], shift[3];
    for (int d = 0; d < 3; ++d) {
      const int periods = compute_pbc_shift(cell[d], ncell[d]);
      image[d] = periods;
      cell[d] += periods * ncell[d];
    }
    region.inter2Phys(shift, image);
    for (int owner : cells[collapse_index(cell.data(), ncell.data())]) {
      for (int d = 0; d < 3; ++d) {
        out_c.push_back(in_c[std::size_t(owner) * 3 + d] - shift[d]);
      }
      out_t.push_back(in_t[owner]);
      mapping.push_back(owner);
    }
  });
}

using namespace deepmd;

void deepmd::convert_nlist(InputNlist& to_nlist,
                           std::vector<std::vector<int>>& from_nlist) {
  to_nlist.inum = from_nlist.size();
  for (int ii = 0; ii < to_nlist.inum; ++ii) {
    to_nlist.ilist[ii] = ii;
    to_nlist.numneigh[ii] = from_nlist[ii].size();
    to_nlist.firstneigh[ii] = from_nlist[ii].data();
  }
}

int deepmd::max_numneigh(const InputNlist& nlist) {
  int max_num = 0;
  for (int ii = 0; ii < nlist.inum; ++ii) {
    if (nlist.numneigh[ii] > max_num) {
      max_num = nlist.numneigh[ii];
    }
  }
  return max_num;
}

template <typename FPTYPE>
int deepmd::build_nlist_cpu(InputNlist& nlist,
                            int* max_list_size,
                            const FPTYPE* c_cpy,
                            const int& nloc,
                            const int& nall,
                            const int& mem_size_,
                            const float& rcut,
                            const int& nframes,
                            const int* type) {
  const int mem_size = mem_size_;
  *max_list_size = 0;
  nlist.inum = neighbor_row_count(nframes, nloc);
  const FPTYPE rcut2 = FPTYPE(rcut) * rcut;
  std::vector<int> jlist;
  jlist.reserve(mem_size);
  for (int ii = 0; ii < nlist.inum; ++ii) {
    const int atom_idx = ii % nloc;
    const int frame_idx = ii / nloc;
    const std::size_t frame_offset = std::size_t(frame_idx) * nall;
    nlist.ilist[ii] = atom_idx;
    jlist.clear();
    for (int jj = 0; jj < nall; ++jj) {
      if (jj == atom_idx) {
        continue;
      }
      if (type != nullptr &&
          (type[frame_offset + atom_idx] < 0 || type[frame_offset + jj] < 0)) {
        continue;
      }
      FPTYPE diff[3];
      for (int dd = 0; dd < 3; ++dd) {
        diff[dd] = c_cpy[(frame_offset + atom_idx) * 3 + dd] -
                   c_cpy[(frame_offset + jj) * 3 + dd];
      }
      FPTYPE diff2 = deepmd::dot3(diff, diff);
      if (diff2 < rcut2) {
        jlist.push_back(jj);
      }
    }
    if (jlist.size() > static_cast<std::size_t>(mem_size)) {
      *max_list_size = jlist.size();
      return 1;
    } else {
      int list_size = jlist.size();
      nlist.numneigh[ii] = list_size;
      if (list_size > *max_list_size) {
        *max_list_size = list_size;
      }
      std::copy(jlist.begin(), jlist.end(), nlist.firstneigh[ii]);
    }
  }
  return 0;
}

void deepmd::use_nei_info_cpu(int* nlist,
                              int* ntype,
                              bool* nmask,
                              const int* type,
                              const int* nlist_map,
                              const int nloc,
                              const int nnei,
                              const int ntypes,
                              const bool b_nlist_map) {
  const int* mapping = b_nlist_map ? nlist_map : nullptr;
  for (std::size_t slot = 0; slot < std::size_t(nloc) * nnei; ++slot) {
    int neighbor = nlist[slot];
    nmask[slot] = neighbor >= 0;
    if (neighbor < 0) {
      ntype[slot] = ntypes;
      continue;
    }
    if (mapping) {
      neighbor = mapping[neighbor];
      nlist[slot] = neighbor;
    }
    ntype[slot] = type[neighbor];
  }
}

template int deepmd::build_nlist_cpu<double>(InputNlist& nlist,
                                             int* max_list_size,
                                             const double* c_cpy,
                                             const int& nloc,
                                             const int& nall,
                                             const int& mem_size,
                                             const float& rcut,
                                             const int& nframes,
                                             const int* type);

template int deepmd::build_nlist_cpu<float>(InputNlist& nlist,
                                            int* max_list_size,
                                            const float* c_cpy,
                                            const int& nloc,
                                            const int& nall,
                                            const int& mem_size,
                                            const float& rcut,
                                            const int& nframes,
                                            const int* type);
