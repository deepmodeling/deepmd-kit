// SPDX-License-Identifier: LGPL-3.0-or-later
#include "neighbor_list.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

#include "coord.h"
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
         const Index& radius)
      : inner(inner),
        outer(outer),
        inner2(r0 > 0 ? r0 * r0 : 0),
        outer2(r1 * r1),
        radius(radius) {
    assert(r0 <= r1);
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
void visit_neighbors(const Index& center,
                     const Index& radius,
                     Visit visit,
                     const CellRange* bounds = nullptr) {
  Index begin, end;
  for (int d = 0; d < 3; ++d) {
    begin[d] = center[d] - radius[d];
    end[d] = center[d] + radius[d] + 1;
    if (bounds) {
      // A caller-supplied grid can end inside the extra roundoff layer.
      begin[d] = std::max(begin[d], bounds->begin[d]);
      end[d] = std::min(end[d], bounds->end[d]);
    }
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
    visit_neighbors(
        center, search.radius,
        [&](const Index& target) {
          const int j = index(target);
          if (j < i && local.contains(target)) {
            return;
          }
          visit_pairs<true>(search, coord, cells[i], cells[j], i == j);
        },
        &extended);
  });
}

template <bool Symmetric>
void search_periodic(const Search& search,
                     const std::vector<double>& coord,
                     const Region& region,
                     const Index& grid,
                     const Rows& centers,
                     const Rows& targets) {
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
  geometry::limit_cells(cells, atoms);
  const CellRange local(cells);
  const Search search(neighbors, nullptr, atoms, cutoff, cutoff, region,
                      {1, 1, 1});
  CellRange extended = local;
  for (int d = 0; d < 3; ++d) {
    extended.begin[d] -= search.radius[d];
    extended.end[d] += search.radius[d];
  }
  search_extended(search, coord, bin_positions, local, extended, region, cells);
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
  const Search search(inner, &outer, nloc, rc0, rc1, region,
                      search_radius(region, rc1, grid));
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
  const Search search(inner, &outer, nloc, rc0, rc1, region,
                      search_radius(region, rc1, local.end));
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
  const Search search(inner, &outer, nloc, rc0, rc1, region,
                      search_radius(region, rc1, local.end));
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

namespace {

// One binning pass determines the exact capacity before either interface
// writes its local atoms and their images in extended cell order.
struct PeriodicImages {
  const Region& region;
  const int nloc;
  const deepmd::geometry::CellGrid grid;
  const std::vector<int> cells;
  const CellRange local;
  const Rows owners;
  int count;

  PeriodicImages(const Region& region,
                 double cutoff,
                 const std::vector<double>& coord,
                 int max_cells = 0)
      : region(region),
        nloc(coord.size() / 3),
        grid(region, cutoff, max_cells),
        cells(grid.cells.begin(), grid.cells.end()),
        local(cells),
        owners(group_by_cell(coord, nloc, region, cells, local, local)) {
    std::int64_t total = 0;
    for (int i = 0; i < grid.local_count; ++i) {
      if (owners[i].empty()) {
        continue;
      }
      Index cell;
      expand_index(cell.data(), i, cells.data());
      std::int64_t copies = owners[i].size();
      for (int d = 0; d < 3; ++d) {
        const int left = (grid.halo[d] + cell[d]) / cells[d];
        const int right = (grid.halo[d] + cells[d] - 1 - cell[d]) / cells[d];
        copies *= 1 + left + right;
      }
      total += copies;
    }
    if (total > std::numeric_limits<int>::max()) {
      throw deepmd::deepmd_exception_nlist_capacity(
          "The number of periodic images exceeds the integer index range.");
    }
    count = static_cast<int>(total);
  }

  CellRange extended() const {
    CellRange range = local;
    for (int d = 0; d < 3; ++d) {
      range.begin[d] -= grid.halo[d];
      range.end[d] += grid.halo[d];
    }
    return range;
  }

  template <typename T>
  void write(T* out_c,
             int* out_t,
             int* mapping,
             const std::vector<double>& coord,
             const int* types,
             std::vector<bool>* forward = nullptr) const {
    for (int i = 0; i < nloc; ++i) {
      mapping[i] = i;
      out_t[i] = types[i];
      for (int d = 0; d < 3; ++d) {
        const auto k = std::size_t(i) * 3 + d;
        out_c[k] = coord[k];
      }
    }
    int next = nloc;
    const auto range = extended();
    visit_cells(range.begin, range.end, [&](Index cell) {
      if (local.contains(cell)) {
        return;
      }
      double image[3];
      std::array<double, 3> shift;
      for (int d = 0; d < 3; ++d) {
        const int periods = compute_pbc_shift(cell[d], cells[d]);
        image[d] = periods;
        cell[d] += periods * cells[d];
      }
      region.inter2Phys(shift.data(), image);
      const auto& atoms = owners[collapse_index(cell.data(), cells.data())];
      // The image lies at r - shift. Orient the translation before rounding
      // either endpoint, so opposite shifts select exactly one half-space.
      if (forward && shift < std::array<double, 3>{}) {
        std::fill_n(forward->begin() + (next - nloc), atoms.size(), true);
      }
      for (int owner : atoms) {
        for (int d = 0; d < 3; ++d) {
          out_c[std::size_t(next) * 3 + d] =
              coord[std::size_t(owner) * 3 + d] - shift[d];
        }
        out_t[next] = types[owner];
        mapping[next++] = owner;
      }
    });
    assert(next == count);
  }

  void write(std::vector<double>& out_c,
             std::vector<int>& out_t,
             std::vector<int>& mapping,
             const std::vector<double>& coord,
             const std::vector<int>& types,
             std::vector<bool>* forward = nullptr) const {
    out_c.resize(std::size_t(count) * 3);
    out_t.resize(count);
    mapping.resize(count);
    write(out_c.data(), out_t.data(), mapping.data(), coord, types.data(),
          forward);
  }
};

}  // namespace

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
  const PeriodicImages images(region, rc, in_c);
  ncell = images.cells;
  ngcell.assign(images.grid.halo.begin(), images.grid.halo.end());
  images.write(out_c, out_t, mapping, in_c, in_t);
}

template <typename FPTYPE>
int deepmd::copy_coord_cpu(FPTYPE* out_c,
                           int* out_t,
                           int* mapping,
                           int* nall,
                           const FPTYPE* in_c,
                           const int* in_t,
                           const int& nloc,
                           const int& mem_nall,
                           const float& rcut,
                           const Region<FPTYPE>& region) {
  std::vector<double> coord(std::size_t(nloc) * 3);
  std::copy_n(in_c, coord.size(), coord.begin());
  double box[9];
  std::copy_n(region.boxt, 9, box);
  SimulationRegion<double> lattice;
  lattice.reinitBox(box);
  const PeriodicImages images(lattice, rcut, coord);
  *nall = images.count;
  if (*nall > mem_nall) {
    return 1;
  }
  images.write(out_c, out_t, mapping, coord, in_t);
  return 0;
}

template int deepmd::copy_coord_cpu<double>(
    double* out_c,
    int* out_t,
    int* mapping,
    int* nall,
    const double* in_c,
    const int* in_t,
    const int& nloc,
    const int& mem_nall,
    const float& rcut,
    const deepmd::Region<double>& region);

template int deepmd::copy_coord_cpu<float>(float* out_c,
                                           int* out_t,
                                           int* mapping,
                                           int* nall,
                                           const float* in_c,
                                           const int* in_t,
                                           const int& nloc,
                                           const int& mem_nall,
                                           const float& rcut,
                                           const deepmd::Region<float>& region);

void deepmd::build_periodic_neighbors(Rows& neighbors,
                                      std::vector<double>& coord,
                                      std::vector<int>& types,
                                      std::vector<int>& mapping,
                                      std::vector<bool>& forward,
                                      const std::vector<double>& positions,
                                      const std::vector<int>& species,
                                      double cutoff,
                                      const SimulationRegion<double>& region) {
  const int nloc = species.size();
  // As in the host graph search, allow up to eight local cells per atom.
  // Coarsening too far increases the number of unnecessary halo images.
  const int budget =
      8 * std::clamp(nloc, 1, std::numeric_limits<int>::max() / 8);
  const PeriodicImages images(region, cutoff, positions, budget);
  forward.assign(images.count - nloc, false);
  images.write(coord, types, mapping, positions, species, &forward);
  const Search search(neighbors, nullptr, nloc, cutoff, cutoff, region,
                      images.grid.halo);
  search_extended(search, coord, coord, images.local, images.extended(), region,
                  images.cells);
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
                            const int& mem_size,
                            const float& rcut,
                            const int& nframes,
                            const int* type) {
  int largest = 0;
  nlist.inum = neighbor_row_count(nframes, nloc);
  const FPTYPE rcut2 = FPTYPE(rcut) * rcut;
  std::vector<int> jlist;
  jlist.reserve(mem_size);
  for (int ii = 0; ii < nlist.inum; ++ii) {
    const int atom_idx = ii % nloc;
    const int frame_idx = ii / nloc;
    const std::size_t frame_offset = std::size_t(frame_idx) * nall;
    nlist.ilist[ii] = atom_idx;
    if (atom_idx >= nall || (type && type[frame_offset + atom_idx] < 0)) {
      nlist.numneigh[ii] = 0;
      continue;
    }
    jlist.clear();
    for (int jj = 0; jj < nall; ++jj) {
      if (jj == atom_idx || (type && type[frame_offset + jj] < 0)) {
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
    const int count = jlist.size();
    if (count > mem_size) {
      *max_list_size = count;
      return 1;
    }
    nlist.numneigh[ii] = count;
    largest = std::max(largest, count);
    if (count) {
      std::copy(jlist.begin(), jlist.end(), nlist.firstneigh[ii]);
    }
  }
  *max_list_size = largest;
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
