// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <Kokkos_Sort.hpp>

#include "compact_canonical_graph_kokkos.h"
#include "domain.h"
#include "force_fields_kokkos.h"

namespace LAMMPS_NS {

// A slab owns a contiguous range of spatially sorted centers. Distances
// in the neighbor graph determine its replicas, including across periodic
// faces. A seed reads one hop before the first message, so B interactions
// require B + 1 hops and only the outermost ring has no destination row.
template <class DeviceType>
class CanonicalSlabsKokkos : protected Pointers {
 public:
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;
  using List = NeighListKokkos<DeviceType>;
  using Indices = typename ArrayTypes<DeviceType>::t_int_1d;
  using Policy = Kokkos::RangePolicy<DeviceType>;
  using Keys = Kokkos::View<std::uint64_t*, DeviceType>;

  CanonicalSlabsKokkos(LAMMPS* lmp, DP_CanonicalSlab profile)
      : Pointers(lmp), graph(lmp), profile(profile) {}

  struct Piece {
    Indices atoms;
    int roots, centers;
  };

  // The physical CSR survives between domains, whereas the model and
  // sender map occupy only the active domain's rows. A later CSR growth
  // must also fit alongside the largest earlier working set on replay.
  struct Footprint {
    // The packed sender interval belongs to the active model workspace.
    static constexpr std::int64_t sender = sizeof(std::int64_t);
    static constexpr std::int64_t index = sizeof(int);
    std::int64_t edges = 0, workspace = 0, mapping = 0;

    // A measured CSR can grow to the candidate bound before the list
    // changes. Express the larger of the current and retained workspace
    // shortfalls in node rows, without multiplying an untrusted row size.
    std::int64_t shortfall(const DP_CanonicalSlab& profile,
                           std::int64_t available,
                           int nodes,
                           std::int64_t extent,
                           std::int64_t mapped = 0) const {
      if (extent > INT32_MAX || available < profile.fixed_bytes) {
        return nodes;
      }
      const auto csr =
          std::max(edges, extent) * Graph::edge_storage_bytes(true);
      const auto space =
          available - profile.fixed_bytes - mapping - mapped * index - csr;
      if (space < extent * sender) {
        return nodes;
      }
      const auto slots = (space - extent * sender) / profile.node_bytes;
      const auto prior = workspace > space
                             ? 1 + (workspace - space - 1) / profile.node_bytes
                             : 0;
      return std::max(prior, nodes - slots);
    }

    void append(const DP_CanonicalSlab& profile,
                int nodes,
                std::int64_t extent) {
      edges = std::max(edges, extent);
      workspace =
          std::max(workspace, nodes * profile.node_bytes + extent * sender);
      mapping += nodes * index;
    }
  };

  // A previous allocation is reusable. Query free memory on initial
  // admission and on a replica rebuild, never on an ordinary replay.
  std::int64_t memory_limit() const {
#if defined(KOKKOS_ENABLE_CUDA)
    size_t free, total;
    const auto status = cudaMemGetInfo(&free, &total);
    if (status != cudaSuccess) {
      error->one(FLERR, "Failed to query canonical graph memory: {}",
                 cudaGetErrorString(status));
    }
    // The plan budgets the retained CSR separately. Credit its reusable
    // storage here so a rebuild cannot charge the same allocation twice.
    free += compact_view_bytes(graph.d_source) +
            compact_view_bytes(graph.d_edge_vec) +
            compact_view_bytes(graph.d_source_order);
    // Reserve 10% for allocation overhead and up to another 10% for
    // transient workspace, capped at 32 L2-sized panels. Both margins
    // are estimates independent of the graph and output element widths.
    const auto l2 = Kokkos::Cuda().cuda_device_prop().l2CacheSize;
    const size_t panels = std::min(free / 10, 32 * std::size_t(l2));
    return static_cast<std::int64_t>(free / 10 * 9 - panels);
#else
    return 0;
#endif
  }

  // Measure host-managed device views that already exist before model
  // evaluation and are not budgeted separately in prepare_plan.
  std::int64_t host_view_bytes(const List& list) const {
    return static_cast<std::int64_t>(
        compact_view_bytes(list.d_neighbors) +
        compact_view_bytes(list.d_numneigh) + compact_view_bytes(list.d_ilist) +
        compact_view_bytes(atomKK->k_x.template view<DeviceType>()) +
        compact_view_bytes(atomKK->k_f.template view<DeviceType>()) +
        compact_view_bytes(atomKK->k_type.template view<DeviceType>()) +
        compact_view_bytes(atomKK->k_tag.template view<DeviceType>()));
  }

  // Reusable model workspaces and caching-allocator pools remain reserved
  // across neighbor rebuilds. Keep the initial pre-model budget as the
  // reusable ceiling and deduct only growth in LAMMPS-owned device views.
  std::int64_t effective_budget(const List& list) const {
    const auto growth =
        std::max<std::int64_t>(0, host_view_bytes(list) - baseline_host_bytes);
    return budget > growth ? budget - growth : 0;
  }

  bool prepare_plan(Graph& global,
                    const List& list,
                    const std::vector<int>& type_map) {
    // A replica needs a neighbor row for every potential center. The
    // ordinary graph handles a partial list through its explicit indices.
    const int n = global.nodes.total;
    if (!n || n != global.nodes.owned || list.inum != atom->nlocal) {
      release_plan();
      return false;
    }
    if (!budget) {
      budget = memory_limit();
      baseline_host_bytes = host_view_bytes(list);
    }
    if (!global.nodes.refreshed && !pieces.empty()) {
      return true;
    }
    const auto current_budget = effective_budget(list);
    const auto extent = Graph::edge_bound(global.nodes.candidates.total);
    if (!Footprint{}.shortfall(profile, current_budget, n, extent)) {
      if (!pieces.empty()) {
        release_plan();
      }
      return false;
    }

    // The shared list inspection has completed the preceding step. Its
    // edge arrays and the last slab's borrowed views can now retire.
    global.release_edges();
    release_borrowed();
    pieces.clear();
    order = {};
    distance = {};
    // Budget the depth and center maps, a spatial sort key and an
    // allowance of three index words per node for sorting scratch.
    constexpr std::int64_t planning = 2 * sizeof(int) + sizeof(std::uint64_t);
    constexpr std::int64_t sort_scratch = 3 * sizeof(int);
    // Global outputs hold an energy, a force and a nine-component virial.
    constexpr std::int64_t outputs = (1 + 3 + 9) * sizeof(double);
    constexpr auto per_node = planning + sort_scratch + outputs;
    // Each physical slot needs an inverse map and capacity for one model
    // type. Images hold lattice indices and, at a triclinic rebuild,
    // Cartesian coordinates projected from the owner.
    constexpr std::int64_t per_slot = sizeof(int) + sizeof(std::int64_t);
    const std::int64_t per_image = sizeof(ModelPeriodicImage) +
                                   (domain->triclinic ? 3 * sizeof(double) : 0);
    const auto available = current_budget - n * per_node -
                           (atom->nlocal + atom->nghost) * per_slot -
                           atom->nghost * per_image;
    if (available <= profile.fixed_bytes) {
      error->one(FLERR,
                 "The GPU memory budget after reserving atom buffers is {} "
                 "bytes. It must exceed the fixed workspace size of {} bytes.",
                 available, profile.fixed_bytes);
    }
    selected.longest = global.nodes.candidates.longest;
    prepare(global, type_map);
    plan(global, list, available);
    return true;
  }

  // Resolve all subdivisions before evaluating the first root. Only the
  // ordered physical atom indices and two prefix lengths survive a rebuild.
  // No edge array or per-slab inverse map is retained.
  void plan(const Graph& global, const List& list, std::int64_t available) {
    std::vector<Piece> planned;
    const int n = global.nodes.total;
    const auto rows = (available - profile.fixed_bytes) / profile.node_bytes;
    std::int64_t parts = 1 + (n - 1) / std::max<std::int64_t>(1, rows);
    // Allow one interpolation per bit of the node count. Subsequent
    // retries double the partition count even on highly uneven graphs.
    int probes = n;
    const Footprint retained{
        static_cast<std::int64_t>(graph.d_source.extent(0))};
    auto peak = retained;
    for (int first = 0; first < n;) {
      // Balanced intervals differ by at most one root. Reserve the
      // remaining root maps before committing this closure's replicas.
      const int count = n / parts + (int(planned.size()) < n % parts);
      const auto extent = Graph::edge_bound(select(global, list, first, count));
      const auto mapped = std::int64_t(selected.nodes) + n - first - count;
      const auto missing =
          peak.shortfall(profile, available, selected.nodes, extent, mapped);
      if (missing) {
        if (parts == n) {
          if (extent > INT32_MAX) {
            error->one(FLERR,
                       "The partition requires {} edge slots. The compact "
                       "graph supports at most {}.",
                       extent, INT32_MAX);
          }
          error->one(FLERR,
                     "The {}-hop neighborhoods and their atom maps exceed "
                     "the {}-byte GPU budget even with one center per "
                     "partition.",
                     profile.hops, available);
        }
        // Keep the measured halo in the width estimate. Fewer roots
        // may also reduce the candidate extent, so try the wider of the
        // adjacent balanced widths and verify every closure again.
        const auto target =
            std::max<std::int64_t>(count - count / 2, count - missing);
        parts = probes ? std::max(parts + 1, n / target)
                       : std::min<std::int64_t>(n, 2 * parts);
        probes /= 2;
        first = 0;
        planned.clear();
        peak = retained;
        continue;
      }
      peak.append(profile, selected.nodes, extent);
      Indices atoms(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                       "compact_canonical:slab_atoms"),
                    selected.nodes);
      Kokkos::deep_copy(graph.step_space(), atoms,
                        Kokkos::subview(selected.model2loc,
                                        Kokkos::make_pair(0, selected.nodes)));
      planned.push_back({atoms, count, selected.centers});
      first += count;
    }
    selected.model2loc = {};
    order = {};
    distance = {};
    // A failed allocation or an infeasible closure must never leave a
    // partially covered frame available for a subsequent evaluation.
    pieces.swap(planned);
  }

  using Values = Kokkos::View<double*, DeviceType>;
  using Tensor = Kokkos::View<double[9], DeviceType>;

  // Every model node appears at most once in one slab. The stream adds
  // different slabs in a fixed order, including all non-root derivatives.
  template <typename T>
  void accumulate_force(const T* force) {
    const auto atoms = selected.model2loc;
    const auto mapped = full_index;
    const auto out = forces;
    Kokkos::parallel_for(
        "compact_canonical:slab_force",
        Policy(graph.step_space(), 0, selected.nodes), KOKKOS_LAMBDA(int i) {
          const std::int64_t m = mapped(atoms(i));
          for (int d = 0; d < 3; ++d) {
            out(3 * m + d) +=
                static_cast<double>(force[3 * std::int64_t(i) + d]);
          }
        });
  }

  void accumulate(int roots,
                  const Values& energy,
                  const Tensor& virial,
                  const Values& atomic,
                  bool global,
                  bool per_atom) {
    const auto atoms = selected.model2loc;
    const auto mapped = full_index;
    const auto e = local_energy;
    const auto v = local_virial;
    const auto av = local_atomic;
    Kokkos::parallel_for(
        "compact_canonical:slab_tally",
        Policy(graph.step_space(), 0, selected.nodes), KOKKOS_LAMBDA(int i) {
          const std::int64_t m = mapped(atoms(i));
          if (i < roots) {
            energy(m) = e(i);
          }
          if (per_atom) {
            for (int d = 0; d < 9; ++d) {
              atomic(9 * m + d) += av(9 * std::int64_t(i) + d);
            }
          }
          if (global && !i) {
            for (int d = 0; d < 9; ++d) {
              virial(d) += v(d);
            }
          }
        });
  }

  template <typename Model>
  void evaluate(Graph& full,
                const List& list,
                double cutoff,
                double conversion,
                Model& model,
                void* stream,
                Values force,
                const Values& energy,
                const Tensor& virial,
                const Values& atomic,
                bool global,
                bool per_atom) {
    if (pieces.empty()) {
      error->one(FLERR,
                 "No complete canonical slab plan for the current model");
    }
    full_index = full.nodes.d_loc2model;
    forces = force;
    const auto space = graph.step_space();
    Kokkos::deep_copy(space, forces, 0.);
    if (global) {
      Kokkos::deep_copy(space, virial, 0.);
    }
    if (per_atom) {
      Kokkos::deep_copy(space, atomic, 0.);
    }
    if (global && !local_virial.is_allocated()) {
      local_virial = Tensor("compact_canonical:slab_virial");
    }
    DP_CanonicalStep step{};
    step.context = this;
    step.bind_stream = [](void* context, void* stream) {
      static_cast<CanonicalSlabsKokkos*>(context)->graph.bind_stream(stream);
    };
    step.consume = [](void* context, const DP_DeviceField* fields, int count) {
      auto* slabs = static_cast<CanonicalSlabsKokkos*>(context);
      consume_force_fields<false>(slabs->error, fields, count,
                                  [slabs](const auto* force, const auto*) {
                                    slabs->accumulate_force(force);
                                  });
    };
    std::vector<std::int64_t> layout;
    const DP_HaloExchange replicas{};
    for (const auto& piece : pieces) {
      build(piece, full, list, cutoff, conversion);
      if (local_energy.extent(0) < std::size_t(piece.roots)) {
        local_energy = Values("compact_canonical:slab_energy", piece.roots);
      }
      const auto entries = 9 * std::size_t(selected.nodes);
      if (per_atom && local_atomic.extent(0) < entries) {
        local_atomic = Values("compact_canonical:slab_atomic", entries);
      }
      layout.clear();
      Graph::append(layout, selected.model2loc.data());
      Graph::append(layout, full_index.data());
      Graph::append(layout, forces.data());
      graph.prepare_step(step, layout);
      model.compute_canonical_graph_gpu(
          local_energy.data(), nullptr, global ? local_virial.data() : nullptr,
          per_atom ? local_atomic.data() : nullptr, graph.d_model_type.data(),
          graph.d_source.data(), DP_CANONICAL_INDEX32, graph.d_edge_vec.data(),
          graph.d_destination_row_ptr.data(), graph.d_source_row_ptr.data(),
          graph.d_source_order.data(), nullptr, nullptr, &replicas, nullptr,
          piece.roots, selected.nodes, graph.edge_storage, stream, &step);
      accumulate(piece.roots, energy, virial, atomic, global, per_atom);
    }
  }

  // Rank along the reciprocal normal with the largest face spacing. A
  // unique node suffix makes the order independent of the sorting backend.
  void prepare(const Graph& global, const std::vector<int>& type_map) {
    const int n = global.nodes.total, all = atom->nlocal + atom->nghost;
    graph.setup(type_map, false);
    order = Keys("compact_canonical:spatial_order", n);
    distance = Indices("compact_canonical:depth", n);
    selected.model2loc = Indices("compact_canonical:centers", n);
    if (static_cast<int>(selected.candidate_to_model.extent(0)) < all) {
      selected.candidate_to_model = Indices("compact_canonical:images", all);
    }
    const auto* h = domain->h_inv;
    const double normal[3][3] = {
        {h[0], h[5], h[4]}, {0, h[1], h[3]}, {0, 0, h[2]}};
    int axis = 0;
    double best = std::numeric_limits<double>::max();
    for (int a = 0; a < 3; ++a) {
      double norm = 0;
      for (double x : normal[a]) {
        norm += x * x;
      }
      if (norm < best) {
        best = norm;
        axis = a;
      }
    }
    const double xx = normal[axis][0], yy = normal[axis][1],
                 zz = normal[axis][2];
    const auto* lo = domain->boxlo;
    const double origin = xx * lo[0] + yy * lo[1] + zz * lo[2];
    const bool wrap = domain->periodicity[axis];
    atomKK->sync(ExecutionSpaceFromDevice<DeviceType>::space, X_MASK);
    const auto x = atomKK->k_x.template view<DeviceType>();
    const auto physical = global.nodes.d_model2loc;
    const auto sorted = order;
    Kokkos::parallel_for(
        "compact_canonical:slab_key", Policy(0, n), KOKKOS_LAMBDA(int m) {
          const int i = physical(m);
          double u = xx * x(i, 0) + yy * x(i, 1) + zz * x(i, 2) - origin;
          if (wrap) {
            u -= Kokkos::floor(u);
          }
          const double unit = u > 0 ? (u < 1 ? u : 1.) : 0.;
          const auto key = static_cast<std::uint32_t>(unit * UINT32_MAX);
          sorted(m) = (std::uint64_t{key} << 32) | std::uint32_t(m);
        });
    Kokkos::sort(sorted);
  }

  // Traverse the directed candidate graph, which covers all physical edges
  // until the next rebuild. A discovery in one round becomes a center only
  // in the next. An atom and its periodic images share a single graph node.
  // A complete list may enumerate centers in any order. Access counts and
  // candidate rows by physical atom index.
  std::int64_t select(const Graph& global,
                      const List& list,
                      int first,
                      int count) {
    const int n = global.nodes.total;
    if (first < 0 || count <= 0 || first > n - count) {
      error->one(FLERR, "Invalid canonical slab root range");
    }
    const auto levels = distance;
    const auto sorted = order;
    const auto physical = global.nodes.d_model2loc;
    const auto owner = global.nodes.d_candidate_to_model;
    const auto num = list.d_numneigh;
    const auto neighbors = list.d_neighbors;
    const int outer = profile.hops;
    Kokkos::parallel_for(
        "compact_canonical:slab_roots", Policy(0, n), KOKKOS_LAMBDA(int row) {
          const auto m = static_cast<std::uint32_t>(sorted(row));
          levels(m) = row >= first && row < first + count ? 0 : -1;
        });
    for (int level = 0; level < outer; ++level) {
      Kokkos::parallel_for(
          "compact_canonical:slab_expand", Policy(0, n), KOKKOS_LAMBDA(int m) {
            if (Kokkos::atomic_load(&levels(m)) != level) {
              return;
            }
            const int i = physical(m);
            for (int slot = 0; slot < num(i); ++slot) {
              const int j = owner(neighbors(i, slot) & NEIGHMASK);
              if (j >= 0 && Kokkos::atomic_load(&levels(j)) == -1) {
                Kokkos::atomic_compare_exchange(&levels(j), -1, level + 1);
              }
            }
          });
    }
    // Compact each group in full model order. This fixes the source
    // gradient summation order independently of concurrent discoveries.
    const auto atoms = selected.model2loc;
    int offset = 0;
    for (int group = 0; group < 3; ++group) {
      int size = 0;
      Kokkos::parallel_scan(
          "compact_canonical:slab_compact", Policy(0, n),
          KOKKOS_LAMBDA(int m, int& prefix, const bool final) {
            const int depth = levels(m);
            if (depth < 0) {
              return;
            }
            const int part = depth == 0 ? 0 : depth == outer ? 2 : 1;
            if (part != group) {
              return;
            }
            if (final) {
              atoms(offset + prefix) = physical(m);
            }
            ++prefix;
          },
          size);
      offset += size;
      if (!group && size != count) {
        error->one(FLERR, "Canonical slab root count mismatch");
      }
      if (group == 1) {
        selected.centers = offset;
      }
    }
    selected.nodes = offset;
    std::int64_t candidates = 0;
    Kokkos::parallel_reduce(
        "compact_canonical:slab_candidates", Policy(0, selected.centers),
        KOKKOS_LAMBDA(int i, std::int64_t& sum) { sum += num(atoms(i)); },
        candidates);
    return candidates;
  }

  // Local slots are unique. Fill the inverse for physical owners before
  // resolving their images. The next slab reuses this same inverse.
  void build(const Piece& piece,
             const Graph& global,
             const List& list,
             double cutoff,
             double conversion) {
    selected.centers = piece.centers;
    selected.nodes = static_cast<int>(piece.atoms.extent(0));
    selected.model2loc = piece.atoms;
    const auto atoms = piece.atoms;
    const auto mapping = selected.candidate_to_model;
    const auto owner = global.nodes.d_candidate_to_model;
    const auto physical = global.nodes.d_model2loc;
    Kokkos::deep_copy(graph.step_space(), mapping, -1);
    Kokkos::parallel_for(
        "compact_canonical:slab_inverse", Policy(0, selected.nodes),
        KOKKOS_LAMBDA(int i) { mapping(atoms(i)) = i; });
    Kokkos::parallel_for(
        "compact_canonical:slab_images",
        Policy(atom->nlocal, atom->nlocal + atom->nghost),
        KOKKOS_LAMBDA(int i) {
          const int m = owner(i);
          if (m >= 0) {
            mapping(i) = mapping(physical(m));
          }
        });
    CanonicalGraphPlan plan;
    plan.source_csr = true;
    graph.materialize(list, cutoff, conversion, plan, &selected);
    if (graph.edge_storage > INT32_MAX) {
      error->one(FLERR,
                 "Canonical slab edge storage exceeds the compact range");
    }
  }

  std::size_t replicas() const {
    std::size_t nodes = 0;
    for (const auto& piece : pieces) {
      nodes += piece.atoms.extent(0) - piece.roots;
    }
    return nodes;
  }

  // Count only allocations owned by this slab plan; forces and full_index
  // alias the pair outputs, and selected.model2loc aliases a piece during
  // evaluation but owns planning scratch if plan() exits early.
  std::size_t memory_usage() const {
    std::size_t bytes =
        graph.memory_usage() + pieces.capacity() * sizeof(Piece) +
        compact_view_bytes(selected.candidate_to_model) +
        compact_view_bytes(local_energy) + compact_view_bytes(local_atomic) +
        compact_view_bytes(local_virial) + compact_view_bytes(order) +
        compact_view_bytes(distance);
    const int* active = selected.model2loc.data();
    bool aliased = false;
    for (const auto& piece : pieces) {
      bytes += compact_view_bytes(piece.atoms);
      aliased |= active != nullptr && piece.atoms.data() == active;
    }
    if (!aliased) {
      bytes += compact_view_bytes(selected.model2loc);
    }
    return bytes;
  }

 private:
  void release_borrowed() {
    graph.nodes.d_model2loc = {};
    graph.nodes.d_loc2model = {};
    graph.nodes.d_candidate_to_model = {};
    selected.model2loc = {};
    forces = {};
    full_index = {};
  }

  void release_plan() {
    release_borrowed();
    pieces.clear();
    graph.release_edges();
    selected.candidate_to_model = {};
    local_energy = {};
    local_atomic = {};
    local_virial = {};
    order = {};
    distance = {};
  }

  Graph graph;
  typename CanonicalNodesKokkos<DeviceType>::Selection selected{};
  const DP_CanonicalSlab profile;
  std::vector<Piece> pieces;
  std::int64_t budget = 0;
  std::int64_t baseline_host_bytes = 0;
  Values forces, local_energy, local_atomic;
  Tensor local_virial;
  Indices full_index;
  Keys order;
  Indices distance;
};

}  // namespace LAMMPS_NS
