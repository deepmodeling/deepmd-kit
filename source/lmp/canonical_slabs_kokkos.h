// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <Kokkos_Sort.hpp>

#include "compact_canonical_graph_kokkos.h"
#include "domain.h"
#include "pt2_metadata.h"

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

  explicit CanonicalSlabsKokkos(LAMMPS* lmp) : Pointers(lmp), graph(lmp) {}

  // A selected edge requires one source word, a vector, a source-order
  // position and a packed sender interval. The candidate upper bound also
  // covers the guard rows in the model's edge bucket.
  static std::int64_t edge_bound(std::int64_t candidates) {
    const auto count = std::max<std::int64_t>(2, candidates);
    return count + count / 256 + 64;
  }

  static constexpr std::int64_t edge_bytes =
      sizeof(std::uint32_t) + 3 * sizeof(float) + 2 * sizeof(std::int64_t);

  struct Piece {
    Indices atoms;
    int roots, centers;
  };

  // The physical CSR survives between domains, whereas the model and
  // sender map occupy only the active domain's rows. A later CSR growth
  // must also fit alongside the largest earlier working set on replay.
  struct Footprint {
    static constexpr std::int64_t sender = sizeof(std::int64_t);
    static constexpr std::int64_t index = sizeof(int);
    std::int64_t edges = 0, workspace = 0, mapping = 0;

    // A measured CSR can grow to the candidate bound before the list
    // changes. Express the larger of the current and retained workspace
    // shortfalls in node rows, without multiplying an untrusted row size.
    std::int64_t shortfall(const SlabProfile& profile,
                           std::int64_t available,
                           int nodes,
                           std::int64_t extent,
                           std::int64_t mapped = 0) const {
      if (extent > INT32_MAX || available < profile.fixed_bytes) {
        return nodes;
      }
      const auto csr = std::max(edges, extent) * (edge_bytes - sender);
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

    void append(const SlabProfile& profile, int nodes, std::int64_t extent) {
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
    free += compact_view_bytes(graph.d_source) +
            compact_view_bytes(graph.d_edge_vec) +
            compact_view_bytes(graph.d_source_order);
    const auto l2 = Kokkos::Cuda().cuda_device_prop().l2CacheSize;
    const size_t panels = std::min(free / 10, 32 * std::size_t(l2));
    return static_cast<std::int64_t>(free / 10 * 9 - panels);
#else
    return 0;
#endif
  }

  bool needed(const SlabProfile& profile,
              Graph& global,
              List& list,
              typename Graph::Candidates bounds,
              const std::vector<int>& type_map) {
    if (profile.hops <= 0 || profile.node_bytes <= 0 ||
        profile.fixed_bytes < 0) {
      return false;
    }
    if (!budget) {
      budget = memory_limit();
    }
    const int n = global.nnode_model;
    const auto extent = edge_bound(bounds.total);
    if (!n || (pieces.empty() &&
               !Footprint{}.shortfall(profile, budget, n, extent))) {
      return false;
    }
    if (!global.nodes_refreshed_last_build && !pieces.empty() &&
        radius == profile.hops) {
      return true;
    }

    // The shared list inspection has completed the preceding step. Its
    // edge arrays and the last slab's borrowed node view can now retire.
    global.release_edges();
    graph.d_model2loc = {};
    selected.model2loc = {};
    pieces.clear();
    constexpr std::int64_t per_node =
        5 * sizeof(int) + sizeof(std::uint64_t) + 13 * sizeof(double);
    constexpr std::int64_t per_image = 5 * sizeof(int) + sizeof(std::int64_t);
    const auto available = std::min(budget, memory_limit()) - n * per_node -
                           (atom->nlocal + atom->nghost) * per_image;
    if (available <= profile.fixed_bytes) {
      error->one(FLERR, "Insufficient device memory for a canonical slab");
    }
    selected.longest = bounds.longest;
    prepare(global, list, profile.hops, type_map);
    plan(profile, global, list, available);
    return true;
  }

  // Resolve all subdivisions before evaluating the first root. Only the
  // ordered physical atom indices and two prefix lengths survive a rebuild.
  // No edge array or per-slab inverse map is retained.
  void plan(const SlabProfile& profile,
            const Graph& global,
            const List& list,
            std::int64_t available) {
    std::vector<Piece> planned;
    const int n = global.nnode_model;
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
      const auto extent = edge_bound(select(global, list, first, count));
      const auto mapped = std::int64_t(selected.nodes) + n - first - count;
      const auto missing =
          peak.shortfall(profile, available, selected.nodes, extent, mapped);
      if (missing) {
        if (parts == n) {
          error->one(FLERR,
                     "The complete {}-hop canonical slabs and their atom "
                     "maps exceed the available workspace",
                     radius);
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

  void accumulate(const Values& energy,
                  const Tensor& virial,
                  const Values& atomic,
                  bool global,
                  bool per_atom) {
    const auto atoms = selected.model2loc;
    const auto mapped = full_index;
    const int local = roots;
    const auto e = local_energy;
    const auto v = local_virial;
    const auto av = local_atomic;
    Kokkos::parallel_for(
        "compact_canonical:slab_tally",
        Policy(graph.step_space(), 0, selected.nodes), KOKKOS_LAMBDA(int i) {
          const std::int64_t m = mapped(atoms(i));
          if (i < local) {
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
  void evaluate(const SlabProfile& profile,
                Graph& full,
                List& list,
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
    if (pieces.empty() || radius != profile.hops) {
      error->one(FLERR,
                 "No complete canonical slab plan for the current model");
    }
    full_index = full.d_loc2model;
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
    step.consume = [](void* context, const DP_DeviceField* fields, int) {
      auto* slabs = static_cast<CanonicalSlabsKokkos*>(context);
      if (fields[0].item_size == sizeof(float)) {
        slabs->accumulate_force(static_cast<const float*>(fields[0].data));
      } else {
        slabs->accumulate_force(static_cast<const double*>(fields[0].data));
      }
    };
    std::vector<std::int64_t> layout;
    const DP_HaloExchange replicas{};
    const int n = full.nnode_model;
    const bool temporary = !model.requires_global_natoms();
    if (temporary) {
      model.set_global_natoms(n);
    }
    try {
      for (const auto& piece : pieces) {
        build(piece, full, list, cutoff, conversion);
        if (local_energy.extent(0) < std::size_t(roots)) {
          local_energy = Values("compact_canonical:slab_energy", roots);
        }
        const auto entries = 9 * std::size_t(selected.nodes);
        if (per_atom && local_atomic.extent(0) < entries) {
          local_atomic = Values("compact_canonical:slab_atomic", entries);
        }
        graph.prepare_step(step, layout, 1.);
        model.compute_canonical_graph_gpu(
            local_energy.data(), nullptr,
            global ? local_virial.data() : nullptr,
            per_atom ? local_atomic.data() : nullptr, graph.d_model_type.data(),
            graph.d_source.data(), DP_CANONICAL_INDEX32,
            graph.d_edge_vec.data(), graph.d_destination_row_ptr.data(),
            graph.d_source_row_ptr.data(), graph.d_source_order.data(), nullptr,
            nullptr, &replicas, nullptr, roots, selected.nodes,
            graph.storage_count, stream, &step);
        accumulate(energy, virial, atomic, global, per_atom);
      }
    } catch (...) {
      if (temporary) {
        model.set_global_natoms(0);
      }
      throw;
    }
    if (temporary) {
      model.set_global_natoms(0);
    }
  }

  // Rank along the reciprocal normal with the largest face spacing. A
  // unique node suffix makes the order independent of the sorting backend.
  void prepare(Graph& global,
               List& list,
               int hops,
               const std::vector<int>& type_map) {
    const int n = global.nnode_model, all = atom->nlocal + atom->nghost;
    if (n != global.nloc_model || list.inum != atom->nlocal || hops <= 0) {
      error->one(FLERR,
                 "Canonical slabs require a complete folded list and a "
                 "positive depth");
    }
    radius = hops;
    graph.setup(type_map, false);
    order = Keys("compact_canonical:spatial_order", n);
    distance = Indices("compact_canonical:depth", n);
    selected.model2loc = Indices("compact_canonical:centers", n);
    if (static_cast<int>(selected.candidate_to_model.extent(0)) < all) {
      selected.candidate_to_model = Indices("compact_canonical:images", all);
    }
    const auto ilist = list.d_ilist;
    int invalid = 0;
    Kokkos::parallel_reduce(
        "compact_canonical:slab_list", Policy(0, list.inum),
        KOKKOS_LAMBDA(int i, int& mismatch) { mismatch += ilist(i) != i; },
        invalid);
    if (invalid) {
      error->one(
          FLERR,
          "Canonical slabs require an ordered complete local center list");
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
    const auto physical = global.d_model2loc;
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
  std::int64_t select(const Graph& global,
                      const List& list,
                      int first,
                      int count) {
    const int n = global.nnode_model;
    if (first < 0 || count <= 0 || first > n - count) {
      error->one(FLERR, "Invalid canonical slab root range");
    }
    const auto levels = distance;
    const auto sorted = order;
    const auto physical = global.d_model2loc;
    const auto owner = global.d_candidate_to_model;
    const auto num = list.d_numneigh;
    const auto neighbors = list.d_neighbors;
    const int outer = radius;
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
             List& list,
             double cutoff,
             double conversion) {
    roots = piece.roots;
    selected.centers = piece.centers;
    selected.nodes = static_cast<int>(piece.atoms.extent(0));
    selected.model2loc = piece.atoms;
    const auto atoms = piece.atoms;
    const auto mapping = selected.candidate_to_model;
    const auto owner = global.d_candidate_to_model;
    const auto physical = global.d_model2loc;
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
    graph.materialize(&list, cutoff, conversion, true, false, false,
                      Graph::EdgeStorage::Measured, &selected);
    if (graph.storage_count > INT32_MAX) {
      error->one(FLERR,
                 "Canonical slab edge storage exceeds the compact range");
    }
  }

  Graph graph;
  typename Graph::Selection selected{};
  int roots = 0;

  std::size_t replicas() const {
    std::size_t nodes = 0;
    for (const auto& piece : pieces) {
      nodes += piece.atoms.extent(0) - piece.roots;
    }
    return nodes;
  }

 private:
  std::vector<Piece> pieces;
  std::int64_t budget = 0;
  Values forces, local_energy, local_atomic;
  Tensor local_virial;
  Indices full_index;
  Keys order;
  Indices distance;
  int radius = 0;
};

}  // namespace LAMMPS_NS
