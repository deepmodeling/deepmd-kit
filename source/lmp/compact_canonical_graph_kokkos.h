// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef LMP_KOKKOS

#include <Kokkos_NestedSort.hpp>
#ifdef KOKKOS_ENABLE_CUDA
#include <cub/device/device_scan.cuh>
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

#include "canonical_nodes_kokkos.h"
#include "canonical_rows_kokkos.h"

namespace LAMMPS_NS {

// Collective retries agree on a logical edge extent for a list generation
// and promote it to the Verlet bound if any participant rejects the fill.
enum class CanonicalEdgeStorage { Measured, Retry, Verlet, CollectiveRetry };

// Device-resident model node set and compact canonical neighbor graph.
//
// A ``.pt2`` artifact frozen with the compact canonical lower consumes a
// destination-major topology over a contiguous range of model nodes, with
// 32-bit source-node indices, float32 edge vectors and 64-bit CSR positions.
// The source-major CSR -- a second row pointer and the permutation that
// reorders the edge list into source order -- is built only on request, for an
// artifact whose force assembly groups edges by source or for an evaluation
// that wants the source-attributed per-atom virial. This component derives
// the graph from the Kokkos device neighbor list and leaves it on the device,
// so a pair style hands the model raw device pointers and never stages the
// graph through the host.
//
// Functions that enclose extended device lambdas are public, as CUDA requires.
template <class DeviceType>
class CompactCanonicalGraphKokkos : protected Pointers {
  using Space = typename DeviceType::execution_space;
  using List = NeighListKokkos<DeviceType>;
  using Nodes = CanonicalNodesKokkos<DeviceType>;
  using EdgeStorage = CanonicalEdgeStorage;
  static constexpr auto execution_space =
      ExecutionSpaceFromDevice<DeviceType>::space;

 public:
  explicit CompactCanonicalGraphKokkos(LAMMPS* lmp)
      : Pointers(lmp), nodes(lmp) {}

  Nodes nodes;
  bool deferred = false;
  bool fixed_extent = false;

  // The model sees a stable prefix of the backing arrays. The prefix holds
  // at least two rows, as the traced program requires. Between the physical
  // CSR end and this extent are guards with zero bond vector on node zero.
  std::int64_t storage_count = 0;
  Kokkos::View<std::int64_t*, DeviceType> d_model_type;  // (model rows)
  // Source model nodes take 32 bits, since the local and ghost atoms of a rank
  // stay below 2^31; edge positions and row pointers are 64-bit.
  Kokkos::View<std::uint32_t*, DeviceType> d_source;  // (storage_count)
  Kokkos::View<float*, DeviceType> d_edge_vec;        // (3 * storage_count)
  Kokkos::View<std::int64_t*, DeviceType> d_destination_row_ptr;
  // Source-major CSR, current only after a fill that asked for it.
  Kokkos::View<std::int64_t*, DeviceType> d_source_row_ptr;
  Kokkos::View<std::int64_t*, DeviceType> d_source_order;

  void setup(const std::vector<int>& type_idx_map,
             bool extended,
             bool fold_images = false) {
    nodes.setup(type_idx_map, extended, fold_images);
    check_capacity = false;
    // The pair styles construct the builder before LAMMPS confirms that
    // KOKKOS is enabled, so its views are allocated here, once; the fill
    // watermark starts at zero, as fresh storage is.
    if (!d_fill_total.is_allocated()) {
      d_fill_total = Kokkos::View<std::int64_t, DeviceType>(
          "compact_canonical:fill_total");
      h_edge_count = Kokkos::View<std::int64_t, Kokkos::SharedHostPinnedSpace>(
          "compact_canonical:edge_count");
    }
  }

  // The configured rebuild interval is common to the partition. The current
  // list age can change within a captured epoch and cannot select its layout.
  bool scheduled_reuse() const {
    return neighbor->every >= stable_steps || neighbor->delay >= stable_steps;
  }

  // Bond vectors retain the displacement to the original neighbor image,
  // converted to the length unit of the model.
  int materialize(List* k_list,
                  double cutoff,
                  double dist_unit_cvt_factor,
                  bool source_csr,
                  bool independent_domain = false,
                  bool defer = false,
                  EdgeStorage sizing = EdgeStorage::Measured,
                  const typename Nodes::Selection* subset = nullptr) {
    deferred = false;
    check_capacity = false;
    fixed_extent = false;
    if (subset) {
      // Subsets share the allocation, but each model extent must fit
      // the candidate bound of its own domain.
      storage_count = 0;
      nodes.select(*subset);
    }
    const auto* centers = subset ? nodes.d_model2loc.data() : nullptr;
    const int inum = subset ? nodes.owned : k_list->inum;
    const double cutsq = cutoff * cutoff;
    const double inv_dist = 1.0 / dist_unit_cvt_factor;
    const int node_count_int = nodes.total;
    const std::size_t node_count = static_cast<std::size_t>(node_count_int);
    const int nall = atom->nlocal + atom->nghost;
    // Keep the extended-node axis stable across small changes to a domain.
    // Only the model sees the extra rows; physical neighbor construction and
    // the scatter back to LAMMPS still use the exact node count.
    const std::size_t model_rows =
        independent_domain && !source_csr && nodes.owned < nodes.total
            ? node_bucket.update(node_count_int,
                                 std::numeric_limits<int>::max())
            : node_count;

    atomKK->sync(execution_space, TYPE_MASK | X_MASK | TAG_MASK);
    reserve_rows(model_rows, nall, source_csr);
    if (!node_count) {
      storage_count = 0;
      return 0;
    }
    if (k_list->d_neighbors.extent(1) >= (1u << 16)) {
      error->one(FLERR,
                 "Compact canonical graph supports at most 65535 neighbor "
                 "candidates per atom");
    }

    // A CUDA warp can key up to 768 candidates. Its implicit centers must
    // be the entire local prefix unless a replica supplies its own indices.
    // Partial lists and wider rows require an explicit count and scan.
    const int keys = keys_per_lane(inum, subset != nullptr);
    if (keys) {
      prepare_fill(k_list, nall, inum, centers, keys, cutsq, inv_dist,
                   source_csr);
      build_rows(sizing, defer && model_rows == node_count);
    } else {
      count_and_fill(k_list, inum, centers, cutsq, inv_dist, source_csr);
    }
    if (model_rows > node_count) {
      const auto model_type = d_model_type;
      const auto destination_row_ptr = d_destination_row_ptr;
      Kokkos::parallel_for(
          "compact_canonical:pad_nodes",
          Kokkos::RangePolicy<DeviceType>(node_count_int,
                                          static_cast<int>(model_rows)),
          KOKKOS_LAMBDA(const int m) {
            model_type(m) = -1;
            destination_row_ptr(m + 1) = destination_row_ptr(node_count_int);
          });
    }
    if (source_csr) {
      prepare_sources();
    }
    if (!deferred) {
      finish_rows(source_csr);
    }
    return static_cast<int>(model_rows);
  }

  // A host tally also completes validation. Otherwise wait only through
  // the scan after the evaluation is submitted on the same stream.
  bool overflow(bool complete) {
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    if (check_capacity) {
      if (!complete) {
        check_cuda(cudaEventSynchronize(validation.event));
      }
      return h_edge_count() != 0;
    }
#endif
    return false;
  }

  // Every rank drains the rejected submission. A collective retry promotes
  // all checked ranks to the list bound, so a later drift on another rank
  // cannot trigger a second retry in the same generation.
  void retry(bool collective) {
    step_space().fence("compact_canonical:retry");
    if (!check_capacity) {
      return;
    }
    const auto count = h_edge_count();
    if (collective && count > nodes.candidates.total) {
      error->one(FLERR, "Canonical edge count {} exceeds {} candidates", count,
                 nodes.candidates.total);
    }
    reserve_edges(collective ? nodes.candidates.total : count, collective);
    if (fill.source_csr) {
      prepare_sources();
    }
    h_edge_count() = 0;
    if (collective) {
      check_capacity = false;
    }
    if (!deferred) {
      launch_fill();
    }
  }

  const std::int64_t* guarded_count() const {
    return check_capacity && storage_count ? d_fill_total.data() : nullptr;
  }

  // The producer has completed its previous reads at a measured resize
  // or a domain transition. Retire all edge-sized buffers before growth.
  void release_edges() {
    d_source = {};
    d_edge_vec = {};
    d_source_order = {};
    edge_capacity = 0;
    storage_count = 0;
  }

  // A recorder keeps its CUDA stream across graph generations. Its
  // Kokkos execution space owns reusable scan scratch, not the stream.
  // Outside recording the producer runs on the ordinary Kokkos stream.
  void bind_stream(void* stream) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      const auto handle = static_cast<cudaStream_t>(stream);
      if (handle &&
          (!recording_space || recording_space->cuda_stream() != handle)) {
        recording_space.emplace(handle);
      }
      recording = handle != nullptr;
    }
#endif
  }

  Space step_space() const { return recording ? *recording_space : Space(); }

  // Replay publishes the requested CSR views on the evaluator's stream.
  void launch_fill() {
    launch_rows();
    finish_rows(fill.source_csr);
  }

  // The caller supplies its consumer layout. Only a deferred producer
  // captures neighbor-list views and scratch addresses during evaluation.
  void prepare_step(DP_CanonicalStep& step,
                    std::vector<std::int64_t>& layout) const {
    if (deferred) {
      layout.push_back(static_cast<std::int64_t>(edge_capacity));
      auto x = atomKK->k_x.template view<DeviceType>();
      append(layout, x.data());
      layout.push_back(x.stride(0));
      layout.push_back(x.stride(1));
      append(layout, atomKK->k_tag.template view<DeviceType>().data());
      append(layout, atomKK->k_type.template view<DeviceType>().data());
      append(layout, nodes.d_type_map.data());
      append(layout, nodes.d_candidate_to_model.data());
      append(layout, nodes.d_loc2model.data());
      append(layout, nodes.d_model2loc.data());
      append(layout, d_packed.data());
      append(layout, d_fill_status.data());
      append(layout, d_fill_ticket.data());
      append(layout, d_fill_total.data());
      if (fill.source_csr) {
        append(layout, d_source_counts.data());
        append(layout, d_source_cursor.data());
        append(layout, d_scan.data());
        append(layout, h_edge_count.data());
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
        append(layout, validation.event);
#endif
      }
      append(layout, fill.list->d_numneigh.data());
      const auto neighbors = fill.list->d_neighbors;
      append(layout, neighbors.data());
      layout.push_back(neighbors.stride(0));
      layout.push_back(neighbors.stride(1));
      layout.push_back(fill.list->inum);
      layout.push_back(nodes.owned);
      layout.push_back(nodes.total);
      layout.push_back(fill.nall);
      layout.push_back(fill.teams);
      layout.push_back(fill.keys);
      append(layout, fill.position_scale);
      append(layout, fill.cutsq);
      append(layout, fill.key_scale);
      append(layout, fill.vector_scale);
    }
    nodes.bind_types(step);
    step.layout = layout.data();
    step.layout_size = layout.size();
  }

  template <class T>
  static void append(std::vector<std::int64_t>& layout, T value) {
    static_assert(sizeof(T) <= sizeof(std::int64_t));
    std::int64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    layout.push_back(bits);
  }

  // A slab's admission check and the allocation itself must budget
  // identical guard rows, including the minimum traced edge axis.
  static std::int64_t edge_bound(std::int64_t count) {
    count = std::max(count, min_storage_edges);
    return count + count / 256 + 64;
  }

  size_t memory_usage() const {
    return nodes.memory_usage() + compact_view_bytes(d_model_type) +
           compact_view_bytes(d_source) + compact_view_bytes(d_edge_vec) +
           compact_view_bytes(d_destination_row_ptr) +
           compact_view_bytes(d_source_row_ptr) +
           compact_view_bytes(d_source_order) + compact_view_bytes(d_scan) +
           compact_view_bytes(h_edge_count) + compact_view_bytes(d_packed) +
           compact_view_bytes(d_fill_status) +
           compact_view_bytes(d_fill_ticket) +
           compact_view_bytes(d_fill_total) +
           compact_view_bytes(d_source_counts) +
           compact_view_bytes(d_source_cursor);
  }

  // CUDA extended lambdas require public enclosing functions.
  // Both layouts preserve owner order when NULL atoms are removed. Only
  // the canonical CSR needs the empty rows for source-only nodes.
  template <class Types>
  std::int64_t count_rows(const List& list,
                          int rows,
                          int inum,
                          const int* centers,
                          double cutsq,
                          Types types) {
    const auto model2loc = nodes.d_model2loc;
    const auto type = atomKK->k_type.template view<DeviceType>();
    const auto type_map = nodes.d_type_map;
    Kokkos::parallel_for(
        "compact_canonical:node_type",
        Kokkos::RangePolicy<DeviceType>(0, nodes.total),
        KOKKOS_LAMBDA(int m) { types(m) = type_map(type(model2loc(m)) - 1); });
    const auto slots = std::size_t(rows) + 1;
    compact_reserve(d_destination_row_ptr,
                    "compact_canonical:destination_row_ptr", slots);
    const auto offsets = d_destination_row_ptr;
    const auto x = atomKK->k_x.template view<DeviceType>();
    const auto centers_list = list.d_ilist;
    const auto degrees = list.d_numneigh;
    const auto neighbors = list.d_neighbors;
    const auto loc2model = nodes.d_loc2model;
    const auto mapping = nodes.d_candidate_to_model;
    // Unlisted centers, ghost rows and the final CSR slot all start at zero.
    Kokkos::deep_copy(Space(), offsets, std::int64_t{0});
    Kokkos::parallel_for(
        "compact_canonical:count", Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(int ii) {
          const int i = centers ? centers[ii] : centers_list(ii);
          const int m = loc2model(i);
          if (m >= 0) {
            offsets(m) = CanonicalNeighborRow::visit<false>(
                i, degrees(i), x, neighbors, cutsq, mapping.data());
          }
        });
    std::int64_t total = 0;
    Kokkos::parallel_scan(
        "compact_canonical:destination_scan",
        Kokkos::RangePolicy<DeviceType, Kokkos::IndexType<std::size_t>>(0,
                                                                        slots),
        KOKKOS_LAMBDA(std::size_t m, std::int64_t& sum, bool final) {
          const auto count = offsets(m);
          if (final) {
            offsets(m) = sum;
          }
          sum += count;
        },
        total);
    return total;
  }

  // The counted fill orders each survivor by a 16-bit quantized length,
  // then the source tag and candidate slot. Its count and fill use the same
  // double-precision cutoff test, including images across periodic faces.
  void count_and_fill(List* k_list,
                      int inum,
                      const int* centers,
                      double cutsq,
                      double inv_dist,
                      bool source_csr) {
    using team_policy = Kokkos::TeamPolicy<DeviceType>;
    using member_type = typename team_policy::member_type;
    const auto key_capacity = static_cast<int>(k_list->d_neighbors.extent(1));
    const double key_scale = 65535.0 / cutsq;
    const int node_count_int = nodes.total;
    auto d_numneigh = k_list->d_numneigh;
    auto d_neighbors = k_list->d_neighbors;
    auto d_ilist = k_list->d_ilist;
    auto loc2model = nodes.d_loc2model;
    auto candidate_to_model = nodes.d_candidate_to_model;
    auto x = atomKK->k_x.template view<DeviceType>();
    auto tag = atomKK->k_tag.template view<DeviceType>();
    auto destination_row_ptr = d_destination_row_ptr;
    auto source_counts = d_source_counts;
    if (source_csr) {
      Kokkos::deep_copy(typename DeviceType::execution_space(), d_source_counts,
                        std::int64_t{0});
    }
    const auto edge_count =
        count_rows(*k_list, node_count_int, inum, centers, cutsq, d_model_type);
    reserve_edges(edge_count);

    // === Fill from team scratch ===
    auto source = d_source;
    auto edge_vec = d_edge_vec;
    using Order = CompactCanonicalOrder<16>;
    using Key = typename Order::Key;
    using key_scratch =
        Kokkos::View<Key*, typename DeviceType::scratch_memory_space,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const int scratch_bytes = key_scratch::shmem_size(neighbor_lanes) +
                              key_scratch::shmem_size(key_capacity);
    // The keys of a row stay in the on-chip scratch of level 0 while the
    // candidate lists fit it, and in the device memory of level 1 beyond.
    team_policy fill_teams(inum, neighbor_lanes);
    const int scratch_level =
        scratch_bytes <= fill_teams.scratch_size_max(0) ? 0 : 1;
    Kokkos::parallel_for(
        "compact_canonical:fill",
        fill_teams.set_scratch_size(scratch_level,
                                    Kokkos::PerTeam(scratch_bytes)),
        KOKKOS_LAMBDA(const member_type& team) {
          const int ii = team.league_rank();
          const int i = centers ? centers[ii] : d_ilist(ii);
          const int mi = loc2model(i);
          if (mi < 0) {
            return;
          }
          key_scratch lane_key(team.team_scratch(scratch_level),
                               neighbor_lanes);
          key_scratch keys(team.team_scratch(scratch_level), key_capacity);

          const CanonicalNeighborRow row(x, i);
          const int jnum = d_numneigh(i);
          const int lane = team.team_rank();
          const std::int64_t edge = destination_row_ptr(mi);
          constexpr std::uint32_t kRejected = ~std::uint32_t{0};

          // === Collect the sort keys of the survivors ===
          int count = 0;
          for (int base = 0; base < jnum; base += neighbor_lanes) {
            const int jj = base + lane;
            Key key = Order::make(kRejected, 0);
            if (jj < jnum) {
              const auto bond = row.read(x, d_neighbors(i, jj));
              const auto length2 = bond.squared();
              if (candidate_to_model(bond.image) >= 0 && length2 < cutsq) {
                const auto level =
                    static_cast<std::uint32_t>(length2 * key_scale);
                key = Order::make((level << 16) | jj, tag(bond.image));
              }
            }
            lane_key(lane) = key;
            team.team_barrier();
            int kept = 0;
            Kokkos::parallel_scan(
                Kokkos::TeamThreadRange(team, neighbor_lanes),
                [&](const int slot, int& offset, const bool final) {
                  const Key value = lane_key(slot);
                  const bool kept = Order::position(value) != kRejected;
                  if (final && kept) {
                    keys(count + offset) = value;
                  }
                  offset += kept;
                },
                kept);
            count += kept;
            team.team_barrier();
          }
          Kokkos::Experimental::sort_team(
              team, Kokkos::subview(keys, Kokkos::pair<int, int>(0, count)));

          // === Emit the row in key order ===
          for (int slot = lane; slot < count; slot += neighbor_lanes) {
            const int jj = Order::position(keys(slot)) & Order::mask;
            const auto bond = row.read(x, d_neighbors(i, jj));
            const int mj = candidate_to_model(bond.image);
            const std::int64_t position = edge + slot;
            source(position) = static_cast<std::uint32_t>(mj);
            edge_vec(3 * position + 0) = static_cast<float>(bond.dx * inv_dist);
            edge_vec(3 * position + 1) = static_cast<float>(bond.dy * inv_dist);
            edge_vec(3 * position + 2) = static_cast<float>(bond.dz * inv_dist);
            if (source_csr) {
              Kokkos::atomic_fetch_add(&source_counts(mj), std::int64_t{1});
            }
          }
        });

    // === Guard edges past the physical end of the graph ===
    // The single-pass fill clears the rows it leaves behind itself; the
    // counted fill reserved the storage before it filled the rows.
    const auto storage = static_cast<std::int64_t>(edge_capacity);
    if (storage > edge_count) {
      Kokkos::parallel_for(
          "compact_canonical:guards",
          Kokkos::RangePolicy<DeviceType, Kokkos::IndexType<std::int64_t>>(
              edge_count, storage),
          KOKKOS_LAMBDA(const std::int64_t edge) {
            source(edge) = std::uint32_t{0};
            edge_vec(3 * edge + 0) = 0.0f;
            edge_vec(3 * edge + 1) = 0.0f;
            edge_vec(3 * edge + 2) = 0.0f;
          });
    }
    Kokkos::deep_copy(d_fill_total, edge_count);
  }

  // Packing and the single-pass fill share the execution space selected
  // for this submission, including capture and overflow retries.
  void launch_rows() {
    const auto space = step_space();
    const int nall = fill.nall;
    const int teams = fill.teams;
    const double position_scale = fill.position_scale;
    const bool source_csr = fill.source_csr;
    auto x = atomKK->k_x.template view<DeviceType>();
    auto candidate_to_model = nodes.d_candidate_to_model;
    auto packed = d_packed;
    auto status = d_fill_status;
    auto ticket = d_fill_ticket;
    auto counts = d_source_counts;
    const int row_count = nodes.total;
    // Packing initializes the scan before each fill attempt, including a
    // retry after growing edge storage. Every block owns at least one
    // center, so the atom axis covers every active status word.
    Kokkos::parallel_for(
        "compact_canonical:pack",
        Kokkos::RangePolicy<DeviceType>(space, 0, nall),
        KOKKOS_LAMBDA(const int a) {
          for (int d = 0; d < 3; ++d) {
            packed(a, d) = compact_image_coordinate(x(a, d) * position_scale);
          }
          packed(a, 3) = candidate_to_model(a);
          if (source_csr && a < row_count) {
            counts(a) = 0;
          }
          if (a < teams) {
            status(a) = 0ull;
          }
          if (a == 0) {
            ticket(0) = 0ull;
          }
        });
    switch (fill.keys) {
      case 8:
        fill_rows<8>(space);
        break;
      case 12:
        fill_rows<12>(space);
        break;
      case 16:
        fill_rows<16>(space);
        break;
      case 24:
        fill_rows<24>(space);
        break;
    }
  }

  // Keys per lane fix the shared-memory footprint and occupancy target.
  // The 8/12, 16 and 24-key kernels fit four, three and two teams per
  // multiprocessor, respectively. The launch bounds keep the occasional
  // tag tie-break sort from inflating the register budget of every row.
  template <int K>
  void fill_rows(const Space& space) {
    static_assert(K * neighbor_lanes <= (1 << kCompactCanonicalSlotBits<K>));
    constexpr int blocks = K <= 12 ? 4 : K == 16 ? 3 : 2;
    constexpr int threads = fill_warps * neighbor_lanes;
    using Policy =
        Kokkos::TeamPolicy<DeviceType, Kokkos::LaunchBounds<threads, blocks>>;
    const Policy policy(space, fill.teams, threads);
    const auto* list = fill.list;
    const float cutsq = fill.cutsq;
    const float key_scale = fill.key_scale;
    const float vector_scale = fill.vector_scale;
    const bool source_csr = fill.source_csr;
    const int inum = fill.inum;
    const int* centers = fill.centers;
    const int tail_begin = nodes.owned;
    const int tail_end = nodes.total;
    const auto capacity = static_cast<std::int64_t>(edge_capacity);
    auto numneigh = list->d_numneigh;
    auto neighbors = list->d_neighbors;
    auto loc2model = nodes.d_loc2model;
    auto model2loc = nodes.d_model2loc;
    auto tag = atomKK->k_tag.template view<DeviceType>();
    auto type = atomKK->k_type.template view<DeviceType>();
    auto packed = d_packed;
    auto type_map = nodes.d_type_map;
    auto model_type = d_model_type;
    auto destination_row_ptr = d_destination_row_ptr;
    auto source = d_source;
    auto edge_vec = d_edge_vec;
    auto source_counts = d_source_counts;
    auto* ticket_counter = d_fill_ticket.data();
    auto* status = d_fill_status.data();
    auto* fill_total = d_fill_total.data();
    Kokkos::parallel_for(
        "compact_canonical:fill", policy,
        KOKKOS_LAMBDA(const typename Policy::member_type& team) {
          compact_canonical_fill_row<K, fill_warps>(
              team.team_rank(), ticket_counter, status, inum, centers,
              tail_begin, tail_end, capacity, fill_total, cutsq, key_scale,
              vector_scale, numneigh, neighbors, loc2model, model2loc, tag,
              packed, type, type_map, model_type, destination_row_ptr, source,
              edge_vec, source_csr, source_counts);
        });
  }

  // All consumers use the destination offsets. A rejected fill publishes
  // an empty CSR before any consumer can inspect an out-of-range row.
  // Source cursor initialization shares this pass when a transpose is needed.
  template <bool WithSources>
  void publish_rows() {
    const auto space = step_space();
    const int row_count = nodes.total;
    const auto storage = storage_count;
    const auto destination = d_destination_row_ptr;
    const auto source = d_source_row_ptr;
    const auto cursor = d_source_cursor;
    const auto* total = d_fill_total.data();
    auto* overflow = h_edge_count.data();
    Kokkos::parallel_for(
        "compact_canonical:publish_rows",
        Kokkos::RangePolicy<DeviceType>(space, 0, row_count),
        KOKKOS_LAMBDA(const int node) {
          const auto count = *total;
          if (count > storage) {
            destination(node) = 0;
            if (node == 0) {
              destination(row_count) = 0;
              *overflow = count;
            }
          }
          if (WithSources) {
            if (count > storage) {
              source(node) = 0;
            }
            if (node == 0) {
              source(row_count) = count > storage ? 0 : count;
            }
            cursor(node) = source(node);
          }
        });
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (check_capacity) {
        check_cuda(cudaEventRecordWithFlags(
            validation.event, space.cuda_stream(),
            recording ? cudaEventRecordExternal : cudaEventRecordDefault));
      }
    }
#endif
  }

  void finish_rows(bool source_csr) {
    if (!source_csr) {
      if (check_capacity) {
        publish_rows<false>();
      }
      return;
    }
    const auto space = step_space();
    const int node_count_int = nodes.total;
    const auto storage = storage_count;
    const auto source_counts = d_source_counts;
    const auto source_row_ptr = d_source_row_ptr;
    const auto destination_row_ptr = d_destination_row_ptr;
    const auto source_cursor = d_source_cursor;
    const auto* total = d_fill_total.data();
    std::int64_t workers = storage;
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      auto bytes = d_scan.extent(0);
      check_cuda(cub::DeviceScan::ExclusiveSum(
          d_scan.data(), bytes, source_counts.data(), source_row_ptr.data(),
          node_count_int, space.cuda_stream()));
      workers = std::min<std::int64_t>(
          workers, 8 * 256 * space.cuda_device_prop().multiProcessorCount);
    } else
#endif
    {
      Kokkos::parallel_scan(
          "compact_canonical:source_scan",
          Kokkos::RangePolicy<DeviceType>(space, 0, node_count_int),
          KOKKOS_LAMBDA(const int node, std::int64_t& update,
                        const bool final) {
            if (final) {
              source_row_ptr(node) = update;
            }
            update += source_counts(node);
          });
    }
    publish_rows<true>();
    const auto source = d_source;
    const auto source_order = d_source_order;
    const auto edge_vec = d_edge_vec;
    Kokkos::parallel_for(
        "compact_canonical:source_scatter",
        Kokkos::RangePolicy<DeviceType, Kokkos::IndexType<std::int64_t>>(
            space, 0, workers),
        KOKKOS_LAMBDA(const std::int64_t index) {
          const auto live = destination_row_ptr(node_count_int);
          for (auto edge = index; edge < live; edge += workers) {
            const auto position = Kokkos::atomic_fetch_add(
                &source_cursor(source(edge)), std::int64_t{1});
            source_order(position) = edge;
          }
          for (auto edge = live + index; edge < storage; edge += workers) {
            source_order(edge) = edge;
            if (*total > storage) {
              source(edge) = 0;
              edge_vec(3 * edge) = 0.0f;
              edge_vec(3 * edge + 1) = 0.0f;
              edge_vec(3 * edge + 2) = 0.0f;
            }
          }
        });
    // The cursor places the edges of a source row in the order their threads
    // arrive, which varies from run to run, so every row is then sorted by
    // edge position. The source order is a function of the destination-major
    // graph alone, and the reductions that walk it -- the force assembly of
    // DPA1 and the source-attributed per-atom virial -- sum in the same order
    // from run to run. A row holds distinct positions, so the sorted row is
    // the same whichever sort produces it. On a CUDA device whose candidate
    // lists fit 512 entries, a warp sorts each row, in its registers up to
    // that length and in memory beyond it, which no row of such a list
    // reaches in practice; any other configuration sorts each row with a
    // team sort.
    bool warp_sort = false;
#if defined(KOKKOS_ENABLE_CUDA)
    warp_sort =
        std::is_same_v<typename DeviceType::execution_space, Kokkos::Cuda> &&
        nodes.candidates.longest <= 16 * 32;
#endif
    if (warp_sort) {
      constexpr int kSortWarps = 8;
      using sort_policy =
          Kokkos::TeamPolicy<DeviceType, Kokkos::LaunchBounds<kSortWarps * 32>>;
      Kokkos::parallel_for(
          "compact_canonical:source_order_sort",
          sort_policy(space, (node_count_int + kSortWarps - 1) / kSortWarps,
                      kSortWarps * 32),
          KOKKOS_LAMBDA(const typename sort_policy::member_type& team) {
            compact_canonical_sort_source_rows<kSortWarps>(
                team.team_rank(), team.league_rank(), node_count_int,
                source_row_ptr, source_order);
          });
    } else {
      using sort_policy = Kokkos::TeamPolicy<DeviceType>;
      constexpr int sort_lanes = 32;
      Kokkos::parallel_for(
          "compact_canonical:source_order_sort",
          sort_policy(space, node_count_int, sort_lanes),
          KOKKOS_LAMBDA(const typename sort_policy::member_type& team) {
            const int node = team.league_rank();
            const auto row = Kokkos::make_pair(source_row_ptr(node),
                                               source_row_ptr(node + 1));
            Kokkos::Experimental::sort_team(team,
                                            Kokkos::subview(source_order, row));
          });
    }
  }

 private:
  static constexpr int neighbor_lanes = CanonicalNeighborRow::lanes;
  static constexpr int fill_warps = CanonicalNeighborRow::warps;
  static constexpr int stable_steps = 128;
  // Shortest edge axis the traced program accepts.
  static constexpr std::int64_t min_storage_edges = 2;
  // Bytes of edge storage per edge: one source index and one bond vector.
  static constexpr std::uint64_t edge_storage_bytes =
      sizeof(std::uint32_t) + 3 * sizeof(float);

  int keys_per_lane(int inum, bool subset) const {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (inum > 0 && (subset || inum == atom->nlocal)) {
        for (int keys : {8, 12, 16, 24}) {
          if (nodes.candidates.longest <= keys * neighbor_lanes) {
            return keys;
          }
        }
      }
    }
#endif
    return 0;
  }

 public:
  void reserve_rows(std::size_t model_rows, int nall, bool source_csr) {
    compact_reserve(d_model_type, "compact_canonical:model_type", model_rows,
                    nall);
    compact_reserve(d_destination_row_ptr,
                    "compact_canonical:destination_row_ptr", model_rows + 1);
    if (source_csr) {
      compact_reserve(d_source_counts, "compact_canonical:source_counts",
                      model_rows);
      compact_reserve(d_source_row_ptr, "compact_canonical:source_row_ptr",
                      model_rows + 1);
      compact_reserve(d_source_cursor, "compact_canonical:source_cursor",
                      model_rows);
    }
  }

  // The single-pass fill keeps one aligned fixed-point record per atom.
  // The finest power-of-two step for which 2^31 steps span four neighbor
  // cutoffs makes the wrapped difference exact for all candidate pairs.
  // The displacement error from rounding both coordinates is at most one
  // step, about 1.5e-8 length units for a neighbor cutoff of eight.
  struct ImageStorage {
    int* packed;
    unsigned long long* ticket;
    unsigned long long* status;
    double scale;
  };
  ImageStorage reserve_images(int nall, int teams) {
    compact_reserve(d_packed, "compact_canonical:packed", nall);
    compact_reserve(d_fill_status, "compact_canonical:fill_status", teams);
    compact_reserve(d_fill_ticket, "compact_canonical:fill_ticket", 1);
    const int bits = std::ilogb(std::ldexp(1.0, 29) / neighbor->cutneighmax);
    return {d_packed.data(), d_fill_ticket.data(), d_fill_status.data(),
            std::ldexp(1.0, bits)};
  }

 private:
  void prepare_fill(List* k_list,
                    int nall,
                    int inum,
                    const int* centers,
                    int fill_keys,
                    double cutsq,
                    double inv_dist,
                    bool source_csr) {
    // Squared lengths quantize to the key bits above the slot: 23 or 22 bits
    // in the single-pass fill and 16 bits in the team fill.
    const int fill_slot_bits = fill_keys <= 16 ? kCompactCanonicalSlotBits<16>
                                               : kCompactCanonicalSlotBits<24>;
    const double fill_key_levels =
        static_cast<double>((1u << (32 - fill_slot_bits)) - 1u);
    const int teams = (inum + fill_warps - 1) / fill_warps;
    const double position_scale = reserve_images(nall, teams).scale;
    const float vector_scale = static_cast<float>(inv_dist / position_scale);
    // The cutoff and the key scale in squared fixed-point steps. The scale
    // derives from the rounded cutoff, which keeps every key of a squared
    // length below that cutoff within the key bits.
    const float fill_cutsq =
        static_cast<float>(cutsq * position_scale * position_scale);
    const float fill_key_scale =
        static_cast<float>(fill_key_levels / fill_cutsq);
    fill = {k_list,         nall,       teams,          fill_keys,
            position_scale, fill_cutsq, fill_key_scale, vector_scale,
            source_csr,     inum,       centers};
  }

  // The initial sizing and launch share the same replay policy. The
  // counted path always measures before its fill and needs no validation.
  void build_rows(EdgeStorage sizing, bool defer) {
    const bool source_csr = fill.source_csr;
    const auto list_bound = nodes.candidates.total;
    // Filtering a full neighbor list never increases the number of
    // candidates. A fixed extent keeps both CSR addresses and the graph
    // replay key stable even when bonds move through the cutoff.
    const auto bytes =
        edge_storage_bytes + (source_csr ? sizeof(std::int64_t) : 0);
    fixed_extent = (!source_csr || sizing == EdgeStorage::Verlet ||
                    sizing == EdgeStorage::CollectiveRetry) &&
                   static_cast<std::uint64_t>(list_bound) <=
                       bounded_storage_bytes() / bytes;
    bool compact = false;
    bool collective = false;
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    compact = source_csr && sizing == EdgeStorage::Retry && storage_count > 0;
    collective = fixed_extent && sizing == EdgeStorage::CollectiveRetry;
#endif
    const bool measure = collective && (nodes.refreshed || !storage_count);
    if ((fixed_extent && !collective) ||
        (compact && list_bound < storage_count)) {
      // Both collective paths expose the same model axis when the
      // target reaches the list bound. Allocation slack must not change
      // the reduction schedule when an atomic virial is requested.
      reserve_edges(list_bound, sizing == EdgeStorage::Verlet);
    } else if (!storage_count) {
      reserve_edges(0);
    }
    // An eager producer on the caller stream leaves the model replay
    // key independent of neighbor addresses. Record the source CSR
    // only when the rebuild schedule promises a long-lived list.
    const bool scheduled = scheduled_reuse();
    const bool stable = (scheduled || neighbor->ago >= stable_steps) &&
                        !nodes.refreshed && neighbor->ago > 0;
    deferred = defer && !collective &&
               ((compact && scheduled) || (fixed_extent && stable));
    if (!deferred) {
      launch_rows();
      if (measure || (!fixed_extent && !compact)) {
        const auto edge_count = read_edge_count(nodes.total);
        // Allow thermal drift without buying the model's full edge tape
        // for every candidate in the skin. Growing even an already valid
        // fill replaces the backing arrays and requires a second fill.
        const auto target =
            measure
                ? std::min(list_bound, edge_count + std::max<std::int64_t>(
                                                        edge_count / 16, 256))
                : edge_count;
        if (reserve_edges(target, measure)) {
          launch_rows();
        }
      }
    }
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    check_capacity = (compact || collective) && list_bound > storage_count;
    if (check_capacity) {
      if (!validation.event) {
        check_cuda(cudaEventCreateWithFlags(&validation.event,
                                            cudaEventDisableTiming));
      }
      // A measured resize and an overflow share this pinned scalar.
      h_edge_count() = 0;
    }
#endif
  }

  // Scan scratch must outlive both the recording stream and its replays.
  // A captured scan cannot borrow a transient execution space's scratch.
  void prepare_sources() {
    compact_reserve<false>(d_source_order, "compact_canonical:source_order",
                           edge_capacity);
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (scan_nodes >= nodes.total) {
        return;
      }
      std::size_t bytes = 0;
      check_cuda(cub::DeviceScan::ExclusiveSum(
          nullptr, bytes, d_source_counts.data(), d_source_row_ptr.data(),
          nodes.total, Space().cuda_stream()));
      compact_reserve<false>(d_scan, "compact_canonical:scan", bytes);
      scan_nodes = nodes.total;
    }
#endif
  }

#if defined(KOKKOS_ENABLE_CUDA)
  void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
      error->one(FLERR, "Compact canonical graph failed with CUDA error {}",
                 cudaGetErrorString(status));
    }
  }
#if defined(cudaEventRecordExternal)
  struct Validation {
    cudaEvent_t event = nullptr;
    Validation() = default;
    Validation(const Validation&) = delete;
    Validation& operator=(const Validation&) = delete;
    ~Validation() {
      if (event) {
        cudaEventDestroy(event);
      }
    }
  } validation;
#endif
#endif

 public:
  // Largest edge storage sized by the candidate total rather than by the
  // edge count read back after the fill: 1/64 of the device memory. The
  // readback holds the host until the fill ends, so the device idles while
  // the host launches the model, about 25 us per step on compute capability
  // 12.0, which is 1% of the step of a system of 150,000 atoms of the
  // smallest grade at a neighbor skin of 1 Å; the candidate storage of such a
  // system takes 0.7 GB, 0.3 GB more than storage sized by its edges.
  std::uint64_t bounded_storage_bytes() const {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<typename DeviceType::execution_space,
                                 Kokkos::Cuda>) {
      return typename DeviceType::execution_space()
                 .cuda_device_prop()
                 .totalGlobalMem /
             64;
    }
#endif
    return 0;
  }

 private:
  // Initial sizing and callers that cannot retry use the exact count.
  // The pinned copy waits only for work on the graph producer's stream.
  std::int64_t read_edge_count(const int node_count) {
    const typename DeviceType::execution_space instance;
    Kokkos::deep_copy(instance, h_edge_count,
                      Kokkos::subview(d_destination_row_ptr, node_count));
    instance.fence("compact_canonical:edge_count");
    return h_edge_count();
  }

  // The collective target already includes drift allowance. Retain at most
  // 25% excess on the model axis, independently of the physical allocation.
  // Return whether the caller must repopulate replaced graph storage.
  bool reserve_edges(const std::int64_t edge_count, bool collective = false) {
    const std::int64_t storage =
        std::max<std::int64_t>(edge_count, min_storage_edges);
    // The vector allocation is the largest individual buffer per edge.
    constexpr std::size_t max_storage =
        std::numeric_limits<std::size_t>::max() / (3 * sizeof(float));
    if (static_cast<std::uint64_t>(storage) > max_storage) {
      error->one(FLERR,
                 "Compact canonical graph exceeds addressable edge storage");
    }
    if (storage <= storage_count &&
        (collective ? storage_count <= storage + storage / 4 &&
                          storage_count <= nodes.candidates.total
                    : storage > storage_count / 2)) {
      return false;
    }
    const std::size_t required = static_cast<std::size_t>(storage);
    const std::size_t extent =
        std::min(static_cast<std::size_t>(edge_bound(storage)), max_storage);
    const bool grow = edge_capacity < required;
    if (grow) {
      release_edges();
      edge_capacity = extent;
      d_source = Kokkos::View<std::uint32_t*, DeviceType>(
          "compact_canonical:source", edge_capacity);
      d_edge_vec = Kokkos::View<float*, DeviceType>(
          "compact_canonical:edge_vec", edge_capacity * 3);
      // Fresh storage is zero, so no row of it needs clearing.
      Kokkos::deep_copy(d_fill_total, std::int64_t{0});
    }
    storage_count =
        collective ? storage
                   : static_cast<std::int64_t>(std::min(extent, edge_capacity));
    return grow;
  }

  std::optional<Space> recording_space;
  bool recording = false;
  struct Fill {
    NeighListKokkos<DeviceType>* list;
    int nall, teams, keys;
    double position_scale;
    float cutsq, key_scale, vector_scale;
    bool source_csr;
    int inum;
    const int* centers;
  } fill{};

  bool check_capacity = false;
  int scan_nodes = 0;
  Kokkos::View<unsigned char*, DeviceType> d_scan;
  Kokkos::View<std::int64_t, Kokkos::SharedHostPinnedSpace> h_edge_count;
  deepmd::CanonicalNodeBucket node_bucket;
  std::size_t edge_capacity = 0;
  // State of the single-pass fill: one status word per block of centers, in
  // an array sized by the center count, and the ticket counter. The pack
  // kernel clears both before every fill attempt.
  Kokkos::View<unsigned long long*, DeviceType> d_fill_status;
  Kokkos::View<unsigned long long*, DeviceType> d_fill_ticket;
  // Fixed-point coordinates and candidate model node of every atom, one
  // 16-byte record per atom consumed by the fill.
  Kokkos::View<int* [4], Kokkos::LayoutRight, DeviceType> d_packed;
  // The full physical count, including rows that exceeded the current
  // allocation. The next fill clamps this watermark before clearing guards.
  Kokkos::View<std::int64_t, DeviceType> d_fill_total;

  // Source counts and scatter cursors cover the full global edge range,
  // including source rows assembled from many destination rows.
  Kokkos::View<std::int64_t*, DeviceType> d_source_counts;
  Kokkos::View<std::int64_t*, DeviceType> d_source_cursor;
};

}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
