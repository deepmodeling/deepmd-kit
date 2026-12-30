// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "compact_canonical_graph_kokkos.h"
#ifdef LMPPLUGIN
#include "canonical_binding.h"
#else
#include "deepmd/canonical_binding.h"
#endif

namespace LAMMPS_NS {

// A rebuild can replace the neighbor view and change ownership within a
// fixed model allocation. Publish these fields together before replay.
struct CompactDirectList {
  int nlocal;
  const int* neighbors;
  std::size_t ns0, ns1;
  const int* degree;
};

struct CompactDirectRefresh {
  enum { moved = 1, invalid = 2, scheduled = 4 };
  int expired, remaining;
  CompactDirectList list;
  int active;
  std::size_t overflow;
};

// The image index and the model index are different in a folded domain.
// Keep the image through both edge passes, even for a very small periodic box.
struct CompactDirectInput {
  const double* x;
  std::size_t xs0, xs1;
  const int* neighbors;
  std::size_t ns0, ns1;
  const int* degree;
  const int* type;
  const int* type_map;
  const int* owner;
  int nlocal, capacity, rows;
  int* nall;
  double limit2, outer2;
  double* reference;
  CompactDirectRefresh* refresh;
  int period;
  unsigned long long* ticket;
  unsigned long long* status;
  std::int64_t* model_type;
  std::int64_t* row_ptr;
  std::uint32_t* source;
  std::size_t source_capacity;
  int4* packed;
  double position_scale;
  int gap = 0;
  bool bucket = false;

  __host__ __device__ int owned() const { return nlocal + gap; }
  __device__ int local() const {
    return bucket ? refresh->list.nlocal : nlocal;
  }

  __host__ __device__ CompactDirectList list() const {
    return {nlocal, neighbors, ns0, ns1, degree};
  }

  __device__ int model(int i, int local) const {
    return i < local ? i : i + (owned() - local);
  }

  auto list_key() const {
    return std::tie(nlocal, neighbors, ns0, ns1, degree);
  }

  auto key() const {
    return std::make_tuple(
        x, xs0, xs1, type, type_map, owner, owned(), capacity, rows, nall,
        limit2, outer2, reference, refresh, period, ticket, status, model_type,
        row_ptr, source, source_capacity, packed, position_scale, bucket);
  }

  KOKKOS_INLINE_FUNCTION double operator()(int i, int d) const {
    return x[i * xs0 + d * xs1];
  }
  void update_direct(void* stream, deepmd::dpa4c::DirectWorkspace work) const;

  __device__ void initialize(deepmd::dpa4c::DirectWorkspace work) const {
    const int live_local = local();
    const long live = min(rows, *nall + (owned() - live_local));
    const long base = blockIdx.x * blockDim.x;
    if (base >= live) {
      return;
    }
    bool same = true;
    unsigned present[deepmd::dpa4c::NodeTypeWords::count] = {};
    const auto first = model_type[0];
    auto* force = reinterpret_cast<ulonglong2*>(work.force);
    for (long i = base + threadIdx.x; i < live; i += gridDim.x * blockDim.x) {
      const auto species = model_type[i];
      if (species < 0 || species >= work.type_count) {
        Kokkos::abort("Invalid packed direct atom type");
      }
      same &= deepmd::dpa4c::scan_node_type(species, first, present);
      static_assert(deepmd::dpa4c::DirectWorkspace::force_words == 4);
      force[i] = make_ulonglong2(0, 0);
      force[live + i] = make_ulonglong2(0, 0);
      if (i < owned()) {
        work.seed[i] = i < live_local;
      }
    }
    // The first block always contains the first species. Uniform blocks
    // can leave its bit to that block, even when other blocks are mixed.
    if (__syncthreads_and(same)) {
      if (base == 0 && threadIdx.x == 0) {
#pragma unroll
        for (int w = 0; w < deepmd::dpa4c::NodeTypeWords::count; ++w) {
          if (present[w]) {
            atomicOr(&work.words->node_types.type_present[w], present[w]);
          }
        }
      }
    } else {
      deepmd::dpa4c::publish_node_types(false, present,
                                        &work.words->node_types);
    }
  }
};

// All atoms, including ghosts, must stay within half the inner skin.
// The following filter sees one global decision through stream ordering.
template <bool Reuse>
__global__ void compact_direct_displacement(
    CompactDirectInput in, deepmd::dpa4c::EvaluationWords* words) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    *in.ticket = 0;
    *words = {};
    // An out-of-cycle displacement must never move the shared cadence.
    if (!Reuse) {
      in.refresh->expired = CompactDirectRefresh::scheduled;
    } else if (in.period && !in.refresh->overflow) {
      if (!in.refresh->remaining) {
        atomicOr(&in.refresh->expired, CompactDirectRefresh::scheduled);
        in.refresh->remaining = in.period;
      }
      --in.refresh->remaining;
    }
    in.refresh->overflow = 0;
  }
  if (i <= (in.owned() - 1) / CanonicalNeighborRow::warps) {
    in.status[i] = 0;
  }
  const int nall = *in.nall;
  const int local = in.local();
  if (i < in.rows && i < nall) {
    in.model_type[in.model(i, local)] = in.type_map[in.type[i] - 1];
  }
  bool moved = false;
  if (i < nall) {
    double d2 = 0;
    int q[3];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const double x = in(i, d);
      q[d] = compact_image_coordinate(x * in.position_scale);
      if constexpr (Reuse) {
        const double dx = x - in.reference[3 * std::size_t(i) + d];
        d2 += dx * dx;
      }
    }
    const int m = in.model(i, local);
    in.packed[m] = make_int4(q[0], q[1], q[2], in.owner ? in.owner[i] : m);
    moved = Reuse && !(d2 < in.limit2);
  }
  if (__any_sync(0xffffffffu, moved) && !(threadIdx.x & 31)) {
    atomicOr(&in.refresh->expired, CompactDirectRefresh::moved);
  }
}

// One warp scans one physical row in list order. A lane mask retains
// one decision per round. Revisit only the excess of unusually long rows.
static __global__
__launch_bounds__(CanonicalNeighborRow::threads) void compact_direct_filter(
    CompactDirectInput in, deepmd::dpa4c::DirectWorkspace work) {
  in.initialize(work);
  if (!in.refresh->expired) {
    return;
  }
  constexpr unsigned full = 0xffffffffu;
  constexpr int Warps = CanonicalNeighborRow::warps;
  constexpr int lanes = CanonicalNeighborRow::lanes;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const unsigned below = (1u << lane) - 1u;
  __shared__ int ticket;

  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       in.limit2 > 0. && i < std::size_t(*in.nall);
       i += gridDim.x * blockDim.x) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      in.reference[3 * i + d] = in(static_cast<int>(i), d);
    }
  }
  // Limit idle blocks on a hot replay. Tickets order the scan by block
  // arrival, so a block cannot wait for a predecessor that has not run.
  const auto list = in.bucket ? in.refresh->list : in.list();
  const int groups = 1 + (list.nlocal - 1) / Warps;
  for (int task = blockIdx.x; task < groups; task += gridDim.x) {
    if (threadIdx.x == 0) {
      ticket = static_cast<int>(atomicAdd(in.ticket, 1ull));
    }
    __syncthreads();
    const int block = ticket;
    const int i = block * Warps + warp;
    const int n = i < list.nlocal ? list.degree[i] : 0;
    const CanonicalNeighborRow row(in, i, n != 0);
    const auto image = [&](int k) {
      return list.neighbors[i * list.ns0 + k * list.ns1] & NEIGHMASK;
    };
    const auto retained = [&](int k) {
      if (k >= n) {
        return false;
      }
      const auto bond = row.read(in, image(k));
      return bond.squared() <= in.outer2 &&
             (!in.owner || in.owner[bond.image] >= 0);
    };
    unsigned decisions = 0;
    unsigned count = 0;
    for (int base = 0; base < n; base += lanes) {
      const bool keep = retained(base + lane);
      if (base / lanes < std::numeric_limits<unsigned>::digits) {
        decisions |= unsigned(keep) << (base / lanes);
      }
      count += __popc(__ballot_sync(full, keep));
    }
    const auto range = compact_canonical_row_range<Warps, unsigned long long>(
        block, lane, warp, count, in.status);
    auto start = range.begin;
    // All ghost and padding rows share the final edge offset. Use the
    // entire last block to fill them, including any inactive row warps.
    if (block == groups - 1) {
      const std::size_t end = range.block_end;
      if (!threadIdx.x && end > in.source_capacity) {
        in.refresh->overflow = end;
      }
      for (std::size_t m = std::size_t(list.nlocal) + threadIdx.x;
           m <= std::size_t(in.rows); m += blockDim.x) {
        in.row_ptr[m] = end < in.source_capacity ? end : in.source_capacity;
      }
    }
    if (i < list.nlocal) {
      if (lane == 0) {
        in.row_ptr[i] = start < in.source_capacity ? start : in.source_capacity;
      }
      for (int base = 0; base < n; base += lanes) {
        const int k = base + lane;
        const bool keep = base / lanes < std::numeric_limits<unsigned>::digits
                              ? decisions & 1u
                              : retained(k);
        decisions >>= 1;
        const unsigned mask = __ballot_sync(full, keep);
        if (keep) {
          const std::size_t pos = start + __popc(mask & below);
          if (pos < in.source_capacity) {
            in.source[pos] = in.model(image(k), list.nlocal);
          }
        }
        start += __popc(mask);
      }
    }
    __syncthreads();
  }
}

// Stream capture cannot allocate or construct a Kokkos execution space.
inline void CompactDirectInput::update_direct(
    void* stream, deepmd::dpa4c::DirectWorkspace work) const {
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  constexpr int threads = CanonicalNeighborRow::threads;
  const int blocks = 1 + (std::max(capacity, rows) - 1) / threads;
  const int teams =
      std::min(1024, 1 + (owned() - 1) / CanonicalNeighborRow::warps);
  const auto displacement = limit2 == 0.0 ? compact_direct_displacement<false>
                                          : compact_direct_displacement<true>;
  displacement<<<blocks, threads, 0, cuda_stream>>>(*this, work.words);
  compact_direct_filter<<<teams, threads, 0, cuda_stream>>>(*this, work);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

// The canonical node map and scan scratch serve both graph layouts. Only
// the inner list and its displacement history survive between direct calls.
template <class DeviceType>
struct CompactDirectRows {
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;
  using Space = typename DeviceType::execution_space;
  Kokkos::View<std::uint32_t*, DeviceType> source;
  Kokkos::View<double*, DeviceType> reference;
  Kokkos::View<int*, DeviceType> outer_rows;
  Kokkos::View<CompactDirectRefresh, DeviceType> refresh;
  CompactDirectInput input{};
  int owned_capacity = 0, image_capacity = 0;
  bool valid = false;
  std::uint64_t generation = 0;

  // Only a distance-sized list needs host validation. On rejection the
  // epilogue leaves the filter expired and no forces have been committed.
  bool retry() {
    CompactDirectRefresh state;
    Kokkos::deep_copy(state, refresh);
    if (!state.overflow) {
      return false;
    }
    compact_reserve(source, "compact_direct:source", state.overflow,
                    Graph::edge_bound(state.overflow));
    input.source = source.data();
    input.source_capacity = source.extent(0);
    ++generation;
    return true;
  }

  std::size_t memory_usage() const {
    return compact_view_bytes(source) + compact_view_bytes(reference) +
           compact_view_bytes(outer_rows) + compact_view_bytes(refresh);
  }

  // A migration that fits in the previous padding can reuse both captures.
  static void resize(int live, int& capacity, int slack) {
    if (capacity < live || live < capacity / 2) {
      capacity = live + std::min(NEIGHMASK - live, slack);
    }
  }

  template <class Positions, class Types>
  int prepare(Graph& graph,
              const NeighListKokkos<DeviceType>& list,
              const Neighbor& neighbor,
              const Positions& x,
              const Types& type,
              int nall,
              double cutoff,
              bool exact) {
    auto& nodes = graph.nodes;
    const int nlocal = nodes.owned;
    const bool bucket = nodes.extended;
    // The packed provider requires a complete list and an identity owner map.
    // Its matrix can bound the rows without a synchronizing count on rebuild.
    const auto limit = Space().cuda_device_prop().l2CacheSize / sizeof(int);
    const auto columns = list.d_neighbors.extent(1);
    constexpr auto max_width = std::numeric_limits<int>::max() - 32;
    if (bucket && columns && columns <= max_width &&
        columns <= limit / nlocal) {
      nodes.candidates = {int(columns), std::int64_t(nlocal) * int(columns),
                          true};
    } else {
      nodes.count_candidates(list);
      if (nodes.candidates.longest > max_width) {
        return 0;
      }
    }
    if (bucket) {
      resize(nlocal, owned_capacity, std::clamp(nlocal / 64, 64, 256));
    }
    const int owned = bucket ? owned_capacity : nlocal;
    const int gap = owned - nlocal;
    if (gap > NEIGHMASK - nall) {
      return 0;
    }
    // The gap separates the owned prefix from the physical ghost suffix.
    resize(nall + gap, image_capacity, std::min(2048, nall / 8));
    const int rows = bucket ? image_capacity : nlocal;
    if (!exact && compact_reserve(reference, "compact_direct:reference",
                                  3 * std::size_t(image_capacity))) {
      valid = false;
    }
    if (!refresh.is_allocated()) {
      refresh = decltype(refresh)("compact_direct:refresh");
    }
    graph.reserve_rows(rows, nall, false);
    const auto buffers = graph.reserve_images(
        image_capacity, 1 + (owned - 1) / CanonicalNeighborRow::warps);
    const auto degree = list.d_numneigh;
    const auto neighbors = list.d_neighbors;
    // Transpose only a strided neighbor list whose copy fits in one L2.
    std::size_t pitch = (std::size_t(nodes.candidates.longest) + 31) / 32 * 32;
    const std::size_t slots = pitch * owned;
    const bool transpose = neighbors.stride(1) != 1 && slots && slots <= limit;
    if (!transpose && outer_rows.is_allocated()) {
      Space().fence("compact_direct:retire_rows");
      outer_rows = {};
    }
    if (transpose) {
      if (outer_rows.extent(0) < slots) {
        std::size_t columns = 32;
        while (columns < pitch) {
          columns *= 2;
        }
        columns = std::min(columns, limit / owned / 32 * 32);
        compact_reserve<false>(outer_rows, "compact_direct:outer",
                               columns * owned);
        valid = false;
      }
      pitch = outer_rows.extent(0) / owned / 32 * 32;
    }

    // The operator checks the physical cutoff on every pass. The allowance
    // covers endpoint motion and coordinate rounding in the packed record.
    const double skin = exact ? 0. : 0.3 * neighbor.skin;
    const double radius = cutoff + skin + 8.0 / buffers.scale +
                          16 * std::numeric_limits<float>::epsilon() * cutoff;
    std::int64_t retained = nodes.candidates.total;
    if (!bucket &&
        std::uint64_t(retained) > graph.bounded_storage_bytes() / sizeof(int)) {
      const double bound =
          radius * radius * (1. + 16 * std::numeric_limits<double>::epsilon());
      Kokkos::parallel_reduce(
          "compact_direct:edge_count",
          Kokkos::RangePolicy<DeviceType>(0, nlocal),
          KOKKOS_LAMBDA(int i, std::int64_t& sum) {
            sum += CanonicalNeighborRow::visit<true>(i, degree(i), x, neighbors,
                                                     bound);
          },
          retained);
    }
    const auto needed = std::max<std::size_t>(3, retained);
    const auto reserved = bucket || needed <= limit ? needed + needed / 8
                                                    : Graph::edge_bound(needed);
    if (compact_reserve(source, "compact_direct:source", needed, reserved)) {
      valid = false;
    }
    // A common inner refresh keeps the ranks from taking turns filtering.
    // Every atom and image still checks the inner skin before every force.
    constexpr int period = 10;
    const CompactDirectInput next{
        x.data(),
        x.stride(0),
        x.stride(1),
        transpose ? outer_rows.data() : neighbors.data(),
        transpose ? pitch : neighbors.stride(0),
        transpose ? 1 : neighbors.stride(1),
        degree.data(),
        type.data(),
        nodes.d_type_map.data(),
        bucket ? nullptr : nodes.d_candidate_to_model.data(),
        nlocal,
        image_capacity,
        rows,
        &refresh.data()->active,
        0.25 * skin * skin,
        radius * radius,
        reference.data(),
        refresh.data(),
        period,
        buffers.ticket,
        buffers.status,
        graph.d_model_type.data(),
        graph.d_destination_row_ptr.data(),
        source.data(),
        source.extent(0),
        reinterpret_cast<int4*>(buffers.packed),
        buffers.scale,
        gap,
        bucket};
    const bool changed = next.list_key() != input.list_key();
    if (next.key() != input.key() || (!bucket && changed)) {
      ++generation;
      valid = false;
    }
    input = next;
    if (!valid || changed || nodes.refreshed) {
      if (transpose) {
        const auto table = outer_rows;
        Kokkos::parallel_for(
            "compact_direct:outer", Kokkos::RangePolicy<DeviceType>(0, nlocal),
            KOKKOS_LAMBDA(int i) {
              for (int k = 0; k < degree(i); ++k) {
                table(pitch * i + k) = neighbors(i, k);
              }
            });
      }
      // Empty owned slots need a valid type and a zero cotangent. The
      // operator ignores trailing padding in the ghost suffix.
      Kokkos::parallel_for(
          "compact_direct:invalidate",
          Kokkos::RangePolicy<DeviceType>(0, std::max(1, rows - nall)),
          KOKKOS_LAMBDA(int i) {
            if (!i) {
              next.refresh->expired = CompactDirectRefresh::invalid;
              next.refresh->remaining = 0;
              next.refresh->overflow = 0;
              next.refresh->list = next.list();
              *next.nall = nall;
            }
            if (i < gap) {
              next.model_type[nlocal + i] = next.type_map[next.type[0] - 1];
              next.packed[nlocal + i] = {};
            } else if (i < rows - nall) {
              next.model_type[nall + i] = -1;
            }
          });
      valid = true;
    }
    return rows;
  }
};

}  // namespace LAMMPS_NS
