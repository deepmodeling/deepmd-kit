// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <climits>
#include <type_traits>

#include "device/nv/dpa4c/descriptor/moments.cuh"

namespace deepmd_dpa4c {

/// The `Slots` slots of the node types of a system: byte `s` of `types` holds
/// the type of slot `s`, the types in increasing order, every byte past the
/// types of the system holds 0xFF, above every type, and `count` is the
/// number of types.
template <int Slots>
struct TypeSlots {
  using Word = std::conditional_t<(Slots > 4), unsigned long long, unsigned>;
  static_assert(Slots <= static_cast<int>(sizeof(Word)),
                "a byte of the word holds the type of each slot");
  Word types = ~Word{0};
  int count = 0;
};
static_assert(32 * kTypeWords <= 0xFF,
              "every node type of the bitmap lies below the 0xFF sentinel");

/// Number of node types of a system, or zero for a launch without their
/// bitmap (see `Arguments::type_present`).
__device__ __forceinline__ int node_type_count(const Arguments& args) {
  if (args.type_present == nullptr) {
    return 0;
  }
  int count = 0;
#pragma unroll
  for (int word = 0; word < kTypeWords; ++word) {
    count += __popc(__ldg(args.type_present + word));
  }
  return count;
}

/// Whether the system of `args` holds `fewest` to `most` node types, for a
/// launch that carries their bitmap. The test reads the bitmap alone, which
/// no pairwise or single-type scan reads, so that the kernel that it retires
/// keeps the code of a kernel without it (see `retire_unless`).
__device__ __forceinline__ bool holds_types(const Arguments& args,
                                            int fewest,
                                            int most) {
  const int count = node_type_count(args);
  return count >= fewest && count <= most;
}

/// End the calling thread unless `serves` holds; `serves` is uniform over the
/// launch. The exit is a predicated instruction of inline PTX, which the
/// optimizer treats as opaque, so the scan that follows is optimized as in a
/// kernel without the test.
__device__ __forceinline__ void retire_unless(bool serves) {
  asm volatile(
      "{\n\t.reg .pred retire;\n\t"
      "setp.eq.u32 retire, %0, 0;\n\t"
      "@retire exit;\n\t}" ::"r"(static_cast<unsigned>(serves)));
}

/// The slots of the node types of a system of at most `Slots` types.
template <int Slots>
__device__ __forceinline__ TypeSlots<Slots> load_type_slots(
    const Arguments& args) {
  using Word = typename TypeSlots<Slots>::Word;
  TypeSlots<Slots> slots;
#pragma unroll
  for (int word = 0; word < kTypeWords; ++word) {
    for (unsigned bits = __ldg(args.type_present + word); bits != 0u;
         bits &= bits - 1u) {
      const Word type = 32u * word + __ffs(bits) - 1u;
      const int shift = 8 * slots.count;
      slots.types = (slots.types & ~(Word{0xFFu} << shift)) | (type << shift);
      ++slots.count;
    }
  }
  return slots;
}

/// Request the source indices of the canonical destination row `[begin, end)`
/// into L2 when the launch streams its bonds (see `Arguments::prefetch_bonds`),
/// one 128-byte line per lane of the warp from `lane`. A slotted scan reads the
/// type of the source of every edge to select its slot, so the index heads the
/// dependency chain of the slot sums as the bond vector heads that of the
/// table reads.
template <typename index_t>
__device__ __forceinline__ void prefetch_row_sources(const Arguments& args,
                                                     const index_t* edge_index,
                                                     long begin,
                                                     long end,
                                                     int lane) {
  if (args.prefetch_bonds) {
    prefetch_lines<CacheLevel::L2>(
        reinterpret_cast<const float*>(edge_index + begin),
        (end - begin) * static_cast<long>(sizeof(index_t) / sizeof(float)),
        lane, kWarpSize);
  }
}

/// Return the type in the slot, or 0xFF for an unused slot.
template <int Slots>
__device__ __forceinline__ int slot_type(const TypeSlots<Slots>& slots,
                                         int slot) {
  return static_cast<int>((slots.types >> (8 * slot)) & 0xFFu);
}

/// Slot of `type`, a node type of the system: the number of its types below
/// it.
template <int Slots>
__device__ __forceinline__ int type_slot(const TypeSlots<Slots>& slots,
                                         int type) {
  int slot = 0;
#pragma unroll
  for (int index = 1; index < Slots; ++index) {
    slot += type >= slot_type(slots, index);
  }
  return slot;
}

// === Lockstep windows ===

// Co-scheduled rows of the canonical edge scans.
//
// An edge reads one row of the radial table, and the row is served from L1
// only while the warps resident on a multiprocessor read nearby rows at the
// same time. A destination row is sorted by bond length, so a warp sweeps the
// table from short to long bonds, and warps that start their rows together
// stay in step. One warp per block lets the block scheduler stagger the
// resident warps until they read unrelated rows, and a wide table then
// streams from L2 once per edge. The scans of the wide profiles therefore
// give one block `Warps` consecutive destination rows, enough warps to fill a
// multiprocessor on its own, and realign them at bond-length intervals of
// `kLockstepWindow` with a block barrier. The narrow profiles hold their
// table in L1 under any schedule and keep blocks of independent rows, as does
// every system too small to give each multiprocessor two co-scheduled blocks,
// unless the split scans share its rows among several warps (`row_split`).
// The widths are the measured optima on disordered diamond carbon; the
// backward of the high-degree profiles needs the realignment one profile
// earlier because its edges carry more work between table reads. A spin
// profile realigns where its spin-free counterpart does, in blocks of fewer
// rows (`coscheduled_warps`).
template <int Channels, int Lmax, bool Backward>
struct Lockstep {
  static constexpr int Warps =
      Channels >= 128 || (Backward && Channels >= 64 && Lmax >= 3) ? 24 : 1;
};

/// Bond-length interval in Å between two realignments of the co-scheduled
/// rows of one block.
constexpr float kLockstepWindow = 4.0f;

/// Squared true length of the bond stored at `position`.
__device__ __forceinline__ float bond_length_squared(const float* edge_vec,
                                                     long position) {
  const float x = edge_vec[position * 3 + 0];
  const float y = edge_vec[position * 3 + 1];
  const float z = edge_vec[position * 3 + 2];
  return x * x + y * y + z * z;
}

/// End of the window that starts at `position`: the first position from there
/// on whose bond is at least as long as the window bound, or `end`. The warp
/// examines thirty-two positions at a time and answers uniformly.
__device__ __forceinline__ long window_end(long position,
                                           long end,
                                           float bound_squared,
                                           const float* edge_vec,
                                           int lane) {
  for (;;) {
    const long candidate = position + lane;
    const bool inside =
        candidate < end &&
        bond_length_squared(edge_vec, candidate) < bound_squared;
    const unsigned run = __ballot_sync(kWarpMask, inside);
    const int length = run == kWarpMask ? kWarpSize : __ffs(~run) - 1;
    position += length;
    if (length < kWarpSize) {
      return position;
    }
  }
}

/// Visit the contiguous windows of a destination row. A block of several
/// warps, one row each, walks the rows in windows of `kLockstepWindow` Å of
/// bond length (see `Lockstep`). A warp visits the bonds below the current
/// window bound and the block crosses a barrier before the next. A window
/// ends at the first position at or beyond its bound, so the windows partition
/// every row whatever its order, and the positions left after the last window
/// are visited after it. The windows stop at the one that holds `reach`, the
/// longest bond the radial table covers, so a bond beyond it, which no valid
/// graph holds, is visited after the last window as well. A warp without a row
/// passes empty bounds and joins the barriers.
///
/// The block walks the windows from the lowest that holds the first bond of
/// one of its rows to the highest that holds the last bond of one of them. A
/// warp visits the same positions in every window, whichever rows share its
/// block, when its row is sorted by bond length, as the canonical graphs of
/// LAMMPS and of the test builders are, and for any row while the table spans
/// at most two windows, as it does below a cutoff of 8 Å; at a longer cutoff
/// the windows of an unsorted row can follow from the rows that share its
/// block.
template <int Warps, typename Visit>
__device__ __forceinline__ void walk_row_windows(long begin,
                                                 long end,
                                                 int lane,
                                                 const float* edge_vec,
                                                 float reach,
                                                 const Visit& visit) {
  constexpr float width = kLockstepWindow;
  if constexpr (Warps == 1) {
    visit(begin, end);
  } else {
    __shared__ int range[2];
    if (threadIdx.x == 0) {
      range[0] = INT_MAX;
      range[1] = -1;
    }
    __syncthreads();
    constexpr float inverse_width = 1.0f / width;
    if (lane == 0 && end > begin) {
      // The bound keeps the conversion in range for any length, an infinite
      // one included.
      const float last_window = reach * inverse_width;
      const auto window_of = [&](long position) {
        return static_cast<int>(fminf(
            sqrtf(bond_length_squared(edge_vec, position)) * inverse_width,
            last_window));
      };
      atomicMin(&range[0], window_of(begin));
      atomicMax(&range[1], window_of(end - 1));
    }
    __syncthreads();
    const int first = range[0];
    const int last = range[1];
    long start = begin;
    for (int window = first; window <= last; ++window) {
      const float bound = static_cast<float>(window + 1) * width;
      const long stop = window_end(start, end, bound * bound, edge_vec, lane);
      visit(start, stop);
      start = stop;
      __syncthreads();
    }
    visit(start, end);
  }
}

/// A row shared by `Split` warps deals its positions in runs of `Groups`, one
/// run per warp in turn. Each window starts the same assignment afresh.
template <int Warps, int Groups, int Split, typename Visit>
__device__ __forceinline__ void walk_row(long begin,
                                         long end,
                                         int group,
                                         int lane,
                                         int part,
                                         const float* edge_vec,
                                         float reach,
                                         const Visit& visit) {
  const auto window = [&](long start, long stop) {
    for (long position = start + part * Groups + group; position < stop;
         position += Split * Groups) {
      visit(position);
    }
  };
  walk_row_windows<Warps>(begin, end, lane, edge_vec, reach, window);
}

/// Inactive warps borrow node zero and walk an empty interval. They must
/// participate in every synchronization before suppressing their stores.
struct ScanRow {
  int warp;
  int part;
  long node;
  bool active;
  long begin;
  long end;
};

template <int Warps, int Split>
__device__ __forceinline__ ScanRow scan_row(const Arguments& args, long block) {
  static_assert(Warps == 1 || Split == 1,
                "a block either holds several rows or shares one");
  const int warp = Warps > 1 ? threadIdx.x / kWarpSize : 0;
  const int part = Split > 1 ? threadIdx.x / kWarpSize : 0;
  const long index = block * Warps + warp;
  const bool active = index < args.node_count;
  const long node = active ? index : 0;
  const long begin = args.destination_row_ptr[node];
  return {warp,   part,  node,
          active, begin, active ? args.destination_row_ptr[node + 1] : begin};
}

template <bool Slotted, typename Index>
__device__ __forceinline__ void prefetch_row(const Arguments& args,
                                             const ScanRow& row,
                                             int lane) {
  if (row.part == 0) {
    prefetch_row_bonds(args, row.begin, row.end, lane);
    if constexpr (Slotted) {
      prefetch_row_sources(args, static_cast<const Index*>(args.edge_index),
                           row.begin, row.end, lane);
    }
  }
}

}  // namespace deepmd_dpa4c
