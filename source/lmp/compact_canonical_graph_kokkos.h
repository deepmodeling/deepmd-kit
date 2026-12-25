// SPDX-License-Identifier: LGPL-3.0-or-later
// The compact canonical graph builder is available when the LAMMPS Kokkos
// package is enabled.
#ifdef LMP_KOKKOS

#ifndef LMP_COMPACT_CANONICAL_GRAPH_KOKKOS_H
#define LMP_COMPACT_CANONICAL_GRAPH_KOKKOS_H

#include <Kokkos_NestedSort.hpp>
#ifdef KOKKOS_ENABLE_CUDA
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef LMPPLUGIN
#include "canonical_graph.h"
#ifdef DEEPMD_CANONICAL_BINDING
#include "canonical_binding.h"
#include "canonical_profile.h"
#endif
#else
#include "deepmd/canonical_graph.h"
#ifdef DEEPMD_CANONICAL_BINDING
#include "deepmd/canonical_binding.h"
#include "deepmd/canonical_profile.h"
#endif
#endif

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm_kokkos.h"
#include "error.h"
#include "kokkos_type.h"
#include "neigh_list_kokkos.h"
#include "neighbor.h"
#include "pointers.h"

namespace LAMMPS_NS {

// DeePMD Kokkos models require device pointers from the CUDA execution space.
template <class DeviceType>
inline int kokkos_model_device(Error* error) {
#ifdef KOKKOS_ENABLE_CUDA
  if (std::is_same<DeviceType, LMPDeviceType>::value) {
    return Kokkos::Cuda().cuda_device();
  }
#endif
  error->all(FLERR, "DeePMD Kokkos pair styles require a CUDA execution space");
}

// A quantized distance and a candidate slot occupy one word. A LAMMPS
// tag occupies another one or two words. Preserve all three fields so
// that two images with the same distance and tag retain slot order.
template <int SlotBits>
struct CompactCanonicalWideKey {
  std::uint32_t position;
  std::int64_t tag;

  KOKKOS_INLINE_FUNCTION
  bool operator<(const CompactCanonicalWideKey& other) const {
    const auto length = position >> SlotBits;
    const auto other_length = other.position >> SlotBits;
    if (length != other_length) {
      return length < other_length;
    }
    return tag == other.tag ? position < other.position : tag < other.tag;
  }
};

template <int SlotBits>
struct CompactCanonicalOrder {
  using Key = std::conditional_t<sizeof(tagint) == 4,
                                 unsigned long long,
                                 CompactCanonicalWideKey<SlotBits>>;
  static constexpr unsigned mask = (1u << SlotBits) - 1u;

  KOKKOS_INLINE_FUNCTION
  static Key make(std::uint32_t position, tagint tag) {
    if constexpr (sizeof(tagint) == 4) {
      return (static_cast<unsigned long long>(position & ~mask) << 32) |
             (static_cast<unsigned long long>(tag) << SlotBits) |
             (position & mask);
    } else {
      return {position, tag};
    }
  }

  KOKKOS_INLINE_FUNCTION
  static std::uint32_t position(Key key) {
    if constexpr (sizeof(tagint) == 4) {
      return static_cast<std::uint32_t>(((key >> 32) & ~mask) | (key & mask));
    } else {
      return key.position;
    }
  }
};

#if defined(KOKKOS_ENABLE_CUDA)
template <class Key>
__device__ __forceinline__ Key compact_canonical_partner(Key key, int stride) {
  if constexpr (std::is_integral_v<Key>) {
    return __shfl_xor_sync(0xffffffffu, key, stride);
  } else {
    return {__shfl_xor_sync(0xffffffffu, key.position, stride),
            __shfl_xor_sync(0xffffffffu, key.tag, stride)};
  }
}

/// Arrangement of the 32 * K elements a warp holds K per lane in registers:
/// element ``k * 32 + lane`` in register ``k`` of ``lane`` (register-major),
/// or element ``lane * K + k`` (lane-major).
enum class CompactCanonicalLayout { kRegisterMajor, kLaneMajor };

// Bitonic sort of the 32 * K keys a warp holds K per lane, in the element
// order of ``Layout``. Partners whose elements differ only in the bits of the
// register index live in other registers of the same lane; the others live in
// other lanes and are exchanged by shuffle. In the register-major layout the
// five low bits of an element are those of its lane, so every stage of a
// stride below the warp width shuffles; in the lane-major layout they are the
// high bits, so only the stages of strides of at least ``K`` do, fifteen in
// all, and the network runs without shared memory or barriers in either.
// Every loop bound is a compile-time constant, which keeps the register array
// statically indexed.
template <int K, CompactCanonicalLayout Layout, typename Key>
__device__ __forceinline__ void compact_canonical_warp_sort(Key (&key)[K],
                                                            const int lane) {
  constexpr bool lane_major = Layout == CompactCanonicalLayout::kLaneMajor;
  const auto element = [lane](const int k) {
    return lane_major ? lane * K + k : k * 32 + lane;
  };
#pragma unroll
  for (int size = 2; size <= 32 * K; size <<= 1) {
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (lane_major ? stride < K : stride >= 32) {
        const int register_stride = lane_major ? stride : stride >> 5;
#pragma unroll
        for (int k = 0; k < K; ++k) {
          if ((k & register_stride) == 0) {
            const int partner = k | register_stride;
            const bool ascending = (element(k) & size) == 0;
            const Key left = key[k], right = key[partner];
            const bool exchange = (right < left) == ascending;
            key[k] = exchange ? right : left;
            key[partner] = exchange ? left : right;
          }
        }
      } else {
        const int lane_stride = lane_major ? stride / K : stride;
        const bool lower = (lane & lane_stride) == 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const Key other = compact_canonical_partner(key[k], lane_stride);
          const bool ascending = (element(k) & size) == 0;
          if ((lower == ascending) == (other < key[k])) {
            key[k] = other;
          }
        }
      }
    }
  }
}

#endif

/// Bits of the candidate slot in the sort keys of the single-pass fill that
/// keys ``K`` candidates per lane: nine for lists of up to 512 candidates and
/// ten for the widest fill, of up to 768.
template <int K>
inline constexpr int kCompactCanonicalSlotBits = K > 16 ? 10 : 9;

#if defined(KOKKOS_ENABLE_CUDA)
// Read the packed record of one atom: its fixed-point coordinates and, in the
// fourth slot, the model node it resolves to as a candidate. A record is 16
// bytes and aligned to them, so it arrives in one 128-bit load.
template <class Packed>
__device__ __forceinline__ int4 compact_canonical_record(const Packed& packed,
                                                         const int atom) {
  return __ldg(reinterpret_cast<const int4*>(&packed(atom, 0)));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Copy one word from global into shared memory without passing it through a
// register, and fetch the whole 128-byte line that holds it into L2. A line
// of the neighbor list holds one slot of 32 consecutive centers, which four
// consecutive blocks of the fill stage at about the same time, so each line
// is read from DRAM once and in one piece. The prefetch size takes PTX ISA
// 7.4, CUDA 11.4; an earlier toolkit copies the word alone. The copies of a
// thread complete at compact_canonical_await_copies.
__device__ __forceinline__ void compact_canonical_copy_async(
    int* destination, const int* source) {
  const unsigned address =
      static_cast<unsigned>(__cvta_generic_to_shared(destination));
#if CUDART_VERSION >= 11040
  asm volatile(
      "cp.async.ca.shared.global.L2::128B [%0], [%1], 4;\n" ::"r"(address),
      "l"(source)
      : "memory");
#else
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(address),
               "l"(source)
               : "memory");
#endif
}

__device__ __forceinline__ void compact_canonical_await_copies() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}
#endif

// One component of the displacement between two fixed-point coordinates, in
// fixed-point steps. A coordinate is held modulo 2^32, so the unsigned
// difference wraps to the exact displacement whenever that displacement is
// shorter than 2^31 steps, which the step of the fill guarantees for every
// candidate.
__device__ __forceinline__ float compact_canonical_displacement(const int qj,
                                                                const int qi) {
  return static_cast<float>(
      static_cast<int>(static_cast<unsigned>(qj) - static_cast<unsigned>(qi)));
}

// Each word carries both the state and its entire payload. Readers need
// atomicity only within a word, independently of other memory accesses.
using CompactCanonicalStatus =
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;

// Exclusive prefix of the published totals of every block before ``block``,
// by the decoupled look-back of a single-pass prefix scan. The warp reads the
// status words of 32 predecessors at once, nearest first, and sums the totals
// down to the nearest inclusive prefix. Zero marks an unpublished block;
// partial totals are stored plus one, and the high bit marks an inclusive
// prefix whose remaining 63 bits cover the nonnegative int64 edge axis.
__device__ __forceinline__ unsigned long long compact_canonical_look_back(
    const int block, const int lane, unsigned long long* status) {
  constexpr unsigned kFull = 0xffffffffu;
  constexpr unsigned long long kInclusive = 1ull << 63;
  unsigned long long prefix = 0;
  for (int base = block - 1; base >= 0;) {
    const int predecessor = base - lane;
    unsigned long long value = kInclusive;
    if (predecessor >= 0) {
      value = CompactCanonicalStatus(status[predecessor])
                  .load(cuda::memory_order_relaxed);
    }
    const unsigned inclusive = __ballot_sync(kFull, (value & kInclusive) != 0);
    const unsigned pending = __ballot_sync(kFull, value == 0ull);
    const int stop = inclusive ? __ffs(inclusive) - 1 : 31;
    const unsigned needed = stop == 31 ? kFull : ((2u << stop) - 1u);
    if (pending & needed) {
      continue;
    }
    unsigned long long part =
        lane <= stop
            ? ((value & kInclusive) ? value & ~kInclusive : value - 1ull)
            : 0ull;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      part += __shfl_xor_sync(kFull, part, offset);
    }
    prefix += part;
    if (inclusive) {
      break;
    }
    base -= 32;
  }
  return prefix;
}

// Order, place and emit one destination row of the single-pass build from the
// keys of its candidates, ``K`` registers per lane, of which ``count`` are
// survivors. The survivors are sorted on ``KS`` registers per lane, a power of
// two: when that is fewer than ``K``, they are first compacted through the
// warp's ``staging`` row of shared memory, and otherwise the keys stay in
// their registers and the registers past ``K`` hold rejected keys, which sort
// behind every survivor. Either way the multiset of keys, and therefore the
// sorted row, is unchanged, while the sorting network shrinks with the square
// of its depth. The network sorts in the lane-major layout, so that only its
// fifteen stages across lanes shuffle, and the sorted row returns to the
// register-major layout through ``slot_atom``, which holds the neighbor-list
// entry of every candidate slot of the row until the source atoms of the
// survivors take their place, at their positions in the row. The emitting
// stores of a warp then cover consecutive positions.
template <int KS,
          int K,
          class Tags,
          class Packed,
          class RowPointers,
          class Sources,
          class Vectors,
          class Counts>
__device__ __forceinline__ void compact_canonical_finish_row(
    const std::uint32_t (&candidate_key)[K],
    const unsigned count,
    const std::int64_t prefix,
    const int lane,
    std::uint32_t* staging,
    int* slot_atom,
    const int center,
    const int mi,
    const int4 position_i,
    const int inum,
    const int tail_begin,
    const int tail_end,
    const std::int64_t capacity,
    std::int64_t* fill_total,
    const float vector_scale,
    const Tags& tag,
    const Packed& packed,
    const RowPointers& destination_row_ptr,
    const Sources& source,
    const Vectors& edge_vec,
    const bool count_sources,
    const Counts& source_counts) {
  constexpr unsigned kFull = 0xffffffffu;
  constexpr std::uint32_t kRejected = ~std::uint32_t{0};
  constexpr int kSlot = kCompactCanonicalSlotBits<K>;
  constexpr std::uint32_t kSlotMask = (1u << kSlot) - 1u;
  constexpr auto kLaneMajor = CompactCanonicalLayout::kLaneMajor;

  // === Gather the survivors onto the sorting registers ===
  // The network sorts any arrangement of its input, so the survivors enter it
  // in the order they are gathered.
  static_assert((KS & (KS - 1)) == 0 && KS >= 4,
                "the sorting network spans 32 * KS keys, KS a power of two "
                "of at least four");
  std::uint32_t key[KS];
  if constexpr (KS >= K) {
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      key[k] = k < K ? candidate_key[k] : kRejected;
    }
  } else {
    const unsigned below = (1u << lane) - 1u;
    unsigned placed = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const bool survivor = candidate_key[k] != kRejected;
      const unsigned ballot = __ballot_sync(kFull, survivor);
      if (survivor) {
        staging[placed + __popc(ballot & below)] = candidate_key[k];
      }
      placed += __popc(ballot);
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      const unsigned position = k * 32 + lane;
      key[k] = position < count ? staging[position] : kRejected;
    }
  }
  compact_canonical_warp_sort<KS, kLaneMajor>(key, lane);

  // === Order survivors of equal quantized length by source tag ===
  // The predecessor of element ``lane * KS + k`` is the element before it in
  // the same lane, or the last element of the previous lane.
  bool tie = false;
  const std::uint32_t last_above = __shfl_up_sync(kFull, key[KS - 1], 1);
#pragma unroll
  for (int k = 0; k < KS; ++k) {
    const std::uint32_t previous =
        k > 0 ? key[k > 0 ? k - 1 : 0] : (lane == 0 ? kRejected : last_above);
    tie = tie || (key[k] != kRejected && previous != kRejected &&
                  (key[k] >> kSlot) == (previous >> kSlot));
  }
  if (__any_sync(kFull, tie)) {
    using Order = CompactCanonicalOrder<kSlot>;
    typename Order::Key wide[KS];
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      const int jj = static_cast<int>(key[k] & kSlotMask);
      const tagint rank =
          key[k] == kRejected ? 0 : tag(slot_atom[jj] & NEIGHMASK);
      wide[k] = Order::make(key[k], rank);
    }
    compact_canonical_warp_sort<KS, kLaneMajor>(wide, lane);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      key[k] = Order::position(wide[k]);
    }
  }

  // === Lay the source atoms out in the register-major order of the row ===
  // The survivors precede the rejected keys, so position ``p`` of the row
  // holds a survivor when ``p < count``. Every lane looks up the atoms of its
  // positions before any is stored over the entries, and writes them four at
  // a time: a quad that starts below ``count`` ends below ``32 * K``, inside
  // the row.
  int atom[KS];
#pragma unroll
  for (int k = 0; k < KS; ++k) {
    atom[k] =
        key[k] != kRejected ? slot_atom[key[k] & kSlotMask] & NEIGHMASK : 0;
  }
  __syncwarp();
#pragma unroll
  for (int quad = 0; quad < KS; quad += 4) {
    if (lane * KS + quad < count) {
      *reinterpret_cast<int4*>(&slot_atom[lane * KS + quad]) =
          make_int4(atom[quad], atom[quad + 1], atom[quad + 2], atom[quad + 3]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < KS; ++k) {
    const unsigned position = k * 32 + lane;
    atom[k] = position < count ? slot_atom[position] : -1;
  }

  // === Publish the row ===
  if (mi >= 0 && lane == 0) {
    destination_row_ptr(mi) = prefix;
  }
  if (center == inum - 1) {
    const std::int64_t total = prefix + count;
    for (int m = tail_begin + lane; m <= tail_end; m += 32) {
      destination_row_ptr(m) = total;
    }
    // Rows the previous build filled past this build's end become guards.
    const std::int64_t end = total < capacity ? total : capacity;
    const std::int64_t used = *fill_total < capacity ? *fill_total : capacity;
    for (std::int64_t position = end + lane; position < used; position += 32) {
      source(position) = 0u;
      edge_vec(3 * position + 0) = 0.0f;
      edge_vec(3 * position + 1) = 0.0f;
      edge_vec(3 * position + 2) = 0.0f;
    }
    __syncwarp();
    if (lane == 0) {
      *fill_total = total;
    }
  }

  // === Emit the row in key order ===
  // The records of four survivors are requested before the first of them is
  // used, as in the key pass.
  constexpr int kBatch = 4;
  static_assert(KS % kBatch == 0, "the slots split into whole batches");
#pragma unroll
  for (int first = 0; first < KS; first += kBatch) {
    int4 record[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      record[u] = atom[first + u] >= 0
                      ? compact_canonical_record(packed, atom[first + u])
                      : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const std::int64_t position = prefix + (first + u) * 32 + lane;
      if (atom[first + u] >= 0 && position < capacity) {
        source(position) = static_cast<std::uint32_t>(record[u].w);
        edge_vec(3 * position + 0) =
            compact_canonical_displacement(record[u].x, position_i.x) *
            vector_scale;
        edge_vec(3 * position + 1) =
            compact_canonical_displacement(record[u].y, position_i.y) *
            vector_scale;
        edge_vec(3 * position + 2) =
            compact_canonical_displacement(record[u].z, position_i.z) *
            vector_scale;
        if (count_sources) {
          Kokkos::atomic_fetch_add(&source_counts(record[u].w),
                                   std::int64_t{1});
        }
      }
    }
  }
}
#endif

// Fill the destination rows of ``Warps`` consecutive centers in one block of
// the single-pass build, one warp per center.
//
// The rows are laid out in model-node order, which is the order of the
// centers, so the row offset of a center is the number of edges of every
// center before it. A block takes one ticket, which orders it after every
// block that started before it, and fills the rows of the ``Warps`` centers
// that the ticket names. Consecutive centers are spatial neighbors, so the
// warps of a block gather largely the same neighbor coordinates and serve one
// another from L1.
//
// The neighbor list stores the candidates of one slot for consecutive centers
// next to each other, so the block reads the candidate entries of all its
// centers together, eight centers of a slot per 32-byte sector, into shared
// memory, where the warps read their own rows from then on. Each warp keys
// its candidates; the block sums the survivors of its centers, publishes the
// sum, and derives its offset by looking back over the published sums of the
// blocks before it. The first warp publishes the total and then the inclusive
// prefix once its own look-back closes, so a window of 32 predecessors read
// at once usually ends at an inclusive prefix. A block can wait only on
// tickets taken before its own, which belong to running or finished blocks,
// so the scan cannot deadlock.
//
// A status word is zero before publication, holds a block total plus one for
// a partial sum, or holds an inclusive prefix with bit 63 set. The packing
// kernel clears the status words and ticket counter before every fill attempt.
// Edges beyond ``capacity`` are not written; the caller compares the total
// with the capacity and repeats the build with larger arrays.
//
// The keys of up to ``32 * K`` candidates are formed in the registers of the
// warp: the squared bond length quantized to the bits above those of the
// candidate slot, 23 above nine for lists of up to 512 candidates and 22
// above ten for the widest fill, either of which resolves lengths far finer
// than any thermal displacement. A rejected candidate carries the largest key
// and sorts behind every survivor, so the sorted position of a survivor is its
// slot in the row; the survivors are sorted on the fewest registers that hold
// them. The order of the candidates in the neighbor list varies from build to
// build, and so does the order of the local atoms, so survivors of equal
// quantized length are ordered by the tag of their source atom: a row whose
// sorted keys show such a tie is sorted again with the complete tag between
// the length and the slot. Ties occur in symmetric configurations, such
// as a perfect lattice, and almost never in a thermal one. A row holds
// every tag once when the box is thicker than twice the cutoff along every
// periodic direction, as the folded node set of a single rank requires, and the
// row order, and with it the summation order of every reduction over the row,
// is then a function of the geometry and the atom tags alone, which makes the
// forces reproducible from run to run. In a thinner box, two images of one atom
// in a row tie on the tag as well and keep the order of their slots.
//
// The warps also refresh the artifact's node types, which a center writes
// for its own node and the halo nodes of the extended set take in a stride
// over the centers, and the last center keeps the edge storage past the
// physical end of the graph cleared: it zeroes the rows that the previous
// build used and this one does not, up to the watermark ``fill_total``.
//
// Only a CUDA device pass compiles the body. The selection is made inside
// this function rather than around its call because nvcc orders the captures
// of an extended lambda by their first use in its body, so a body that
// differs between the host and the device pass would name a different kernel
// on each side.
template <int K,
          int Warps,
          class Neighbors,
          class Indices,
          class ModelMap,
          class Tags,
          class Packed,
          class TypeMap,
          class RowPointers,
          class Sources,
          class Vectors,
          class Counts>
KOKKOS_INLINE_FUNCTION void compact_canonical_fill_row(
    const int rank,
    unsigned long long* ticket_counter,
    unsigned long long* status,
    const int inum,
    const int* centers,
    const int tail_begin,
    const int tail_end,
    const std::int64_t capacity,
    std::int64_t* fill_total,
    const float cutsq,
    const float key_scale,
    const float vector_scale,
    const Indices& numneigh,
    const Neighbors& neighbors,
    const ModelMap& loc2model,
    const ModelMap& model2loc,
    const Tags& tag,
    const Packed& packed,
    const Indices& type,
    const TypeMap& type_map,
    const RowPointers& model_type,
    const RowPointers& destination_row_ptr,
    const Sources& source,
    const Vectors& edge_vec,
    const bool count_sources,
    const Counts& source_counts) {
#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
  constexpr unsigned kFull = 0xffffffffu;
  constexpr std::uint32_t kRejected = ~std::uint32_t{0};
  constexpr int kSlot = kCompactCanonicalSlotBits<K>;
  // Highest length level of a survivor, one below the levels the key holds.
  constexpr std::uint32_t kTopLevel = (std::uint32_t{1} << (32 - kSlot)) - 2u;
  constexpr unsigned long long kInclusive = 1ull << 63;
  // Candidate slots of one row; the row stride adds four, which spreads the
  // stores of a warp, eight centers by four slots, over all 32 banks.
  constexpr int kSlots = 32 * K;
  constexpr int kSlotStride = kSlots + 4;

  // === Take the ticket that orders this block ===
  const int lane = rank & 31;
  const int warp = rank >> 5;
  __shared__ unsigned long long block_ticket;
  __shared__ unsigned center_count[Warps];
  __shared__ unsigned long long block_offset;
  __shared__ alignas(16) int slot_atom[Warps][kSlotStride];
  // Survivors that a sort on fewer registers than ``K`` compacts: up to 32
  // times the widest such sort.
  __shared__ std::uint32_t staging[Warps][K > 16 ? 512 : 256];
  if (rank == 0) {
    block_ticket = atomicAdd(ticket_counter, 1ull);
  }
  __syncthreads();
  const int block = static_cast<int>(block_ticket);
  const int center = block * Warps + warp;
  const bool active = center < inum;
  const int i = active ? (centers ? centers[center] : center) : 0;

  // === Stage the candidate entries of every center of the block ===
  // Thread ``rank`` stages slots ``rank / Warps + 32 s`` of center
  // ``rank % Warps``, so a warp reads one sector per slot, holding the slot
  // for all centers, and lane ``warp`` of every warp stages the warp's own
  // center, whose model node and candidate count it hands the other lanes.
  // The model nodes, the candidate counts and the center types are requested
  // together. The entries are copied as the list holds them: every reader
  // masks off the special-bond bits, and the key pass passes over the slots
  // past the candidates of its center. Every copy of a thread is in flight
  // before the first completes: on a device of compute capability 8.0 or
  // higher as asynchronous copies, which hold no registers, and otherwise as
  // loads that are all issued before the first is stored.
  static_assert(32 % Warps == 0, "a warp covers whole slots of the block");
  const int c = rank % Warps;
  const int row_c = block * Warps + c;
  const int atom_c = row_c < inum ? (centers ? centers[row_c] : row_c) : 0;
  const int model_c = row_c < inum ? loc2model(atom_c) : -1;
  const int listed_c = row_c < inum ? numneigh(atom_c) : 0;
  const int type_i = active ? type(i) : 1;
  const int candidates_c = model_c >= 0 ? listed_c : 0;
  {
    const int first_slot = rank / Warps;
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (int s = 0; s < K; ++s) {
      const int jj = first_slot + 32 * s;
      if (jj < candidates_c) {
        compact_canonical_copy_async(&slot_atom[c][jj], &neighbors(atom_c, jj));
      }
    }
#else
    int entry[K];
#pragma unroll
    for (int s = 0; s < K; ++s) {
      const int jj = first_slot + 32 * s;
      entry[s] = jj < candidates_c ? neighbors(atom_c, jj) : 0;
    }
#pragma unroll
    for (int s = 0; s < K; ++s) {
      const int jj = first_slot + 32 * s;
      if (jj < candidates_c) {
        slot_atom[c][jj] = entry[s];
      }
    }
#endif
  }
  const int mi = __shfl_sync(kFull, model_c, warp);
  const int candidates = __shfl_sync(kFull, candidates_c, warp);

  // === Refresh the node types before the staged entries are awaited ===
  if (mi >= 0 && lane == 0) {
    model_type(mi) = type_map(type_i - 1);
  }
  if (active) {
    for (std::int64_t m = tail_begin + std::int64_t{32} * center + lane;
         m < tail_end; m += std::int64_t{32} * inum) {
      model_type(m) = type_map(type(model2loc(m)) - 1);
    }
  }
#if __CUDA_ARCH__ >= 800
  compact_canonical_await_copies();
#endif
  __syncthreads();
  const int* const row_atom = slot_atom[warp];
  const int4 position_i = compact_canonical_record(packed, i);

  // === Key every candidate and count the survivors ===
  // The records of four slots are requested before the first of them is
  // used, so the gathers of a lane overlap.
  constexpr int kBatch = 4;
  static_assert(K % kBatch == 0, "the slots split into whole batches");
  std::uint32_t key[K];
  unsigned count = 0;
#pragma unroll
  for (int first_slot = 0; first_slot < K; first_slot += kBatch) {
    int4 record[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const int slot = (first_slot + u) * 32 + lane;
      record[u] = slot < candidates ? compact_canonical_record(
                                          packed, row_atom[slot] & NEIGHMASK)
                                    : make_int4(0, 0, 0, -1);
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const int k = first_slot + u;
      const float dx =
          compact_canonical_displacement(record[u].x, position_i.x);
      const float dy =
          compact_canonical_displacement(record[u].y, position_i.y);
      const float dz =
          compact_canonical_displacement(record[u].z, position_i.z);
      const float length2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      // The level of a survivor stays below the top one, whatever the
      // rounding of the scale, so that its key never equals the rejection
      // value.
      const std::uint32_t level =
          min(static_cast<std::uint32_t>(length2 * key_scale), kTopLevel);
      key[k] =
          record[u].w >= 0 && length2 < cutsq
              ? (level << kSlot) | static_cast<std::uint32_t>(k * 32 + lane)
              : kRejected;
      count += __popc(__ballot_sync(kFull, key[k] != kRejected));
    }
  }
  if (lane == 0) {
    center_count[warp] = count;
  }
  __syncthreads();
  unsigned row_offset = 0;
  unsigned block_total = 0;
#pragma unroll
  for (int w = 0; w < Warps; ++w) {
    const unsigned value = center_count[w];
    row_offset += w < warp ? value : 0u;
    block_total += value;
  }

  // === Resolve the prefix before the warps enter different sort networks ===
  // Every warp, including a partial block's inactive rows, participates in
  // the handoff. The ticket order makes all look-back dependencies acyclic.
  if (warp == 0) {
    CompactCanonicalStatus word(status[block]);
    if (lane == 0 && block != 0) {
      word.store(static_cast<unsigned long long>(block_total) + 1ull,
                 cuda::memory_order_relaxed);
    }
    const auto prefix = compact_canonical_look_back(block, lane, status);
    if (lane == 0) {
      word.store(kInclusive | (prefix + block_total),
                 cuda::memory_order_relaxed);
      block_offset = prefix;
    }
  }
  __syncthreads();
  if (!active) {
    return;
  }

  // === Place, order and emit the row on the fewest registers that hold it ===
  const std::int64_t prefix = block_offset + row_offset;
#define DEEPMD_COMPACT_CANONICAL_FINISH(KS)                                 \
  compact_canonical_finish_row<KS, K>(                                      \
      key, count, prefix, lane, staging[warp], slot_atom[warp], center, mi, \
      position_i, inum, tail_begin, tail_end, capacity, fill_total,         \
      vector_scale, tag, packed, destination_row_ptr, source, edge_vec,     \
      count_sources, source_counts)
  if (count <= 128u) {
    DEEPMD_COMPACT_CANONICAL_FINISH(4);
  } else if (K > 8 && count <= 256u) {
    DEEPMD_COMPACT_CANONICAL_FINISH(8);
  } else if (K <= 16 || count <= 512u) {
    DEEPMD_COMPACT_CANONICAL_FINISH((K > 8 ? 16 : 8));
  } else {
    if constexpr (K > 16) {
      DEEPMD_COMPACT_CANONICAL_FINISH(32);
    }
  }
#undef DEEPMD_COMPACT_CANONICAL_FINISH
#endif
}

#if defined(KOKKOS_ENABLE_CUDA)
// Sort the ``count`` distinct values of a row in place, ascending, with the
// warp holding them ``K`` per lane in registers; the slots past the row hold
// the largest value and sort behind it.
template <int K>
__device__ __forceinline__ void compact_canonical_sort_in_registers(
    std::int64_t* row, const int count, const int lane) {
  std::int64_t key[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int index = k * 32 + lane;
    key[k] = index < count ? row[index] : INT64_MAX;
  }
  compact_canonical_warp_sort<K, CompactCanonicalLayout::kRegisterMajor>(key,
                                                                         lane);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int index = k * 32 + lane;
    if (index < count) {
      row[index] = key[k];
    }
  }
}

// Sort a row too long for the registers of a warp in place, ascending, by
// odd-even transposition: ``count`` rounds of disjoint neighbour exchanges,
// which the lanes of the warp share.
__device__ inline void compact_canonical_sort_in_memory(std::int64_t* row,
                                                        const long count,
                                                        const int lane) {
  for (long round = 0; round < count; ++round) {
    for (long index = (round & 1) + 2 * lane; index + 1 < count; index += 64) {
      const std::int64_t low = row[index];
      const std::int64_t high = row[index + 1];
      if (low > high) {
        row[index] = high;
        row[index + 1] = low;
      }
    }
    __syncwarp();
  }
}
#endif

// Sort the rows of ``Warps`` consecutive nodes of the source CSR, one warp per
// row, in the block of league rank ``league``. A row of up to 512 positions,
// which holds every row of a node whose candidates the single-pass fill
// serves, is sorted in the registers of its warp; a longer one in memory.
//
// Only a CUDA device pass compiles the body, for the reason given at
// compact_canonical_fill_row.
template <int Warps, class RowPointers, class Order>
KOKKOS_INLINE_FUNCTION void compact_canonical_sort_source_rows(
    const int rank,
    const int league,
    const int node_count,
    const RowPointers& source_row_ptr,
    const Order& source_order) {
#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
  const int lane = rank & 31;
  const int node = league * Warps + (rank >> 5);
  if (node >= node_count) {
    return;
  }
  const std::int64_t begin = source_row_ptr(node);
  const std::int64_t count = source_row_ptr(node + 1) - begin;
  std::int64_t* row = source_order.data() + begin;
  if (count <= 1) {
    return;
  }
  if (count <= 128) {
    compact_canonical_sort_in_registers<4>(row, static_cast<int>(count), lane);
  } else if (count <= 256) {
    compact_canonical_sort_in_registers<8>(row, static_cast<int>(count), lane);
  } else if (count <= 512) {
    compact_canonical_sort_in_registers<16>(row, static_cast<int>(count), lane);
  } else {
    compact_canonical_sort_in_memory(row, count, lane);
  }
#endif
}

// Accelerator stream of an execution space, which a device-resident model
// evaluation is enqueued on so that it is ordered after the graph build and
// before the force scatter without a host synchronization. Spaces without a
// stream of their own yield null, which asks the model to synchronize.
template <class ExecutionSpace>
void* compact_canonical_stream(const ExecutionSpace&) {
  return nullptr;
}
#if defined(KOKKOS_ENABLE_CUDA)
inline void* compact_canonical_stream(const Kokkos::Cuda& space) {
  return space.cuda_stream();
}
#endif

// Pointers to the members of the swap plan of the Kokkos brick communication
// -- the swap count, the atom counts, partners and first ghost slot of every
// swap, and the device send lists -- which CommBrick and CommKokkos keep
// protected. Formed through this derived class, they read the plan of any
// CommKokkos; the class itself is never instantiated.
struct CompactCanonicalSwapPlan : public CommKokkos {
  static constexpr auto swap_count = &CompactCanonicalSwapPlan::nswap;
  static constexpr auto send_count = &CompactCanonicalSwapPlan::sendnum;
  static constexpr auto recv_count = &CompactCanonicalSwapPlan::recvnum;
  static constexpr auto send_rank = &CompactCanonicalSwapPlan::sendproc;
  static constexpr auto recv_rank = &CompactCanonicalSwapPlan::recvproc;
  static constexpr auto first_recv = &CompactCanonicalSwapPlan::firstrecv;
  static constexpr auto send_lists = &CompactCanonicalSwapPlan::k_sendlist;
};

template <class View>
size_t compact_view_bytes(const View& view) {
  return view.is_allocated()
             ? view.span() * sizeof(typename View::non_const_value_type)
             : 0;
}

template <class Dual>
size_t compact_dual_bytes(const Dual& view) {
  const auto host = view.view_host();
  const auto device = view.view_device();
  return compact_view_bytes(host) +
         (host.data() == device.data() ? 0 : compact_view_bytes(device));
}

// Fold of the per-atom outputs of the ghost nodes of an extended node set
// onto their owners, ``size`` values per atom, in place of the host reverse
// communication of the KOKKOS package. Wherever that package does not use its
// device path for the reverse communication of a pair -- with MPI that cannot
// address device memory, and under the classic or host settings of the pair
// communication -- it sends the values through the host and copies the whole
// per-atom arrays there and back at every call. The fold walks the swaps of
// that communication in the same order instead: the pair packs the ghost
// values of a swap on the device, only these values travel through pinned
// host buffers to the rank that owns the atoms, and the pair adds them to its
// atoms on the device. The atoms of the send list of a swap are distinct and
// each receives one addition per swap, as in the host communication, so the
// result is the same in every bit. Where the package uses its device path, or
// with a communication style other than the Kokkos brick communication, it
// communicates as it would.
//
// Besides the outputs the pair packs, the fold folds rows that the pair
// fills on the host: the centroid per-atom virial, or the outputs of the
// models of an ensemble. While it folds them the pair packs and unpacks the
// rows through ``pack_rows`` and ``unpack_rows``.
template <class DeviceType, class Buffer>
class CompactCanonicalGhostFold {
  using Value = std::remove_const_t<typename Buffer::t_dev::value_type>;

 public:
  // Fold ``rows``, ``width`` values for every local and ghost atom in atom
  // order on the host. Afterwards the rows of the local atoms hold their
  // folded values.
  template <class PairKokkos>
  void fold(Comm* comm,
            MPI_Comm world,
            PairKokkos* pair,
            std::vector<double>& rows,
            const int width) {
    if (k_rows.extent(0) < rows.size()) {
      k_rows = DAT::tdual_double_1d("compact_canonical:fold_rows", rows.size());
    }
    k_rows.modify_host();
    std::copy(rows.begin(), rows.end(), k_rows.view_host().data());
    k_rows.template sync<DeviceType>();
    row_width = width;
    fold(comm, world, pair, width);
    row_width = 0;
    k_rows.sync_host();
    std::copy_n(k_rows.view_host().data(), rows.size(), rows.begin());
  }

  // Map and fold the nine centroid components in atom order on the
  // device. LAMMPS stores only the owned tallies on the host.
  template <class PairKokkos, class NodeMap>
  void tally_centroid(Comm* comm,
                      MPI_Comm world,
                      PairKokkos* pair,
                      int local,
                      int total,
                      int nodes,
                      const NodeMap& model2loc,
                      Kokkos::View<double*, DeviceType> values,
                      double scale,
                      double** tally) {
    const std::size_t count = 9 * static_cast<std::size_t>(total);
    if (k_rows.extent(0) < count) {
      k_rows = DAT::tdual_double_1d("compact_canonical:fold_rows", count);
    }
    k_rows.clear_sync_state();
    k_rows.template modify<DeviceType>();
    auto rows = k_rows.template view<DeviceType>();
    Kokkos::deep_copy(typename DeviceType::execution_space(), rows, 0.0);
    Kokkos::parallel_for(
        "compact_canonical:centroid", Kokkos::RangePolicy<DeviceType>(0, nodes),
        KOKKOS_LAMBDA(const int m) {
          const int components[9] = {0, 4, 8, 3, 6, 7, 1, 2, 5};
          const int atom = model2loc(m);
          for (int k = 0; k < 9; ++k) {
            rows(9 * atom + k) = scale * values(9 * m + components[k]);
          }
        });
    row_width = 9;
    if (dynamic_cast<CommKokkos*>(comm) == nullptr) {
      k_rows.sync_host();
    }
    fold(comm, world, pair, row_width);
    row_width = 0;
    auto host = k_rows.view_host();
    if (k_rows.need_sync_host()) {
      const auto owned = Kokkos::make_pair(0, 9 * local);
      Kokkos::deep_copy(Kokkos::subview(host, owned),
                        Kokkos::subview(rows, owned));
    }
    k_rows.clear_sync_state();
    for (int i = 0; i < local; ++i) {
      for (int k = 0; k < 9; ++k) {
        tally[i][k] += host(9 * i + k);
      }
    }
  }

  // Whether the fold runs on rows rather than on the outputs of the pair.
  bool folds_rows() const { return row_width > 0; }

  // Pack and unpack the rows: on the host for a communication style other
  // than the Kokkos brick communication, on the device otherwise.
  int pack_rows(const int n, const int first, double* buf) const {
    const auto h_rows = k_rows.view_host();
    std::copy_n(h_rows.data() + static_cast<std::size_t>(first) * row_width,
                static_cast<std::size_t>(n) * row_width, buf);
    return n * row_width;
  }
  void unpack_rows(const int n, const int* list, const double* buf) {
    k_rows.modify_host();
    auto h_rows = k_rows.view_host();
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < row_width; ++k) {
        h_rows(static_cast<std::size_t>(list[i]) * row_width + k) +=
            buf[i * row_width + k];
      }
    }
  }
  int pack_rows(const int n, const int first, Buffer& buf) {
    auto d_buf = buf.template view<DeviceType>();
    auto d_rows = k_rows.template view<DeviceType>();
    const int width = row_width;
    Kokkos::parallel_for(
        "compact_canonical:pack_rows", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          for (int k = 0; k < width; ++k) {
            d_buf(width * i + k) = d_rows(width * (first + i) + k);
          }
        });
    return n * width;
  }
  void unpack_rows(const int n, DAT::tdual_int_1d list, Buffer& buf) {
    k_rows.template modify<DeviceType>();
    auto d_buf = buf.template view<DeviceType>();
    auto d_list = list.template view<DeviceType>();
    auto d_rows = k_rows.template view<DeviceType>();
    const int width = row_width;
    Kokkos::parallel_for(
        "compact_canonical:unpack_rows", Kokkos::RangePolicy<DeviceType>(0, n),
        KOKKOS_LAMBDA(const int i) {
          const int j = d_list(i);
          for (int k = 0; k < width; ++k) {
            d_rows(width * j + k) += d_buf(width * i + k);
          }
        });
  }

  template <class PairKokkos>
  void fold(Comm* comm, MPI_Comm world, PairKokkos* pair, const int size) {
    // The condition under which CommKokkos::reverse_comm(Pair*) takes its
    // host path for a pair whose reverse communication runs on the device;
    // LAMMPS names the flag "classic" before its 10Sep2025 release.
    auto* kokkos_comm = dynamic_cast<CommKokkos*>(comm);
#if LAMMPS_VERSION_NUMBER < 20250910
    const bool host_path =
        kokkos_comm != nullptr && kokkos_comm->reverse_pair_comm_classic;
#else
    const bool host_path =
        kokkos_comm != nullptr && kokkos_comm->reverse_pair_comm_legacy;
#endif
    if (!host_path) {
      comm->reverse_comm(pair, size);
      return;
    }
    using Plan = CompactCanonicalSwapPlan;
    const int nswap = kokkos_comm->*Plan::swap_count;
    const int* sendnum = kokkos_comm->*Plan::send_count;
    const int* recvnum = kokkos_comm->*Plan::recv_count;
    const int* sendproc = kokkos_comm->*Plan::send_rank;
    const int* recvproc = kokkos_comm->*Plan::recv_rank;
    const int* firstrecv = kokkos_comm->*Plan::first_recv;
    auto& sendlists = kokkos_comm->*Plan::send_lists;
    int capacity = 0;
    for (int iswap = 0; iswap < nswap; ++iswap) {
      capacity =
          std::max(capacity, size * std::max(sendnum[iswap], recvnum[iswap]));
    }
    reserve(capacity);
    sendlists.sync_device();
    const MPI_Datatype type =
        std::is_same<Value, float>::value ? MPI_FLOAT : MPI_DOUBLE;
    auto d_send = send.template view<DeviceType>();
    auto d_recv = recv.template view<DeviceType>();
    for (int iswap = nswap - 1; iswap >= 0; --iswap) {
      const int nsend = pair->pack_reverse_comm_kokkos(recvnum[iswap],
                                                       firstrecv[iswap], send);
      auto sendlist = Kokkos::subview(sendlists, iswap, Kokkos::ALL);
      if (sendproc[iswap] == comm->me) {
        pair->unpack_reverse_comm_kokkos(sendnum[iswap], sendlist, send);
        continue;
      }
      const int nrecv = size * sendnum[iswap];
      // A copy between views without an execution space waits for the device
      // before and after it, so the packed values are complete when sent and
      // the received ones are on the device before they are added.
      Kokkos::deep_copy(Kokkos::subview(h_send, Kokkos::make_pair(0, nsend)),
                        Kokkos::subview(d_send, Kokkos::make_pair(0, nsend)));
      MPI_Request request;
      if (sendnum[iswap] > 0) {
        MPI_Irecv(h_recv.data(), nrecv, type, sendproc[iswap], 0, world,
                  &request);
      }
      if (recvnum[iswap] > 0) {
        MPI_Send(h_send.data(), nsend, type, recvproc[iswap], 0, world);
      }
      if (sendnum[iswap] > 0) {
        MPI_Wait(&request, MPI_STATUS_IGNORE);
      }
      Kokkos::deep_copy(Kokkos::subview(d_recv, Kokkos::make_pair(0, nrecv)),
                        Kokkos::subview(h_recv, Kokkos::make_pair(0, nrecv)));
      pair->unpack_reverse_comm_kokkos(sendnum[iswap], sendlist, recv);
    }
  }

  size_t memory_usage() const {
    return compact_dual_bytes(send) + compact_dual_bytes(recv) +
           compact_dual_bytes(k_rows) + compact_view_bytes(h_send) +
           compact_view_bytes(h_recv);
  }

 private:
  void reserve(const int capacity) {
    if (static_cast<int>(send.extent(0)) >= capacity) {
      return;
    }
    send = Buffer("compact_canonical:fold_send", capacity);
    recv = Buffer("compact_canonical:fold_recv", capacity);
    h_send = Kokkos::View<Value*, Kokkos::SharedHostPinnedSpace>(
        "compact_canonical:fold_send_host", capacity);
    h_recv = Kokkos::View<Value*, Kokkos::SharedHostPinnedSpace>(
        "compact_canonical:fold_recv_host", capacity);
  }

  // The pair packs into and unpacks from the device views of the buffers;
  // only the packed values of a swap are staged in the pinned host views.
  Buffer send, recv;
  Kokkos::View<Value*, Kokkos::SharedHostPinnedSpace> h_send, h_recv;
  // The rows of a fold of rows, and their width, zero outside such a fold.
  DAT::tdual_double_1d k_rows;
  int row_width = 0;
};

// Halo exchange of the extended node set of a decomposed system, the forward
// communication of the Kokkos brick communication in model-node space
// (DP_HaloExchange) for feature exchange and reverse force accumulation.
// A single-block model uses only the reverse direction. The exchange
// gathers the send lists directly on the device when the mapping is the
// identity. Otherwise it projects each swap onto the surviving model nodes
// when the borders or membership change.
template <class DeviceType>
class CompactCanonicalHalo {
 public:
  // A collective change of model settings ends the fixed layout even if
  // the next evaluation reuses the physical neighbor list.
  void invalidate() { halo.plan_generation = 0; }

  bool shared_streams() const { return streams; }

  // Forced per-step rebuilds never reuse a border plan. Use ordered MPI
  // directly and avoid a collective snapshot and pruning on every step.
  static MPI_Comm plan_communicator(const Neighbor* neighbor, MPI_Comm world) {
    return !neighbor->dist_check && neighbor->every == 1 && neighbor->delay <= 1
               ? MPI_COMM_NULL
               : world;
  }

  // The halo exchange of the current borders of ``comm``, rebuilt when
  // ``rebuild`` is set, at the step of a neighbor list rebuild, or on the
  // first call.
  const DP_HaloExchange* plan(Comm* comm,
                              Error* error,
                              const bool rebuild,
                              MPI_Comm world = MPI_COMM_NULL,
                              NeighList* list = nullptr,
                              int nlocal = 0,
                              int nghost = 0,
                              const DAT::tdual_int_1d* loc2model = nullptr,
                              MPI_Comm images = MPI_COMM_NULL,
                              bool has_stream = false) {
    auto* kokkos_comm = dynamic_cast<CommKokkos*>(comm);
    if (kokkos_comm == nullptr) {
      error->all(FLERR,
                 "a model with further message-passing blocks exchanges the "
                 "features of ghost atoms through the swaps of the Kokkos "
                 "brick communication; use comm_style brick.");
    }
    if (!rebuild && halo.plan_generation != 0) {
      return &halo;
    }
    using Plan = CompactCanonicalSwapPlan;
    const int nswap = kokkos_comm->*Plan::swap_count;
    const int* plan_sendnum = kokkos_comm->*Plan::send_count;
    const int* plan_recvnum = kokkos_comm->*Plan::recv_count;
    const int* plan_sendproc = kokkos_comm->*Plan::send_rank;
    const int* plan_recvproc = kokkos_comm->*Plan::recv_rank;
    const int* plan_firstrecv = kokkos_comm->*Plan::first_recv;
    auto& sendlists = kokkos_comm->*Plan::send_lists;
    sendproc.assign(plan_sendproc, plan_sendproc + nswap);
    recvproc.assign(plan_recvproc, plan_recvproc + nswap);
    sendnum.assign(plan_sendnum, plan_sendnum + nswap);
    recvnum.assign(plan_recvnum, plan_recvnum + nswap);
    firstrecv.assign(plan_firstrecv, plan_firstrecv + nswap);
    std::int64_t total = 0;
    for (int iswap = 0; iswap < nswap; ++iswap) {
      total += sendnum[iswap];
    }
    if (static_cast<std::int64_t>(d_sendlist.extent(0)) < total) {
      d_sendlist =
          Kokkos::View<int*, DeviceType>("compact_canonical:halo_send", total);
    }
    int node_count = nlocal + nghost;
    if (loc2model) {
      sendlists.sync_host();
      node_count = project(sendlists.view_host(), loc2model->view_host(),
                           nlocal, images);
    } else {
      gather(sendlists);
    }
    // Ranks without any nodes skip model evaluation. Every rank still joins
    // border reconstruction, so they agree here to use ordinary point-to-point
    // swaps on such a partition. A ghost-only rank can forward rows as usual.
    int ready[] = {node_count > 0, has_stream};
    if (world != MPI_COMM_NULL) {
      MPI_Allreduce(MPI_IN_PLACE, ready, 2, MPI_INT, MPI_MIN, world);
    } else {
      ready[0] = 0;
    }
    const int collective = ready[0];
    streams = collective && ready[1];
    if (collective && list != nullptr) {
      const auto* map =
          loc2model ? loc2model->template view<DeviceType>().data() : nullptr;
      mark_candidates(list, nlocal, node_count, map);
    }
    // Replacing a builder must not reuse another plan's generation in
    // a still-live model. Only equality within a rank is significant.
    static std::atomic<std::uint64_t> generation{0};
    halo = {nswap,
            sendproc.data(),
            recvproc.data(),
            sendnum.data(),
            recvnum.data(),
            firstrecv.data(),
            d_sendlist.data(),
            ++generation,
            collective && list != nullptr ? d_required.data() : nullptr,
            collective};
    return &halo;
  }

  size_t memory_usage() const {
    return compact_view_bytes(d_sendlist) + compact_view_bytes(d_required) +
           sizeof(int) *
               (sendproc.capacity() + recvproc.capacity() + sendnum.capacity() +
                recvnum.capacity() + firstrecv.capacity());
  }

  template <class Lists>
  void gather(Lists& sendlists) {
    sendlists.sync_device();
    auto lists = sendlists.template view<DeviceType>();
    auto gathered = d_sendlist;
    std::int64_t offset = 0;
    for (int iswap = 0; iswap < static_cast<int>(sendnum.size()); ++iswap) {
      Kokkos::parallel_for(
          "compact_canonical:halo_send",
          Kokkos::RangePolicy<DeviceType>(0, sendnum[iswap]),
          KOKKOS_LAMBDA(const int i) {
            gathered(offset + i) = lists(iswap, i);
          });
      offset += sendnum[iswap];
    }
  }

  // The full LAMMPS neighbor list includes the skin and bounds every
  // destination row until the next rebuild, even as atoms and the cell move.
  // The compact graph of just the current step would omit possible sources.
  void mark_candidates(NeighList* list, int nlocal, int nall, const int* map) {
    if (d_required.extent(0) < static_cast<std::size_t>(nall)) {
      d_required = Kokkos::View<int*, DeviceType>(
          "compact_canonical:halo_required", nall);
    }
    const auto* full = static_cast<NeighListKokkos<DeviceType>*>(list);
    const auto atoms = full->d_ilist;
    const auto counts = full->d_numneigh;
    const auto neighbors = full->d_neighbors;
    const auto required = d_required;
    const int owned = firstrecv.empty() ? nall : firstrecv.front();
    Kokkos::deep_copy(typename DeviceType::execution_space(), required, 0);
    Kokkos::parallel_for(
        "compact_canonical:halo_candidates",
        Kokkos::RangePolicy<DeviceType>(0, full->inum),
        KOKKOS_LAMBDA(const int center) {
          const int i = atoms(center);
          const int row = map ? map[i] : i;
          if (row < 0) {
            return;
          }
          bool inner = true;
          for (int k = 0; k < counts(i); ++k) {
            const int j = neighbors(i, k) & NEIGHMASK;
            if (j < nlocal) {
              continue;
            }
            const int node = map ? map[j] : j;
            if (node >= owned) {
              Kokkos::atomic_exchange(&required(node), 1);
              inner = false;
            }
          }
          // A periodic image of an owned source is local even when its
          // physical neighbor slot lies beyond the owned atom prefix.
          required(row) = inner ? -1 : 0;
        });
  }

 private:
  // Every model node occupies its first physical receive position. Only the
  // receiver knows which of the sender's images it already holds. At a list
  // rebuild it returns this selection once, in the original brick order.
  // Later swaps can forward a row received under a different periodic image.
  template <class Lists, class Mapping>
  int project(const Lists& lists,
              const Mapping& map,
              int nlocal,
              MPI_Comm images) {
    auto host = Kokkos::create_mirror_view(d_sendlist);
    int next = 0;
    for (int i = 0; i < nlocal; ++i) {
      next += map(i) >= 0;
    }
    std::int64_t offset = 0;
    std::vector<unsigned char> receive, send;
    for (std::size_t s = 0; s < sendnum.size(); ++s) {
      const int first = firstrecv[s];
      firstrecv[s] = next;
      const int count = recvnum[s];
      if (images != MPI_COMM_NULL) {
        receive.resize(count);
        send.resize(sendnum[s]);
      }
      for (int i = 0; i < count; ++i) {
        const bool unique = map(first + i) == next;
        if (images != MPI_COMM_NULL) {
          receive[i] = unique;
        }
        next += unique;
      }
      recvnum[s] = next - firstrecv[s];
      if (images != MPI_COMM_NULL && (count || sendnum[s])) {
        MPI_Sendrecv(receive.data(), count, MPI_UNSIGNED_CHAR,
                     count ? recvproc[s] : MPI_PROC_NULL, 0x4450, send.data(),
                     sendnum[s], MPI_UNSIGNED_CHAR,
                     sendnum[s] ? sendproc[s] : MPI_PROC_NULL, 0x4450, images,
                     MPI_STATUS_IGNORE);
      }
      const auto begin = offset;
      for (int i = 0; i < sendnum[s]; ++i) {
        const int node = map(lists(s, i));
        if (node >= 0 && (images == MPI_COMM_NULL || send[i])) {
          host(offset++) = node;
        }
      }
      sendnum[s] = static_cast<int>(offset - begin);
    }
    if (offset) {
      const auto range = Kokkos::make_pair(std::int64_t{0}, offset);
      Kokkos::deep_copy(Kokkos::subview(d_sendlist, range),
                        Kokkos::subview(host, range));
    }
    return next;
  }

  std::vector<int> sendproc, recvproc, sendnum, recvnum, firstrecv;
  Kokkos::View<int*, DeviceType> d_sendlist, d_required;
  DP_HaloExchange halo = {};
  bool streams = false;
};

// Model requirements apply to the whole ensemble. Per-atom virials can
// additionally request a source ordering on an individual step.
struct CanonicalRequirements {
  bool reads_halo = false;
  bool source_csr = false;
  bool single_model = true;
  bool long_range = false;

  template <class Model>
  void include(const Model& model) {
    reads_halo |= model.canonical_graph_requires_halo();
    source_csr |= model.canonical_graph_requires_source_csr();
  }

  bool single_short_range() const { return single_model && !long_range; }
};

// The partition selects storage before materializing the edge list. Only
// collective plans with a common stream can consume folded force fields.
struct CanonicalDomain {
  const DP_HaloExchange* halo = nullptr;
  bool collective = false;
  bool fold = false;
  bool retry = false;

  template <class Model>
  const DP_HaloExchange* for_model(const Model& model) const {
    if (halo && !fold && !model.canonical_graph_requires_halo()) {
      return nullptr;
    }
    return halo;
  }
};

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
// The node set is the model's view of the atoms. Atom types that map to no
// model element (NULL in ``pair_coeff``) are virtual: they carry no node, so
// the surviving atoms are compacted into a contiguous node index range, which
// degenerates to the identity when no type maps to NULL. A single rank folds
// every ghost onto the local atom that owns it and works on the minimum-image
// node set, which requires the box to be thicker than twice the cutoff along
// every periodic direction. Domain decomposition instead gives every real
// ghost a node of its own -- the extended node set -- and leaves the pair
// style to fold the ghost outputs onto their owners by reverse communication.
//
// Functions that enclose extended device lambdas are public, as CUDA requires.
template <class DeviceType>
class CompactCanonicalGraphKokkos : protected Pointers {
 public:
  typedef ArrayTypes<DeviceType> AT;

  CompactCanonicalGraphKokkos(class LAMMPS* lmp)
      : Pointers(lmp),
        nloc_model(0),
        nnode_model(0),
        has_null_types(false),
        storage_count(0),
        execution_space(ExecutionSpaceFromDevice<DeviceType>::space),
        extended_nodes(false),
        edge_capacity(0) {}

  // Cache the LAMMPS type (1-based) -> model type map on the device and select
  // the node-set mode; ``extended`` gives every real ghost a node of its own.
  // The map comes from the pair style's coeff(), so this runs once the styles
  // know their model, before the first graph is built.
  void setup(const std::vector<int>& type_idx_map,
             bool extended,
             bool fold_images = false) {
    unique_sources = extended && fold_images;
    if (unique_sources && atom->map_style == Atom::MAP_NONE) {
      error->all(FLERR, "Canonical image folding requires atom_modify map yes");
    }
    cached_nlocal_ = cached_nghost_ = longest_candidates = -1;
    check_capacity = false;
    nodes_refreshed_last_build = false;
    if (d_type_map.is_allocated() && host_type_map == type_idx_map &&
        extended_nodes == extended) {
      return;
    }
    host_type_map = type_idx_map;
    mapped_types.clear();
    for (int type : type_idx_map) {
      if (type >= 0) {
        mapped_types.push_back(type);
      }
    }
    std::sort(mapped_types.begin(), mapped_types.end());
    mapped_types.erase(std::unique(mapped_types.begin(), mapped_types.end()),
                       mapped_types.end());
    extended_nodes = extended;
    has_null_types = false;
    const int ntypes = static_cast<int>(host_type_map.size());
    d_type_map =
        Kokkos::View<int*, DeviceType>("compact_canonical:type_map", ntypes);
    auto h_type_map = Kokkos::create_mirror_view(d_type_map);
    for (int t = 0; t < ntypes; ++t) {
      if (host_type_map[t] < 0) {
        has_null_types = true;  // some LAMMPS type is a virtual (NULL) atom
      }
      h_type_map(t) = host_type_map[t];
    }
    Kokkos::deep_copy(d_type_map, h_type_map);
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

  const DAT::tdual_int_1d* halo_mapping() const {
    return has_null_types || unique_sources ? &k_loc2model : nullptr;
  }

  // Local indices can change on migration, and type edits can add or remove
  // model nodes between two LAMMPS neighbor-list rebuilds.
  void refresh_nodes(bool sync_membership) {
    const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
    bool need = neighbor->ago == 0 ||
                static_cast<int>(k_loc2model.extent(0)) < nall ||
                cached_nlocal_ != nlocal || cached_nghost_ != atom->nghost;
    if (!need && has_null_types && nall > 0) {
      atomKK->sync(execution_space, TYPE_MASK);
      const auto type = atomKK->k_type.template view<DeviceType>();
      const auto map = d_type_map;
      const auto nodes = d_loc2model;
      const bool extended = extended_nodes;
      int changed = 0;
      Kokkos::parallel_reduce(
          "compact_canonical:membership",
          Kokkos::RangePolicy<DeviceType>(0, nall),
          KOKKOS_LAMBDA(int i, int& value) {
            const bool member =
                (i < nlocal || extended) && map(type(i) - 1) >= 0;
            const int mismatch = member != (nodes(i) >= 0);
            if (mismatch > value) {
              value = mismatch;
            }
          },
          Kokkos::Max<int>(changed));
      need = changed != 0;
    }
    // A local type edit changes a distributed plan even on ranks where the
    // input mapping was unchanged. Empty ranks join the same rebuild vote.
    if (sync_membership && extended_nodes && has_null_types &&
        neighbor->ago != 0) {
      int changed = need;
      MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, world);
      need = changed != 0;
    }
    nodes_refreshed_last_build = need;
    if (!need) {
      return;
    }
    if ((int)k_candidate_to_model.extent(0) < nall) {
      k_candidate_to_model =
          DAT::tdual_int_1d("compact_canonical:candidate_to_model", nall);
    }
    if ((int)k_loc2model.extent(0) < nall) {
      k_loc2model = DAT::tdual_int_1d("compact_canonical:loc2model", nall);
      k_model2loc = DAT::tdual_int_1d("compact_canonical:model2loc", nall);
    }
    atomKK->sync(Host, TAG_MASK | TYPE_MASK);
    auto h_loc2model = k_loc2model.view_host();
    auto h_model2loc = k_model2loc.view_host();
    auto h_candidate_to_model = k_candidate_to_model.view_host();
    const int* lmp_type = atom->type;
    int m = 0;
    for (int i = 0; i < nlocal; ++i) {
      if (host_type_map[lmp_type[i] - 1] >= 0) {
        h_loc2model(i) = m;
        h_model2loc(m) = i;
        ++m;
      } else {
        h_loc2model(i) = -1;
      }
      h_candidate_to_model(i) = h_loc2model(i);
    }
    nloc_model = m;
    // The atom map gives an owned slot priority over its images. For a
    // remote tag its representative is only a lookup key. The first valid
    // physical receive owns the model row, independent of the representative
    // chosen by the map. The candidate array serves as scratch until the
    // complete physical-to-model mapping is available.
    if (unique_sources) {
      for (int j = nlocal; j < nall; ++j) {
        h_candidate_to_model(j) = -1;
      }
    }
    for (int j = nlocal; j < nall; ++j) {
      if (!extended_nodes || host_type_map[lmp_type[j] - 1] < 0) {
        h_loc2model(j) = -1;
        continue;
      }
      if (unique_sources) {
        const int slot = atom->map(atom->tag[j]);
        if (slot < 0 || slot >= nall) {
          error->one(FLERR, "Missing canonical source for atom {}",
                     atom->tag[j]);
        }
        if (h_candidate_to_model(slot) >= 0) {
          h_loc2model(j) = h_candidate_to_model(slot);
          continue;
        }
        h_candidate_to_model(slot) = m;
      }
      h_loc2model(j) = m;
      h_model2loc(m) = j;
      ++m;
    }
    nnode_model = m;

    // Keep each physical image's displacement. The source gather resolves
    // its tag to a model node only once per list or membership change.
    for (int j = nlocal; j < nall; ++j) {
      const int owner = extended_nodes ? j : atom->map(atom->tag[j]);
      h_candidate_to_model(j) = owner < 0 ? -1 : h_loc2model(owner);
    }
    k_candidate_to_model.template modify<LMPHostType>();
    k_candidate_to_model.template sync<DeviceType>();
    d_candidate_to_model = k_candidate_to_model.template view<DeviceType>();
    k_loc2model.template modify<LMPHostType>();
    k_loc2model.template sync<DeviceType>();
    d_loc2model = k_loc2model.template view<DeviceType>();
    k_model2loc.template modify<LMPHostType>();
    k_model2loc.template sync<DeviceType>();
    d_model2loc = k_model2loc.template view<DeviceType>();
    cached_nlocal_ = nlocal;
    cached_nghost_ = atom->nghost;
  }

  // Scale the per-node virial into the host centroid tally in LAMMPS order.
  // In the folded graph every model row already belongs to one local atom.
  // Omitted types contribute nothing and other pair styles may have tallied
  // into the same rows.
  template <class Buffer, class PairKokkos>
  void add_atom_virials(
      const Kokkos::View<double*, DeviceType>& virial,
      const double scale,
      double** cvatom,
      CompactCanonicalGhostFold<DeviceType, Buffer>& ghost_fold,
      PairKokkos* pair) {
    const int map9[9] = {0, 4, 8, 3, 6, 7, 1, 2, 5};
    auto model2loc = k_model2loc.view_host();
    if (!extended_nodes) {
      if (nloc_model == 0) {
        return;
      }
      // Stage only active rows. Keep the pinned allocation across steps
      // and grow it only when a larger tally is requested.
      const std::size_t count = static_cast<std::size_t>(nloc_model) * 9;
      if (h_local_virial.extent(0) < count) {
        h_local_virial =
            decltype(h_local_virial)("compact_canonical:local_virial", count);
      }
      const auto rows = std::make_pair(std::size_t{0}, count);
      auto host = Kokkos::subview(h_local_virial, rows);
      Kokkos::deep_copy(host, Kokkos::subview(virial, rows));
      for (int m = 0; m < nloc_model; ++m) {
        double* row = cvatom[model2loc(m)];
        for (int k = 0; k < 9; ++k) {
          row[k] += scale * host(9 * m + map9[k]);
        }
      }
      return;
    }

    ghost_fold.tally_centroid(comm, world, pair, atom->nlocal,
                              atom->nlocal + atom->nghost, nnode_model,
                              d_model2loc, virial, scale, cvatom);
  }

  // Pair owns the host tally and may reallocate it when atom capacity grows.
  // Model energies follow the owned-atom order with NULL types omitted.
  void copy_local_energies(const Kokkos::View<double*, DeviceType>& energy,
                           double scale,
                           double* eatom) {
    const int nlocal = atom->nlocal;
    if (nlocal == 0) {
      return;
    }
    auto values = energy;
    if (nloc_model != nlocal || scale != 1.0) {
      if (d_local_energy.extent(0) < static_cast<std::size_t>(nlocal)) {
        d_local_energy = Kokkos::View<double*, DeviceType>(
            "compact_canonical:eatom", nlocal);
      }
      auto mapped = d_local_energy;
      auto loc2model = d_loc2model;
      Kokkos::parallel_for(
          "compact_canonical:map_local_energies",
          Kokkos::RangePolicy<DeviceType>(0, nlocal),
          KOKKOS_LAMBDA(const int i) {
            const int m = loc2model(i);
            mapped(i) = m < 0 ? 0.0 : scale * energy(m);
          });
      values = mapped;
    }
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
        eatom, nlocal);
    Kokkos::deep_copy(host,
                      Kokkos::subview(values, Kokkos::make_pair(0, nlocal)));
  }

  // A replicated domain retains the original candidate slots and image
  // coordinates. Its prefix of centers is followed by source-only nodes.
  struct Selection {
    typename AT::t_int_1d model2loc, candidate_to_model;
    int centers, nodes, longest;
  };

  struct CountCandidates {
    typename AT::t_int_1d ilist, numneigh, loc2model;

    KOKKOS_INLINE_FUNCTION
    void operator()(const int ii, int& longest, std::int64_t& total) const {
      const int i = ilist(ii);
      const int count = numneigh(i);
      longest = count > longest ? count : longest;
      total += loc2model(i) >= 0 ? count : 0;
    }
  };

  struct Candidates {
    int longest;
    std::int64_t total;
  };

  // Establish the entire physical node map and candidate bounds before
  // committing to edge storage. Either a single graph or a sequence of
  // replicated domains consumes this same snapshot.
  Candidates prepare(NeighListKokkos<DeviceType>* k_list,
                     bool sync_membership) {
    refresh_nodes(sync_membership);
    // The candidate lists move only with the neighbor list: their longest
    // entry selects the fill, and the candidates of the model centers bound
    // the edge count until the next rebuild.
    if (neighbor->ago == 0 || nodes_refreshed_last_build ||
        longest_candidates < 0) {
      int longest = 0;
      std::int64_t total = 0;
      Kokkos::parallel_reduce(
          "compact_canonical:candidates",
          Kokkos::RangePolicy<DeviceType>(0, k_list->inum),
          CountCandidates{k_list->d_ilist, k_list->d_numneigh, d_loc2model},
          Kokkos::Max<int>(longest), Kokkos::Sum<std::int64_t>(total));
      longest_candidates = longest;
      candidate_total = total;
    }
    return {longest_candidates, candidate_total};
  }

  // The collective policy keeps a fixed logical extent within a list
  // generation and promotes it to the Verlet bound on a rejected step.
  enum class EdgeStorage { Measured, Retry, Verlet, CollectiveRetry };

  // A local model can reuse the brick swaps solely to return force rows.
  // A per-atom virial needs the physical ghost suffix for LAMMPS reverse.
  CanonicalDomain partition(CompactCanonicalHalo<DeviceType>& exchange,
                            NeighListKokkos<DeviceType>* list,
                            const CanonicalRequirements& model,
                            bool rebuild,
                            bool stream,
                            bool atomic_virial) {
    if (!extended_nodes) {
      return {};
    }
#ifdef DEEPMD_CANONICAL_BINDING
    const bool eligible = model.single_short_range();
#else
    constexpr bool eligible = false;
#endif
    const auto group = exchange.plan_communicator(neighbor, world);
    if (!model.reads_halo &&
        (!eligible || atomic_virial || group == MPI_COMM_NULL ||
         !dynamic_cast<CommKokkos*>(comm))) {
      // A skipped step may have replaced the border layout.
      exchange.invalidate();
      return {};
    }
    CanonicalDomain domain;
    domain.halo =
        exchange.plan(comm, error, rebuild || nodes_refreshed_last_build, group,
                      list, atom->nlocal, atom->nghost, halo_mapping(),
                      unique_sources ? world : MPI_COMM_NULL, stream);
    domain.collective = stream && !model.long_range;
    const bool shared = eligible && stream && exchange.shared_streams();
    domain.fold = shared && !atomic_virial;
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    // The edge extent remains stable across intermittent atomic tallies.
    domain.retry = shared && (model.source_csr || scheduled_reuse());
#endif
    // The plan votes on empty domains and stream availability across ranks.
    // A return-only plan has no consumer when the vote fails.
    return model.reads_halo || domain.fold ? domain : CanonicalDomain{};
  }

  static EdgeStorage edge_storage(const CanonicalDomain& domain,
                                  bool independent) {
    if (domain.collective) {
      return domain.retry ? EdgeStorage::CollectiveRetry : EdgeStorage::Verlet;
    }
    return independent ? EdgeStorage::Retry : EdgeStorage::Measured;
  }

  // A buffered consumer isolates speculative results from the integrator.
  // Both force fields are contiguous triples in model-node order.
  void stage_vector(const DP_DeviceField& field,
                    Kokkos::View<double*, DeviceType> output,
                    int rows) const {
    if (!rows) {
      return;
    }
    const auto size = 3 * static_cast<std::size_t>(rows);
    const auto target =
        Kokkos::subview(output, Kokkos::make_pair(std::size_t{0}, size));
    const auto copy = [&](const auto* data) {
      using Source =
          Kokkos::View<decltype(data), DeviceType, Kokkos::MemoryUnmanaged>;
      Kokkos::deep_copy(step_space(), target, Source(data, size));
    };
    if (field.item_size == sizeof(float)) {
      copy(static_cast<const float*>(field.data));
    } else {
      copy(static_cast<const double*>(field.data));
    }
  }

  // The configured rebuild interval is common to the partition. The current
  // list age can change within a captured epoch and cannot select its layout.
  bool scheduled_reuse() const {
    return neighbor->every >= stable_steps || neighbor->delay >= stable_steps;
  }

  // Bond vectors retain the displacement to the original neighbor image,
  // converted to the length unit of the model.
  int materialize(NeighListKokkos<DeviceType>* k_list,
                  double cutoff,
                  double dist_unit_cvt_factor,
                  bool source_csr,
                  bool independent_domain = false,
                  bool defer = false,
                  EdgeStorage sizing = EdgeStorage::Measured,
                  const Selection* subset = nullptr) {
    deferred = false;
    check_capacity = false;
    fixed_extent = false;
    if (subset) {
      // Subsets share the allocation, but each model extent must fit
      // the candidate bound of its own domain.
      storage_count = 0;
      nloc_model = subset->centers;
      nnode_model = subset->nodes;
      d_model2loc = subset->model2loc;
      d_candidate_to_model = d_loc2model = subset->candidate_to_model;
      longest_candidates = subset->longest;
    }
    const auto* centers = subset ? d_model2loc.data() : nullptr;
    const int inum = subset ? nloc_model : k_list->inum;
    auto d_numneigh = k_list->d_numneigh;
    auto d_neighbors = k_list->d_neighbors;
    auto d_ilist = k_list->d_ilist;
    auto loc2model = d_loc2model;
    auto candidate_to_model = d_candidate_to_model;
    auto model2loc = d_model2loc;
    const double cutsq = cutoff * cutoff;
    const double inv_dist = 1.0 / dist_unit_cvt_factor;
    const int node_count_int = nnode_model;
    const std::size_t node_count = static_cast<std::size_t>(node_count_int);
    const int nall = atom->nlocal + atom->nghost;
    // Keep the extended-node axis stable across small changes to a domain.
    // Only the model sees the extra rows; physical neighbor construction and
    // the scatter back to LAMMPS still use the exact node count.
    const std::size_t model_rows =
        independent_domain && !source_csr && nloc_model < nnode_model
            ? node_bucket.update(node_count_int,
                                 std::numeric_limits<int>::max())
            : node_count;

    // === Node types in the artifact's index layout ===
    // The single-pass fill writes them alongside the rows; every other
    // configuration maps them here.
    atomKK->sync(execution_space, TYPE_MASK);
    auto type = atomKK->k_type.template view<DeviceType>();
    auto type_map = d_type_map;
    if (d_model_type.extent(0) < model_rows) {
      d_model_type = Kokkos::View<std::int64_t*, DeviceType>(
          "compact_canonical:model_type",
          std::max<std::size_t>(nall, model_rows));
    }
    auto model_type = d_model_type;

    atomKK->sync(execution_space, X_MASK | TAG_MASK);
    auto x = atomKK->k_x.template view<DeviceType>();
    auto tag = atomKK->k_tag.template view<DeviceType>();

    if (d_destination_row_ptr.extent(0) < model_rows + 1) {
      d_destination_row_ptr = Kokkos::View<std::int64_t*, DeviceType>(
          "compact_canonical:destination_row_ptr", model_rows + 1);
    }
    if (source_csr && d_source_row_ptr.extent(0) < model_rows + 1) {
      d_source_counts = Kokkos::View<std::int64_t*, DeviceType>(
          "compact_canonical:source_counts", model_rows);
      d_source_row_ptr = Kokkos::View<std::int64_t*, DeviceType>(
          "compact_canonical:source_row_ptr", model_rows + 1);
      d_source_cursor = Kokkos::View<std::int64_t*, DeviceType>(
          "compact_canonical:source_cursor", model_rows);
    }
    if (node_count_int == 0) {
      storage_count = 0;
      return 0;
    }
    auto destination_row_ptr = d_destination_row_ptr;
    auto source_counts = d_source_counts;

    // === Destination-major fill, one warp per center, by bond length ===
    // Every row is emitted in increasing bond length. A compressed descriptor
    // reads one radial-table interval per edge, and rows of one length order
    // make the concurrently resident warps of a multiprocessor, each scanning
    // its own center, address the same intervals at the same time, so the
    // table is served from L1 instead of being streamed from L2 once per edge.
    // In a box thicker than twice the cutoff, where a row holds every tag
    // once, the order follows from the geometry and the atom tags alone, which
    // also fixes the summation order of every destination reduction
    // independently of the neighbor list (see compact_canonical_fill_row).
    //
    // The team fill forms one sort key per survivor: the squared length
    // quantized to 16 bits, then the tag of the source atom, then the
    // candidate slot. The keys are sorted and the survivors written at
    // consecutive slots, so the dominant store stream stays coalesced; the
    // geometry of a survivor is recomputed from its slot, whose coordinates
    // the key pass has just brought into cache. The single-pass fill keys a
    // survivor by its squared length quantized to 23 bits, or 22 for lists of
    // more than 512 candidates, and its slot, and
    // orders survivors of equal quantized length by tag only in the rows that
    // hold such ties. The two orders differ.
    //
    // On a CUDA device whose candidate lists fit 768 entries, the warp of a
    // center sorts in registers and the row offsets come from the decoupled
    // look-back of compact_canonical_fill_row, so counting, offsets and the
    // fill are one pass. Every other configuration counts the rows first,
    // scans the counts, and fills from team scratch.
    constexpr int neighbor_lanes = 32;  // lanes cooperating on one center
    // Consecutive centers filled by one block of the single-pass fill: eight,
    // so that one 32-byte sector of the neighbor list holds a candidate slot
    // of every center of the block.
    constexpr int fill_warps = 8;
    static_assert(
        16 * neighbor_lanes <= (1 << kCompactCanonicalSlotBits<16>) &&
            24 * neighbor_lanes <= (1 << kCompactCanonicalSlotBits<24>),
        "the single-pass sort keys must address every candidate");
    const int key_capacity = static_cast<int>(d_neighbors.extent(1));
    if (key_capacity >= (1 << 16)) {
      error->one(FLERR,
                 "Compact canonical graph supports at most 65535 neighbor "
                 "candidates per atom");
    }
    using team_policy = Kokkos::TeamPolicy<DeviceType>;
    using member_type = typename team_policy::member_type;
    // Candidates keyed per lane by the single-pass fill: the fewest of 8, 12,
    // 16 and 24 that hold the longest list, or none when the list exceeds 24
    // per lane, which then takes the counted fill.
    const int fill_keys = longest_candidates <= 8 * neighbor_lanes    ? 8
                          : longest_candidates <= 12 * neighbor_lanes ? 12
                          : longest_candidates <= 16 * neighbor_lanes ? 16
                          : longest_candidates <= 24 * neighbor_lanes ? 24
                                                                      : 0;
    // Squared lengths quantize to the key bits above the slot: 23 or 22 bits
    // in the single-pass fill and 16 bits in the team fill.
    const int fill_slot_bits = fill_keys <= 16 ? kCompactCanonicalSlotBits<16>
                                               : kCompactCanonicalSlotBits<24>;
    const double fill_key_levels =
        static_cast<double>((1u << (32 - fill_slot_bits)) - 1u);
    const double key_scale = 65535.0 / cutsq;
    std::int64_t edge_count = 0;
    // The single-pass fill lays the rows out in the order of the centers and
    // writes the row pointer and the type of a local node from its own center,
    // so it serves a list whose centers are all the local atoms in index
    // order, `ilist(ii) == ii`, as the Kokkos neighbor lists give them, and
    // takes center `ii` for local atom `ii`; a list that leaves some out
    // (`neigh_modify include`) takes the counted fill.
    bool single_pass = false;
#if defined(KOKKOS_ENABLE_CUDA)
    single_pass =
        std::is_same_v<typename DeviceType::execution_space, Kokkos::Cuda> &&
        inum > 0 && (subset || inum == atom->nlocal) && fill_keys > 0;
#endif
    if (single_pass) {
      // === Pack every atom the fill can visit into one aligned record ===
      // The fill works on fixed-point coordinates, the low 32 bits of
      // round(x / step) for a step of 2^-position_bits length units, the
      // finest power of two for which 2^31 steps span four neighbor cutoffs.
      // The wrapped difference of two coordinates is then the exact
      // fixed-point displacement of any pair closer than four neighbor
      // cutoffs, twice the farthest a candidate drifts from its center while
      // its neighbor list is valid, so every bond vector and squared length of
      // the fill is formed in single precision from integers. A bond vector
      // carries, on top of its own single-precision rounding, the rounding of
      // its two coordinates to the step: at most one step, 1.5e-8 length
      // units at a neighbor cutoff of 8.
      const int position_bits =
          std::ilogb(std::ldexp(1.0, 29) / neighbor->cutneighmax);
      const double position_scale = std::ldexp(1.0, position_bits);
      const double step = std::ldexp(1.0, -position_bits);
      const float vector_scale = static_cast<float>(step * inv_dist);
      if ((int)d_packed.extent(0) < nall) {
        d_packed = Kokkos::View<int* [4], Kokkos::LayoutRight, DeviceType>(
            "compact_canonical:packed", nall);
      }
      // The cutoff and the key scale in squared fixed-point steps. The scale
      // derives from the rounded cutoff, which keeps every key of a squared
      // length below that cutoff within the key bits.
      const float fill_cutsq =
          static_cast<float>(cutsq * position_scale * position_scale);
      const float fill_key_scale =
          static_cast<float>(fill_key_levels / fill_cutsq);
      const int teams = (inum + fill_warps - 1) / fill_warps;
      if ((int)d_fill_status.extent(0) < teams) {
        d_fill_status = Kokkos::View<unsigned long long*, DeviceType>(
            "compact_canonical:fill_status", teams);
      }
      if (d_fill_ticket.extent(0) == 0) {
        d_fill_ticket = Kokkos::View<unsigned long long*, DeviceType>(
            "compact_canonical:fill_ticket", 1);
      }
      // Filtering a full neighbor list never increases the number of
      // candidates. A fixed extent keeps both CSR addresses and the graph
      // replay key stable even when bonds move through the cutoff.
      const auto bytes =
          edge_storage_bytes + (source_csr ? sizeof(std::int64_t) : 0);
      fixed_extent = (!source_csr || sizing == EdgeStorage::Verlet ||
                      sizing == EdgeStorage::CollectiveRetry) &&
                     static_cast<std::uint64_t>(candidate_total) <=
                         bounded_storage_bytes() / bytes;
      bool compact = false;
      bool collective = false;
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
      compact = source_csr && sizing == EdgeStorage::Retry && storage_count > 0;
      collective = fixed_extent && sizing == EdgeStorage::CollectiveRetry;
#endif
      const bool measure =
          collective && (nodes_refreshed_last_build || !storage_count);
      if ((fixed_extent && !collective) ||
          (compact && candidate_total < storage_count)) {
        // Both collective paths expose the same model axis when the
        // target reaches the list bound. Allocation slack must not change
        // the reduction schedule when an atomic virial is requested.
        reserve_edges(candidate_total, sizing == EdgeStorage::Verlet);
      } else if (!storage_count) {
        reserve_edges(0);
      }
      fill = {k_list,         nall,       teams,          fill_keys,
              position_scale, fill_cutsq, fill_key_scale, vector_scale,
              source_csr,     inum,       centers};
      // An eager producer on the caller stream leaves the model replay
      // key independent of neighbor addresses. Record the source CSR
      // only when the rebuild schedule promises a long-lived list.
      const bool scheduled = scheduled_reuse();
      const bool stable = (scheduled || neighbor->ago >= stable_steps) &&
                          !nodes_refreshed_last_build && neighbor->ago > 0;
      deferred = defer && !collective && model_rows == node_count &&
                 ((compact && scheduled) || (fixed_extent && stable));
      if (!deferred) {
        launch_rows();
        if (measure || (!fixed_extent && !compact)) {
          edge_count = read_edge_count(node_count_int);
          // Allow thermal drift without buying the model's full edge tape
          // for every candidate in the skin. Growing even an already valid
          // fill replaces the backing arrays and requires a second fill.
          const auto target =
              measure ? std::min(candidate_total,
                                 edge_count + std::max<std::int64_t>(
                                                  edge_count / 16, 256))
                      : edge_count;
          if (reserve_edges(target, measure)) {
            launch_rows();
          }
        }
      }
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
      check_capacity =
          (compact || collective) && candidate_total > storage_count;
      if (check_capacity) {
        if (!validation.event) {
          check_cuda(cudaEventCreateWithFlags(&validation.event,
                                              cudaEventDisableTiming));
        }
        // A measured resize and an overflow share this pinned scalar.
        h_edge_count() = 0;
      }
#endif
    } else {
      if (source_csr) {
        Kokkos::deep_copy(typename DeviceType::execution_space(),
                          d_source_counts, std::int64_t{0});
      }
      Kokkos::parallel_for(
          "compact_canonical:node_type",
          Kokkos::RangePolicy<DeviceType>(0, node_count_int),
          KOKKOS_LAMBDA(const int m) {
            model_type(m) = type_map(type(model2loc(m)) - 1);
          });

      // === Per-node edge count, then its prefix sum ===
      Kokkos::deep_copy(typename DeviceType::execution_space(),
                        d_destination_row_ptr, std::int64_t{0});
      Kokkos::parallel_for(
          "compact_canonical:count", Kokkos::RangePolicy<DeviceType>(0, inum),
          KOKKOS_LAMBDA(const int ii) {
            const int i = centers ? centers[ii] : d_ilist(ii);
            const int mi = loc2model(i);
            if (mi < 0) {
              return;
            }
            const double xi = x(i, 0);
            const double yi = x(i, 1);
            const double zi = x(i, 2);
            const int jnum = d_numneigh(i);
            std::int64_t count = 0;
            for (int jj = 0; jj < jnum; ++jj) {
              const int j = d_neighbors(i, jj) & NEIGHMASK;
              const int mj = candidate_to_model(j);
              if (mj < 0) {
                continue;
              }
              const double dx = x(j, 0) - xi;
              const double dy = x(j, 1) - yi;
              const double dz = x(j, 2) - zi;
              if (dx * dx + dy * dy + dz * dz < cutsq) {
                ++count;
              }
            }
            destination_row_ptr(mi) = count;
          });
      Kokkos::parallel_scan(
          "compact_canonical:destination_scan",
          Kokkos::RangePolicy<DeviceType>(0, node_count_int),
          KOKKOS_LAMBDA(const int node, std::int64_t& update,
                        const bool final) {
            const std::int64_t count = destination_row_ptr(node);
            if (final) {
              destination_row_ptr(node) = update;
            }
            update += count;
            if (final && node == node_count_int - 1) {
              destination_row_ptr(node_count_int) = update;
            }
          });
      edge_count = read_edge_count(node_count_int);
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

            const double xi = x(i, 0);
            const double yi = x(i, 1);
            const double zi = x(i, 2);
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
                const int j = d_neighbors(i, jj) & NEIGHMASK;
                if (candidate_to_model(j) >= 0) {
                  const double dx = x(j, 0) - xi;
                  const double dy = x(j, 1) - yi;
                  const double dz = x(j, 2) - zi;
                  const double length2 = dx * dx + dy * dy + dz * dz;
                  if (length2 < cutsq) {
                    const auto level =
                        static_cast<std::uint32_t>(length2 * key_scale);
                    key = Order::make((level << 16) | jj, tag(j));
                  }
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
              const int j = d_neighbors(i, jj) & NEIGHMASK;
              const int mj = candidate_to_model(j);
              const std::int64_t position = edge + slot;
              source(position) = static_cast<std::uint32_t>(mj);
              edge_vec(3 * position + 0) =
                  static_cast<float>((x(j, 0) - xi) * inv_dist);
              edge_vec(3 * position + 1) =
                  static_cast<float>((x(j, 1) - yi) * inv_dist);
              edge_vec(3 * position + 2) =
                  static_cast<float>((x(j, 2) - zi) * inv_dist);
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
    if (model_rows > node_count) {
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

  // Scan scratch must outlive both the recording stream and its replays.
  // A captured scan cannot borrow a transient execution space's scratch.
  void prepare_sources() {
    if (d_source_order.extent(0) < edge_capacity) {
      d_source_order = Kokkos::View<std::int64_t*, DeviceType>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing,
                             "compact_canonical:source_order"),
          edge_capacity);
    }
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (scan_nodes >= nnode_model) {
        return;
      }
      std::size_t bytes = 0;
      check_cuda(cub::DeviceScan::ExclusiveSum(
          nullptr, bytes, d_source_counts.data(), d_source_row_ptr.data(),
          nnode_model, Space().cuda_stream()));
      if (d_scan.extent(0) < bytes) {
        d_scan = Kokkos::View<unsigned char*, DeviceType>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing,
                               "compact_canonical:scan"),
            bytes);
      }
      scan_nodes = nnode_model;
    }
#endif
  }

  // All consumers use the destination offsets. A rejected fill publishes
  // an empty CSR before any consumer can inspect an out-of-range row.
  // Source cursor initialization shares this pass when a transpose is needed.
  template <bool WithSources>
  void publish_rows() {
    const auto space = step_space();
    const int nodes = nnode_model;
    const auto storage = storage_count;
    const auto destination = d_destination_row_ptr;
    const auto source = d_source_row_ptr;
    const auto cursor = d_source_cursor;
    const auto* total = d_fill_total.data();
    auto* overflow = h_edge_count.data();
    Kokkos::parallel_for(
        "compact_canonical:publish_rows",
        Kokkos::RangePolicy<DeviceType>(space, 0, nodes),
        KOKKOS_LAMBDA(const int node) {
          const auto count = *total;
          if (count > storage) {
            destination(node) = 0;
            if (node == 0) {
              destination(nodes) = 0;
              *overflow = count;
            }
          }
          if (WithSources) {
            if (count > storage) {
              source(node) = 0;
            }
            if (node == 0) {
              source(nodes) = count > storage ? 0 : count;
            }
            cursor(node) = source(node);
          }
        });
#if defined(KOKKOS_ENABLE_CUDA) && defined(cudaEventRecordExternal)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (check_capacity) {
        check_cuda(
            cudaEventRecordWithFlags(validation.event, space.cuda_stream(),
                                     recording_space ? cudaEventRecordExternal
                                                     : cudaEventRecordDefault));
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
    const int node_count_int = nnode_model;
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
        longest_candidates <= 16 * 32;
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
    if (collective && count > candidate_total) {
      error->one(FLERR, "Canonical edge count {} exceeds {} candidates", count,
                 candidate_total);
    }
    reserve_edges(collective ? candidate_total : count, collective);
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

  using Space = typename DeviceType::execution_space;

  // Construct the external execution space before recording any work.
  // Kokkos does not own the stream supplied by the evaluation.
  void bind_stream(void* stream) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Space, Kokkos::Cuda>) {
      if (stream) {
        recording_space.emplace(static_cast<cudaStream_t>(stream));
      } else {
        recording_space.reset();
      }
    }
#endif
  }

  Space step_space() const {
    return recording_space ? *recording_space : Space();
  }

  // Replay publishes the requested CSR views on the evaluator's stream.
  void launch_fill() {
    launch_rows();
    finish_rows(fill.source_csr);
  }

  void launch_rows() {
    constexpr int neighbor_lanes = 32;
    constexpr int fill_warps = 8;
    // The single-pass fill runs one warp per center and eight consecutive
    // centers per team. A team that keys up to twelve candidates per lane
    // stages them in about 21 KB of shared memory, so four teams, 32 warps,
    // stay resident per multiprocessor and hide the latency of the staging
    // and the gathers; one that keys sixteen takes 25 KB, and three teams, 24
    // warps, fit. Either bound holds the registers of the whole kernel at the
    // budget of its common path rather than at that of the rarely taken
    // tie-break sort. The widest fill, which keys 24, stages 41 KB, and two
    // teams fit.
    using fill_policy = Kokkos::TeamPolicy<
        DeviceType,
        Kokkos::LaunchBounds<fill_warps * neighbor_lanes, 32 / fill_warps>>;
    using wide_fill_policy = Kokkos::TeamPolicy<
        DeviceType,
        Kokkos::LaunchBounds<fill_warps * neighbor_lanes, 24 / fill_warps>>;
    using widest_fill_policy = Kokkos::TeamPolicy<
        DeviceType,
        Kokkos::LaunchBounds<fill_warps * neighbor_lanes, 16 / fill_warps>>;
    const auto space = step_space();
    auto* k_list = fill.list;
    const int nall = fill.nall;
    const int teams = fill.teams;
    const int fill_keys = fill.keys;
    const double position_scale = fill.position_scale;
    const float fill_cutsq = fill.cutsq;
    const float fill_key_scale = fill.key_scale;
    const float vector_scale = fill.vector_scale;
    const bool source_csr = fill.source_csr;
    auto x = atomKK->k_x.template view<DeviceType>();
    auto candidate_to_model = d_candidate_to_model;
    auto packed = d_packed;
    auto status = d_fill_status;
    auto ticket = d_fill_ticket;
    auto counts = d_source_counts;
    const int nodes = nnode_model;
    // Packing initializes the scan before each fill attempt, including a
    // retry after growing edge storage. Every block owns at least one
    // center, so the atom axis covers every active status word.
    Kokkos::parallel_for(
        "compact_canonical:pack",
        Kokkos::RangePolicy<DeviceType>(space, 0, nall),
        KOKKOS_LAMBDA(const int a) {
          for (int d = 0; d < 3; ++d) {
            packed(a, d) = static_cast<int>(
                static_cast<std::uint32_t>(static_cast<std::int64_t>(
                    Kokkos::nearbyint(x(a, d) * position_scale))));
          }
          packed(a, 3) = candidate_to_model(a);
          if (source_csr && a < nodes) {
            counts(a) = 0;
          }
          if (a < teams) {
            status(a) = 0ull;
          }
          if (a == 0) {
            ticket(0) = 0ull;
          }
        });
    if (fill_keys == 8) {
      fill_rows<8, fill_warps>(
          fill_policy(space, teams, fill_warps * neighbor_lanes), k_list,
          fill_cutsq, fill_key_scale, vector_scale, source_csr);
    } else if (fill_keys == 12) {
      fill_rows<12, fill_warps>(
          fill_policy(space, teams, fill_warps * neighbor_lanes), k_list,
          fill_cutsq, fill_key_scale, vector_scale, source_csr);
    } else if (fill_keys == 16) {
      fill_rows<16, fill_warps>(
          wide_fill_policy(space, teams, fill_warps * neighbor_lanes), k_list,
          fill_cutsq, fill_key_scale, vector_scale, source_csr);
    } else {
      fill_rows<24, fill_warps>(
          widest_fill_policy(space, teams, fill_warps * neighbor_lanes), k_list,
          fill_cutsq, fill_key_scale, vector_scale, source_csr);
    }
  }

  // LAMMPS can replace its force view when its ghost capacity changes.
  // Captured kernels read the current destination through a stable device
  // record. Updates precede the scatter on the same stream.
  using ForceView = std::decay_t<
      decltype(std::declval<AtomKokkos&>().k_f.template view<DeviceType>())>;

  struct ForceTarget {
    typename ForceView::value_type* data;
    std::size_t row_stride, column_stride;
    int nodes;

    KOKKOS_INLINE_FUNCTION
    auto& operator()(int i, int d) const {
      return data[i * row_stride + d * column_stride];
    }
  };

  Kokkos::View<ForceTarget, DeviceType> force_target;

  void bind_force(const ForceView& force) {
    const ForceTarget next{force.data(), force.stride(0), force.stride(1),
                           nnode_model};
    if (force_target.is_allocated() && target.data == next.data &&
        target.row_stride == next.row_stride &&
        target.column_stride == next.column_stride &&
        target.nodes == next.nodes) {
      return;
    }
    if (!force_target.is_allocated()) {
      force_target = Kokkos::View<ForceTarget, DeviceType>(
          "compact_canonical:force_target");
    }
    auto destination = force_target;
    Kokkos::parallel_for(
        "compact_canonical:bind_force", Kokkos::RangePolicy<DeviceType>(0, 1),
        KOKKOS_LAMBDA(const int) { destination() = next; });
    target = next;
  }

  // A staged consumer can still select compact tables when a stable host
  // mapping is known. No force or callback storage is required for this.
  void bind_types(DP_CanonicalStep& step) const {
    step.mapped_types = mapped_types.data();
    step.mapped_count = mapped_types.size();
  }

  // All addresses and scalar launch parameters captured outside the model.
  // The evaluator adds the canonical graph buffers and their extents.
  void prepare_step(DP_CanonicalStep& step,
                    std::vector<std::int64_t>& layout,
                    double scale,
                    const double* staged_force = nullptr) {
    layout.clear();
    append(layout, scale);
    append(layout, halo_mapping() ? d_model2loc.data() : nullptr);
    append(layout, force_target.data());
    append(layout, guarded_count());
    if (staged_force) {
      append(layout, staged_force);
    }
    if (deferred) {
      layout.push_back(static_cast<std::int64_t>(edge_capacity));
      auto x = atomKK->k_x.template view<DeviceType>();
      append(layout, x.data());
      layout.push_back(x.stride(0));
      layout.push_back(x.stride(1));
      append(layout, atomKK->k_tag.template view<DeviceType>().data());
      append(layout, atomKK->k_type.template view<DeviceType>().data());
      append(layout, d_type_map.data());
      append(layout, d_candidate_to_model.data());
      append(layout, d_loc2model.data());
      append(layout, d_model2loc.data());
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
      layout.push_back(nloc_model);
      layout.push_back(nnode_model);
      layout.push_back(fill.nall);
      layout.push_back(fill.teams);
      layout.push_back(fill.keys);
      append(layout, fill.position_scale);
      append(layout, fill.cutsq);
      append(layout, fill.key_scale);
      append(layout, fill.vector_scale);
    }
    bind_types(step);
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

  bool deferred = false;
  bool fixed_extent = false;

  // CUDA requires a named public enclosing function for an extended lambda.
  template <int K, int Warps, class Policy>
  void fill_rows(const Policy& policy,
                 NeighListKokkos<DeviceType>* list,
                 float cutsq,
                 float key_scale,
                 float vector_scale,
                 bool source_csr) {
    const int inum = fill.inum;
    const int* centers = fill.centers;
    const int tail_begin = nloc_model;
    const int tail_end = nnode_model;
    const auto capacity = static_cast<std::int64_t>(edge_capacity);
    auto numneigh = list->d_numneigh;
    auto neighbors = list->d_neighbors;
    auto loc2model = d_loc2model;
    auto model2loc = d_model2loc;
    auto tag = atomKK->k_tag.template view<DeviceType>();
    auto type = atomKK->k_type.template view<DeviceType>();
    auto packed = d_packed;
    auto type_map = d_type_map;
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
          compact_canonical_fill_row<K, Warps>(
              team.team_rank(), ticket_counter, status, inum, centers,
              tail_begin, tail_end, capacity, fill_total, cutsq, key_scale,
              vector_scale, numneigh, neighbors, loc2model, model2loc, tag,
              packed, type, type_map, model_type, destination_row_ptr, source,
              edge_vec, source_csr, source_counts);
        });
  }

  bool nodes_refreshed_last_build = false;

  size_t memory_usage() const {
    return host_type_map.capacity() * sizeof(int) +
           compact_dual_bytes(k_loc2model) + compact_dual_bytes(k_model2loc) +
           compact_dual_bytes(k_candidate_to_model) +
           compact_view_bytes(d_type_map) + compact_view_bytes(d_model_type) +
           compact_view_bytes(d_source) + compact_view_bytes(d_edge_vec) +
           compact_view_bytes(d_destination_row_ptr) +
           compact_view_bytes(d_source_row_ptr) +
           compact_view_bytes(d_source_order) + compact_view_bytes(d_scan) +
           compact_view_bytes(h_edge_count) +
           compact_view_bytes(h_local_virial) +
           compact_view_bytes(d_local_energy) + compact_view_bytes(d_packed) +
           compact_view_bytes(d_fill_status) +
           compact_view_bytes(d_fill_ticket) +
           compact_view_bytes(d_fill_total) +
           compact_view_bytes(d_source_counts) +
           compact_view_bytes(d_source_cursor);
  }

  // === Node set, valid after refresh_nodes() ===
  int nloc_model;   // real local model nodes; the energy is summed over these
  int nnode_model;  // total model nodes (== nloc_model folded; + ghost
                    // extended)
  bool has_null_types;  // some LAMMPS type maps to no model element
  bool unique_sources = false;
  // LAMMPS type (1-based) -> model type, resident on the device.
  Kokkos::View<int*, DeviceType> d_type_map;
  DAT::tdual_int_1d k_model2loc;      // (nall) model node index -> atom index
  typename AT::t_int_1d d_loc2model;  // (nall) atom -> model node index, or -1
  typename AT::t_int_1d d_model2loc;
  // (nall) candidate atom -> model node index, or -1, with a ghost already
  // folded onto its owner when the node set is not extended.
  typename AT::t_int_1d d_candidate_to_model;

  // === Compact canonical artifact, valid after build() ===
  // The model sees a stable prefix of the backing arrays. The prefix holds
  // at least two rows, as the traced program requires. Between the physical
  // CSR end and this extent are guards with zero bond vector on node zero.
  std::int64_t storage_count;
  Kokkos::View<std::int64_t*, DeviceType> d_model_type;  // (nnode_model)
  // Source model nodes take 32 bits, since the local and ghost atoms of a rank
  // stay below 2^31; edge positions and row pointers are 64-bit.
  Kokkos::View<std::uint32_t*, DeviceType> d_source;  // (storage_count)
  Kokkos::View<float*, DeviceType> d_edge_vec;        // (3 * storage_count)
  Kokkos::View<std::int64_t*, DeviceType> d_destination_row_ptr;
  // Source-major CSR, current only after a build() that asked for it.
  Kokkos::View<std::int64_t*, DeviceType> d_source_row_ptr;
  Kokkos::View<std::int64_t*, DeviceType> d_source_order;

 private:
  bool check_capacity = false;
  int scan_nodes = 0;
  Kokkos::View<unsigned char*, DeviceType> d_scan;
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
  std::vector<std::int64_t> mapped_types;
  ForceTarget target{};
  std::optional<Space> recording_space;
  struct Fill {
    NeighListKokkos<DeviceType>* list;
    int nall, teams, keys;
    double position_scale;
    float cutsq, key_scale, vector_scale;
    bool source_csr;
    int inum;
    const int* centers;
  } fill{};

  static constexpr int stable_steps = 128;
  // Shortest edge axis the traced program accepts.
  static constexpr std::int64_t min_storage_edges = 2;
  // Bytes of edge storage per edge: one source index and one bond vector.
  static constexpr std::uint64_t edge_storage_bytes =
      sizeof(std::uint32_t) + 3 * sizeof(float);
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
                          storage_count <= candidate_total
                    : storage > storage_count / 2)) {
      return false;
    }
    const std::size_t required = static_cast<std::size_t>(storage);
    const std::size_t extent =
        std::min(required + required / 256 + 64, max_storage);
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

  ExecutionSpace execution_space;
  Kokkos::View<std::int64_t, Kokkos::SharedHostPinnedSpace> h_edge_count;
  Kokkos::View<double*, DeviceType> d_local_energy;
  Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> h_local_virial;
  std::vector<int> host_type_map;
  bool extended_nodes;
  deepmd::CanonicalNodeBucket node_bucket;
  std::size_t edge_capacity;
  // Longest candidate list of the current neighbor list, or -1 before the
  // first build, and the candidates of all model centers.
  int cached_nlocal_ = -1, cached_nghost_ = -1;
  int longest_candidates = -1;
  std::int64_t candidate_total = 0;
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

  DAT::tdual_int_1d k_loc2model;
  DAT::tdual_int_1d k_candidate_to_model;
  // Source counts and scatter cursors cover the full global edge range,
  // including source rows assembled from many destination rows.
  Kokkos::View<std::int64_t*, DeviceType> d_source_counts;
  Kokkos::View<std::int64_t*, DeviceType> d_source_cursor;
};

// A submission binds only metadata backed by this exact CSR and halo.
// All ranks close a speculative attempt with the same validation vote.
template <class DeviceType>
class CanonicalHaloBindings {
  using Graph = CompactCanonicalGraphKokkos<DeviceType>;

 public:
  CanonicalHaloBindings(Graph& graph,
                        const CanonicalDomain& domain,
                        MPI_Comm world,
                        std::int64_t row_bound,
                        bool fixed)
#ifdef DEEPMD_CANONICAL_BINDING
      : graph_(graph),
        world_(world),
        validation_(this, vote)
#endif
  {
#ifdef DEEPMD_CANONICAL_BINDING
    if (row_bound) {
      bound_.emplace(graph.d_destination_row_ptr.data(), row_bound);
    }
    const auto* halo = domain.halo;
    if (!halo) {
      return;
    }
    if (halo->d_required && graph.nloc_model > 0) {
      interior_.emplace(halo->d_required, graph.nloc_model);
    }
    if (domain.collective && halo->collective && graph.fixed_extent && fixed) {
      epoch_.emplace(halo, halo->plan_generation);
    }
    if (domain.fold) {
      fold_.emplace(halo, true);
    }
    if (domain.retry) {
      retry_.emplace(halo, &validation_);
    }
#endif
  }

  bool repeat() {
#ifdef DEEPMD_CANONICAL_BINDING
    if (retry_ && validation_.overflow()) {
      epoch_.reset();
      graph_.retry(true);
      validation_.repeat();
      return true;
    }
#endif
    return false;
  }

 private:
#ifdef DEEPMD_CANONICAL_BINDING
  static bool vote(void* context, bool complete) {
    auto& self = *static_cast<CanonicalHaloBindings*>(context);
    int overflow = self.graph_.overflow(complete);
    MPI_Allreduce(MPI_IN_PLACE, &overflow, 1, MPI_INT, MPI_LOR, self.world_);
    return overflow != 0;
  }

  Graph& graph_;
  MPI_Comm world_;
  deepmd::CanonicalRetry validation_;
  std::optional<deepmd::CanonicalRowBound> bound_;
  std::optional<deepmd::CanonicalInterior> interior_;
  std::optional<deepmd::CanonicalHaloEpoch> epoch_;
  std::optional<deepmd::CanonicalForceFold> fold_;
  std::optional<deepmd::CanonicalRetry::Binding> retry_;
#endif
};

}  // namespace LAMMPS_NS

#endif

#endif  // LMP_KOKKOS
