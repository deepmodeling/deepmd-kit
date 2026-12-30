// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <type_traits>

#include "kokkos_type.h"

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda/atomic>
#endif

namespace LAMMPS_NS {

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

// A warp holds at most 512 slots in nine bits or 768 slots in ten bits.
KOKKOS_INLINE_FUNCTION
constexpr int compact_canonical_slot_bits(int keys_per_lane) {
  return keys_per_lane > 16 ? 10 : 9;
}

// The output views are bound at launch, after any capacity growth. Each
// warp writes a disjoint row and the last center maintains the watermark.
template <class DeviceType>
struct CompactCanonicalOutput {
  using Offsets = Kokkos::View<std::int64_t*, DeviceType>;

  std::int64_t capacity;
  std::int64_t* fill_total;
  Offsets model_type, destination_row_ptr;
  Kokkos::View<std::uint32_t*, DeviceType> source;
  Kokkos::View<float*, DeviceType> edge_vec;
  Offsets source_counts;
};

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
// Copy one neighbor slot to shared memory and request a 128-byte L2
// prefetch for nearby centers. Call
// compact_canonical_await_copies to wait for this thread's copies.
__device__ __forceinline__ void compact_canonical_copy_async(
    int* destination, const int* source) {
  const unsigned address =
      static_cast<unsigned>(__cvta_generic_to_shared(destination));
  asm volatile(
      "cp.async.ca.shared.global.L2::128B [%0], [%1], 4;\n" ::"r"(address),
      "l"(source)
      : "memory");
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

// Each atomic word holds the complete state of a block. Zero is unpublished,
// a partial count is stored plus one, and the high bit marks an inclusive
// prefix in the remaining 63 bits. No other memory access is ordered by it.
using CompactCanonicalStatus =
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;
inline constexpr unsigned long long kCanonicalInclusive = 1ull << 63;

// Decoupled look-back computes the exclusive prefix. Read 32 predecessors
// at a time, nearest first, and sum through the first inclusive prefix.
__device__ __forceinline__ unsigned long long compact_canonical_look_back(
    const int block, const int lane, unsigned long long* status) {
  constexpr unsigned kFull = 0xffffffffu;
  unsigned long long prefix = 0;
  for (int base = block - 1; base >= 0;) {
    const int predecessor = base - lane;
    unsigned long long value = kCanonicalInclusive;
    if (predecessor >= 0) {
      value = CompactCanonicalStatus(status[predecessor])
                  .load(cuda::memory_order_relaxed);
    }
    const unsigned inclusive =
        __ballot_sync(kFull, (value & kCanonicalInclusive) != 0);
    const unsigned pending = __ballot_sync(kFull, value == 0ull);
    const int stop = inclusive ? __ffs(inclusive) - 1 : 31;
    const unsigned needed = stop == 31 ? kFull : ((2u << stop) - 1u);
    if (pending & needed) {
      continue;
    }
    const auto total = (value & kCanonicalInclusive)
                           ? value & ~kCanonicalInclusive
                           : value - 1ull;
    unsigned long long part = lane <= stop ? total : 0ull;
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

// Preserve every surviving key and pad the sorting network with rejected
// keys. For KS < K, compact the survivors in shared memory first. Once all
// lanes have read their candidate slots, reuse slot_atom to convert the
// sorted row from lane-major to register-major order for contiguous writes.
template <int KS, int K, class Input, class Output>
__device__ __forceinline__ void compact_canonical_finish_row(
    const Input& input,
    const Output& output,
    const std::uint32_t (&candidate_key)[K],
    const unsigned count,
    const std::int64_t prefix,
    const int lane,
    std::uint32_t* staging,
    int* slot_atom,
    const int center,
    const int mi,
    const int4 position_i) {
  constexpr unsigned kFull = 0xffffffffu;
  constexpr std::uint32_t kRejected = ~std::uint32_t{0};
  constexpr int kSlot = compact_canonical_slot_bits(K);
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
          key[k] == kRejected ? 0 : input.tag(slot_atom[jj] & NEIGHMASK);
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
    output.destination_row_ptr(mi) = prefix;
  }
  if (center == input.inum - 1) {
    const std::int64_t total = prefix + count;
    for (int m = input.tail_begin + lane; m <= input.tail_end; m += 32) {
      output.destination_row_ptr(m) = total;
    }
    // Rows the previous build filled past this build's end become guards.
    const std::int64_t end = total < output.capacity ? total : output.capacity;
    const std::int64_t used = *output.fill_total < output.capacity
                                  ? *output.fill_total
                                  : output.capacity;
    for (std::int64_t position = end + lane; position < used; position += 32) {
      output.source(position) = 0u;
      output.edge_vec(3 * position + 0) = 0.0f;
      output.edge_vec(3 * position + 1) = 0.0f;
      output.edge_vec(3 * position + 2) = 0.0f;
    }
    __syncwarp();
    if (lane == 0) {
      *output.fill_total = total;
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
                      ? compact_canonical_record(input.packed, atom[first + u])
                      : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const std::int64_t position = prefix + (first + u) * 32 + lane;
      if (atom[first + u] >= 0 && position < output.capacity) {
        output.source(position) = static_cast<std::uint32_t>(record[u].w);
        output.edge_vec(3 * position + 0) =
            compact_canonical_displacement(record[u].x, position_i.x) *
            input.vector_scale;
        output.edge_vec(3 * position + 1) =
            compact_canonical_displacement(record[u].y, position_i.y) *
            input.vector_scale;
        output.edge_vec(3 * position + 2) =
            compact_canonical_displacement(record[u].z, position_i.z) *
            input.vector_scale;
        if (input.source_csr) {
          Kokkos::atomic_fetch_add(&output.source_counts(record[u].w),
                                   std::int64_t{1});
        }
      }
    }
  }
}
#endif

// One block fills Warps consecutive centers, one warp per center. A ticket
// assigns each block its center range in model-node order. Threads stage
// the same slot across centers to coalesce reads of the neighbor list.
//
// After all warps count their survivors, the first warp publishes the
// block total, looks back over earlier tickets, then publishes the inclusive
// prefix. A block can only wait for blocks already running or finished.
// Packing clears the status words and ticket counter before each attempt.
// Rows beyond capacity contribute to the count but cannot write edge data.
//
// Sort by quantized squared distance, with 23 or 22 bits above the nine or
// ten slot bits. The largest key is reserved for rejected candidates. If
// distances tie, sort again by source atom ID before candidate slot. In a
// narrow periodic box two images can tie on both distance and ID. Only
// then does the slot determine their relative order.
//
// Each warp refreshes its own type and a strided subset of the halo types.
// The final center clears unused edges up to the previous watermark.
//
// Only a CUDA device pass compiles the body. The selection is made inside
// this function rather than around its call because nvcc orders the captures
// of an extended lambda by their first use in its body, so a body that
// differs between the host and the device pass would name a different kernel
// on each side.
template <int K, int Warps, class Input, class Output>
KOKKOS_INLINE_FUNCTION void compact_canonical_fill_row(const int rank,
                                                       const Input& input,
                                                       const Output& output) {
#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
  constexpr unsigned kFull = 0xffffffffu;
  constexpr std::uint32_t kRejected = ~std::uint32_t{0};
  constexpr int kSlot = compact_canonical_slot_bits(K);
  // Highest length level of a survivor, one below the levels the key holds.
  constexpr std::uint32_t kTopLevel = (std::uint32_t{1} << (32 - kSlot)) - 2u;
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
    block_ticket = atomicAdd(input.ticket_counter, 1ull);
  }
  __syncthreads();
  const int block = static_cast<int>(block_ticket);
  const int center = block * Warps + warp;
  const bool active = center < input.inum;
  const int i = active ? (input.centers ? input.centers[center] : center) : 0;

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
  const int atom_c =
      row_c < input.inum ? (input.centers ? input.centers[row_c] : row_c) : 0;
  const int model_c = row_c < input.inum ? input.loc2model(atom_c) : -1;
  const int listed_c = row_c < input.inum ? input.numneigh(atom_c) : 0;
  const int type_i = active ? input.type(i) : 1;
  const int candidates_c = model_c >= 0 ? listed_c : 0;
  {
    const int first_slot = rank / Warps;
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (int s = 0; s < K; ++s) {
      const int jj = first_slot + 32 * s;
      if (jj < candidates_c) {
        compact_canonical_copy_async(&slot_atom[c][jj],
                                     &input.neighbors(atom_c, jj));
      }
    }
#else
    int entry[K];
#pragma unroll
    for (int s = 0; s < K; ++s) {
      const int jj = first_slot + 32 * s;
      entry[s] = jj < candidates_c ? input.neighbors(atom_c, jj) : 0;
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
    output.model_type(mi) = input.type_map(type_i - 1);
  }
  if (active) {
    for (std::int64_t m = input.tail_begin + std::int64_t{32} * center + lane;
         m < input.tail_end; m += std::int64_t{32} * input.inum) {
      output.model_type(m) = input.type_map(input.type(input.model2loc(m)) - 1);
    }
  }
#if __CUDA_ARCH__ >= 800
  compact_canonical_await_copies();
#endif
  __syncthreads();
  const int* const row_atom = slot_atom[warp];
  const int4 position_i = compact_canonical_record(input.packed, i);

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
      record[u] = slot < candidates
                      ? compact_canonical_record(input.packed,
                                                 row_atom[slot] & NEIGHMASK)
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
      // Only distances inside the cutoff have a representable key. Reserve
      // the highest level for rejection even if the scale rounds upward.
      key[k] = kRejected;
      if (record[u].w >= 0 && length2 < input.cutsq) {
        const auto level = min(
            static_cast<std::uint32_t>(length2 * input.key_scale), kTopLevel);
        key[k] = (level << kSlot) | static_cast<std::uint32_t>(k * 32 + lane);
      }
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
    CompactCanonicalStatus word(input.status[block]);
    if (lane == 0 && block != 0) {
      word.store(static_cast<unsigned long long>(block_total) + 1ull,
                 cuda::memory_order_relaxed);
    }
    const auto prefix = compact_canonical_look_back(block, lane, input.status);
    if (lane == 0) {
      word.store(kCanonicalInclusive | (prefix + block_total),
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
  const auto finish = [&](auto width) {
    compact_canonical_finish_row<decltype(width)::value>(
        input, output, key, count, prefix, lane, staging[warp], slot_atom[warp],
        center, mi, position_i);
  };
  if (count <= 128u) {
    finish(std::integral_constant<int, 4>{});
  } else if (K > 8 && count <= 256u) {
    finish(std::integral_constant<int, 8>{});
  } else if (K <= 16 || count <= 512u) {
    finish(std::integral_constant<int, (K > 8 ? 16 : 8)>{});
  } else if constexpr (K > 16) {
    finish(std::integral_constant<int, 32>{});
  }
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
// row, in the block of league rank ``league``. The warp sorts rows of up to
// 512 positions in registers and longer rows in memory.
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

}  // namespace LAMMPS_NS
