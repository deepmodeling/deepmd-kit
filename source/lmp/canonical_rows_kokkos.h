// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kokkos_type.h"

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda/atomic>
#endif

namespace LAMMPS_NS {

// A neighbor slot names a physical image, even when several images share
// one model row. Form displacements before mapping the endpoint to its owner.
struct CanonicalNeighborRow {
  // Eight adjacent centers share a 32-byte sector of neighbor indices.
  static constexpr int lanes = 32;
  static constexpr int warps = 32 / sizeof(int);
  static constexpr int threads = lanes * warps;

  struct Bond {
    int image;
    double dx, dy, dz;
    KOKKOS_INLINE_FUNCTION double squared() const {
      return dx * dx + dy * dy + dz * dz;
    }
  };

  double x, y, z;
  template <class Positions>
  KOKKOS_INLINE_FUNCTION CanonicalNeighborRow(const Positions& p,
                                              int i,
                                              bool active = true)
      : x(active ? p(i, 0) : 0.),
        y(active ? p(i, 1) : 0.),
        z(active ? p(i, 2) : 0.) {}

  template <class Positions>
  KOKKOS_INLINE_FUNCTION Bond read(const Positions& p, int slot) const {
    const int j = slot & NEIGHMASK;
    return {j, p(j, 0) - x, p(j, 1) - y, p(j, 2) - z};
  }

  // Count and emit in neighbor order. The packed capacity bound includes
  // the rounded boundary and all images, including any unmapped sources.
  template <bool Inclusive,
            class Positions,
            class Neighbors,
            class Emit = std::nullptr_t>
  KOKKOS_INLINE_FUNCTION static int visit(int i,
                                          int degree,
                                          const Positions& x,
                                          const Neighbors& neighbors,
                                          double cutsq,
                                          const int* mapping = nullptr,
                                          Emit emit = nullptr) {
    const CanonicalNeighborRow row(x, i);
    int count = 0;
    for (int k = 0; k < degree; ++k) {
      const auto bond = row.read(x, neighbors(i, k));
      const int node = mapping ? mapping[bond.image] : bond.image;
      const double r2 = bond.squared();
      if (node >= 0 && (Inclusive ? r2 <= cutsq : r2 < cutsq)) {
        if constexpr (!std::is_same_v<Emit, std::nullptr_t>) {
          emit(node, bond.dx, bond.dy, bond.dz);
        }
        ++count;
      }
    }
    return count;
  }
};

// Both builders store round(x / step) modulo 2^32. Reduce translations
// outside the int64 range before conversion. At 2^84 and above every
// representable double is already a multiple of 2^32.
KOKKOS_INLINE_FUNCTION int compact_image_coordinate(double scaled) {
  if (!(scaled > -0x1p63 && scaled < 0x1p63)) {
    if (!(scaled > -0x1p84 && scaled < 0x1p84)) {
      return 0;
    }
    scaled -= Kokkos::nearbyint(scaled * 0x1p-32) * 0x1p32;
  }
#if defined(__CUDA_ARCH__)
  const auto rounded = __double2ll_rn(scaled);
#else
  const auto rounded = static_cast<std::int64_t>(Kokkos::nearbyint(scaled));
#endif
  return static_cast<int>(static_cast<std::uint32_t>(rounded));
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

// Every warp, including inactive rows, contributes to the block scan.
// Ticket order keeps all look-back dependencies acyclic.
struct CanonicalRowRange {
  unsigned long long begin, block_end;
};
template <int Warps, class Count = unsigned>
__device__ __forceinline__ CanonicalRowRange compact_canonical_row_range(
    int block, int lane, int warp, unsigned count, unsigned long long* status) {
  constexpr unsigned long long kInclusive = 1ull << 63;
  __shared__ unsigned center_count[Warps];
  __shared__ unsigned long long block_offset;
  if (lane == 0) {
    center_count[warp] = count;
  }
  __syncthreads();
  Count row_offset = 0, block_total = 0;
#pragma unroll
  for (int w = 0; w < Warps; ++w) {
    const unsigned value = center_count[w];
    row_offset += w < warp ? value : 0u;
    block_total += value;
  }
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
  return {block_offset + row_offset, block_offset + block_total};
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
  // Candidate slots of one row; the row stride adds four, which spreads the
  // stores of a warp, eight centers by four slots, over all 32 banks.
  constexpr int kSlots = 32 * K;
  constexpr int kSlotStride = kSlots + 4;

  // === Take the ticket that orders this block ===
  const int lane = rank & 31;
  const int warp = rank >> 5;
  __shared__ unsigned long long block_ticket;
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
  const auto range =
      compact_canonical_row_range<Warps>(block, lane, warp, count, status);
  if (!active) {
    return;
  }

  // === Place, order and emit the row on the fewest registers that hold it ===
  const std::int64_t prefix = range.begin;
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
