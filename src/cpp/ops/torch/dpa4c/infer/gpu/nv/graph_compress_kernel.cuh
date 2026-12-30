// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Kernels of the compressed degree-wise DPA4C descriptor.
//
// The header is included by the generated shards of sources.cmake, each of
// which instantiates both directions of the descriptor for one scalar width
// and one or more angular degrees. Keeping the instantiations separated
// bounds the compile time of any single translation unit and lets them
// proceed in parallel.

#pragma once

#include <type_traits>

#include "graph/pair_potential.h"
#include "graph_compress.cuh"
#include "row_scan.cuh"
#include "scan_schedule.cuh"

namespace deepmd_dpa4c {

// Shared mode profiles are cached per edge group. The stride is a multiple of
// four so that each row is aligned for the vector reads of the mode residual,
// and it keeps the concurrent groups of one warp on distinct banks.
constexpr int kModeStride = kMaxRadialModes + 4;

// === Native spin block accessors ===
//
// Channel zero of each spin block is the node-local on-site channel, which is
// stored outside the reduced region because it carries no neighborhood
// normalizer. Reading both through one accessor keeps the Gram loops free of
// that distinction.

/// Flat moment coordinate of one entry of the joint degree-one spin block.
///
/// Channel zero holds the on-site moment, followed by Cs isotropic
/// neighbor channels. Orbit mode adds Cs bond-projected channels.
template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ int spin_vector_offset(int component, int channel) {
  using P = Profile<Channels, Lmax, SpinMode>;
  if (channel == 0) {
    return P::SpinOnsiteVector + component;
  }
  const int neighbor = channel - 1;
  return neighbor < P::Cs
             ? P::SpinVector + component * P::Cs + neighbor
             : P::SpinBond + component * P::Cs + (neighbor - P::Cs);
}

template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ float spin_vector_value(const float* moments,
                                                   int component,
                                                   int channel) {
  return moments[spin_vector_offset<Channels, Lmax, SpinMode>(component,
                                                              channel)];
}

template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ float spin_tensor_value(const float* moments,
                                                   int component,
                                                   int channel) {
  using P = Profile<Channels, Lmax, SpinMode>;
  return channel == 0 ? moments[P::SpinOnsiteTensor + component]
                      : moments[P::SpinTensor + component];
}

/// The retained quadrupole Gram entries are (0, 1) and (1, 1).
__device__ __forceinline__ void decode_spin_tensor_pair(int entry,
                                                        int& row,
                                                        int& column) {
  row = entry;
  column = 1;
}

// === Single-type systems ===
//
// The PairFiLM amplitude and the mode mixing are affine in the radial
// features, with coefficients fixed by the ordered type pair of the edge, and
// every moment is linear in the amplitude. In a system whose atoms share one
// type every edge carries the same pair, so the coefficients are constants:
// the scans then carry the bare radial features and the coefficients apply
// once per node, to the reduced sums in the forward and to the cotangents in
// the backward. The extra features of that formulation are the mode profiles,
// at feature index `r < radial_modes`, and the constant feature that the FiLM
// shift multiplies, at index `radial_modes`; each reaches every harmonic
// component.
//
// The folded scans pay off once the per-channel coefficient work is a sizeable
// part of an edge, which holds from thirty-two channels on.

template <int Channels, bool Canonical>
constexpr bool foldable() {
  return Canonical && Channels >= 32;
}

// === Systems of a few types ===
//
// The edges of a row belong to at most as many ordered pairs as the system
// has node types, and every moment is linear in the coefficients of the pair
// of each edge. The scans of a system of at most eight types therefore
// accumulate the features that a pair coefficient multiplies separately for
// the edges of each source type, in the slot of that type, and apply the
// coefficients of the pair of each slot once per row: to the reduced sums in
// the forward and to the node cotangents in the backward. Two kinds of
// feature are slotted:
//
// - The mode profiles. The mode mixing adds `sum_r M[p, c, r] q_r` to the
//   amplitude of channel `c` of an edge of pair `p`. A slot holds one moment
//   per mode and harmonic component, and lane `l` of an edge group owns mode
//   `l % kFoldedModes` of slot `l / kFoldedModes + k * (EdgeWidth /
//   kFoldedModes)` in its slot tile `k` (`slot_owner`, `owned_slot`).
// - The basis functions of the low-rank table (see `low_rank_basis`). The
//   channels from `C1` on feed degree zero alone, and the FiLM amplitude
//   `gamma[p, c] sum_k V[k, c] b_k + beta[p, c]` of such a channel is linear
//   in the basis functions `b_k` and in the constant feature that the shift
//   multiplies. In the forward a lane holds the sums of its basis columns for
//   every slot, and lane `s` of an edge group the sum of the envelopes of the
//   edges of slot `s`; the backward reads the cotangents of the basis
//   functions and of the shift of the slot of every edge from shared memory.
//
// The channels below `C1` keep their FiLM coefficients on the edges, as the
// pairwise scans do.
//
// Every slot adds state to every lane, sums in registers and, in the
// backward, rows of cotangents in shared memory, and every edge passes the
// slots of its lanes in predicated or zero-weighted updates, so a scan pays
// for the slots it compiles whatever the system: a system of up to four types
// takes the kernels of four slots, and one of five to eight types those of
// eight (`type_slots`). The profiles that slot the mode profiles run
// the kernels of eight slots in both directions, and those that slot the
// basis functions alone in the forward only: their backward of eight slots is
// no faster than the pairwise backward, since the shared rows of eight slots
// per warp need a shared-memory configuration that takes L1 cache from the
// table reads, unless the kernel gives up resident warps. The forward of such
// a system reads the low-rank table and its backward the radial table, two
// interpolants whose knot values and slopes agree to the tolerance of the
// adoption check of the low-rank table (`build_low_rank_table`), so its forces
// follow the gradient of its energy to the accuracy of the compression.
//
// Native profiles slot their mode profiles while their spin amplitudes stay
// edge local. A certified basis serves their single-type geometry; without
// one, the single-type system uses the mode-slotted or pairwise scan.

/// Whether the edge kernels of a profile slot the features of a system of a
/// few types: a spin-free profile whose single-type scans fold and that
/// carries radial modes or admits a low-rank table, or a canonical spin
/// profile of thirty-two channels or more that carries radial modes.
template <int Channels, bool HasModes, int SpinMode, bool Canonical>
constexpr bool slottable() {
  return (HasModes || (!SpinMode && low_rank_basis(Channels) > 0)) &&
         foldable<Channels, Canonical>();
}

/// Slot tiles of a lane of an edge group of `EdgeWidth` lanes in a scan of
/// `Slots` slots.
template <int EdgeWidth, int Slots>
constexpr int slot_tiles() {
  return Slots * kFoldedModes / EdgeWidth;
}

/// Lane of an edge group of `EdgeWidth` lanes that holds mode `mode` of slot
/// `slot`, in its slot tile `slot / (EdgeWidth / kFoldedModes)`.
template <int EdgeWidth>
__device__ __forceinline__ int slot_owner(int slot, int mode) {
  return (slot % (EdgeWidth / kFoldedModes)) * kFoldedModes + mode;
}

/// Slot whose mode `lane % kFoldedModes` lane `lane` of an edge group of
/// `EdgeWidth` lanes holds in its slot tile `tile`.
template <int EdgeWidth>
__device__ __forceinline__ int owned_slot(int lane, int tile) {
  return lane / kFoldedModes + tile * (EdgeWidth / kFoldedModes);
}

/// Edge body of a destination row. A row of varying pairs reads the ordered
/// pair of every edge (`Pairwise`). A single-type row folds the pair
/// coefficients onto the node and reads the channels of the radial table
/// (`Direct`), or the low-rank table of a descriptor that carries one
/// (`LowRank`, see `low_rank_basis`). A row of a system of a few types slots
/// its mode profiles and reads the radial table (`Slotted4` and `Slotted8`),
/// or slots its mode profiles and the basis functions of the low-rank table
/// (`SlottedLowRank4` and `SlottedLowRank8`), in four or eight slots. Each is
/// an instantiation of one edge body, so that each loop keeps only its own
/// state live.
///
/// An edge kernel is instantiated for one folded scan: a single-type scan,
/// which it runs on a single-type system and the pairwise scan on any other,
/// or a slotted scan, which it runs on every system it serves. Whether a
/// descriptor carries the low-rank table is known on the host, so the kernels
/// hold the low-rank instantiations only when they run them.
enum class Scan {
  Pairwise,
  Direct,
  LowRank,
  Slotted4,
  SlottedLowRank4,
  Slotted8,
  SlottedLowRank8
};

template <Scan Kind>
using ScanTag = std::integral_constant<Scan, Kind>;

/// Whether a scan of kind `kind` slots the basis functions of the low-rank
/// table.
constexpr bool slots_basis(Scan kind) {
  return kind == Scan::SlottedLowRank4 || kind == Scan::SlottedLowRank8;
}

/// Whether a scan of kind `kind` slots the features of a system of a few
/// types.
constexpr bool slots_types(Scan kind) {
  return kind == Scan::Slotted4 || kind == Scan::Slotted8 || slots_basis(kind);
}

/// Whether a scan of kind `kind` reads the low-rank table.
constexpr bool reads_low_rank(Scan kind) {
  return kind == Scan::LowRank || slots_basis(kind);
}

/// Slots of a scan of kind `kind`: eight for the slotted scans of a system
/// of five to eight node types, four for the others.
constexpr int type_slots(Scan kind) {
  return kind == Scan::Slotted8 || kind == Scan::SlottedLowRank8 ? 8 : 4;
}

/// Fewest node types of a system that the slotted scans of kind `kind` serve:
/// one more than the four slots of the other slotted scans for the scans of
/// eight slots, and for those of four two, or one for a native profile
/// without a certified basis.
template <int SpinMode>
__device__ __forceinline__ int fewest_types(Scan kind, const Arguments& args) {
  return type_slots(kind) > 4
             ? 5
             : (SpinMode && args.basis_table == nullptr ? 1 : 2);
}

/// Table columns a scan of `Kind` reads before its mode profiles or extra
/// features: the channels, or the degree-one channels followed by the basis
/// functions.
template <class P, Scan Kind>
constexpr int fold_columns() {
  return reads_low_rank(Kind) ? P::C1 + P::Basis : P::C0;
}

/// Whether the edge scans of direction `Backward` of a descriptor whose
/// single-type scan is `Fold` launch the slotted kernels of `Slots` slots
/// (see `type_slots`) beside their other kernel: for a profile that slots,
/// those of four slots when the descriptor carries the mode profiles or the
/// low-rank table, and those of eight slots as well but in the backward of a
/// descriptor without mode profiles.
template <int Channels,
          bool HasModes,
          int SpinMode,
          bool Canonical,
          bool Backward,
          Scan Fold,
          int Slots>
constexpr bool runs_slotted() {
  return slottable<Channels, HasModes, SpinMode, Canonical>() &&
         (HasModes || Fold == Scan::LowRank) &&
         (Slots <= 4 || HasModes || !Backward);
}

/// Whether the edge kernel of folded scan `Fold` of direction `Backward`
/// retires on the systems that another kernel of its launch serves: every
/// slotted kernel, and the other kernel of a launch with slotted kernels.
template <int Channels,
          bool HasModes,
          int SpinMode,
          bool Canonical,
          bool Backward,
          Scan Fold>
constexpr bool shares_launch() {
  return slots_types(Fold) || runs_slotted<Channels, HasModes, SpinMode,
                                           Canonical, Backward, Fold, 4>();
}

/// Whether the edge kernel of folded scan `Fold` of direction `Backward`
/// serves the system of `args`: a slotted kernel the systems of
/// `fewest_types` to `type_slots` node types, and the other kernel of its
/// launch every system that no slotted kernel of the launch serves.
template <int Channels,
          bool HasModes,
          int SpinMode,
          bool Canonical,
          bool Backward,
          Scan Fold>
__device__ __forceinline__ bool serves_system(const Arguments& args) {
  if constexpr (slots_types(Fold)) {
    return holds_types(args, fewest_types<SpinMode>(Fold, args),
                       type_slots(Fold));
  } else {
    constexpr int Most = runs_slotted<Channels, HasModes, SpinMode, Canonical,
                                      Backward, Fold, 8>()
                             ? type_slots(Scan::Slotted8)
                             : type_slots(Scan::Slotted4);
    return !holds_types(args, fewest_types<SpinMode>(Scan::Slotted4, args),
                        Most);
  }
}

/// Whether the edge kernels of a profile run the low-rank single-type scan
/// for a descriptor that carries the low-rank table.
template <int Channels, int Lmax, int SpinMode, bool Canonical>
constexpr bool folds_low_rank() {
  return Profile<Channels, Lmax, SpinMode>::Basis > 0 &&
         foldable<Channels, Canonical>();
}

/// Check the folded scan `Fold` of an edge kernel of direction `Backward`, and
/// retire the blocks of the kernel unless it serves the system of its launch:
/// the slotted kernels serve the systems of a few node types and the other
/// kernel of their launch every other system (see `retire_unless`).
template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          bool Canonical,
          bool Backward,
          Scan Fold>
__device__ __forceinline__ void enter_edge_scan(const Arguments& args) {
  static_assert(!slots_types(Fold) ||
                    slottable<Channels, HasModes, SpinMode, Canonical>(),
                "a slotted scan requires a profile that supports slots");
  static_assert(Fold != Scan::Pairwise &&
                    (!reads_low_rank(Fold) ||
                     folds_low_rank<Channels, Lmax, SpinMode, Canonical>()) &&
                    (!slots_types(Fold) || slots_basis(Fold) || HasModes),
                "the folded scan of a kernel is a single-type or a slotted "
                "scan, reads the low-rank table only where it folds, and "
                "slots the radial table for the mode profiles");
  if constexpr (shares_launch<Channels, HasModes, SpinMode, Canonical, Backward,
                              Fold>()) {
    retire_unless(
        serves_system<Channels, HasModes, SpinMode, Canonical, Backward, Fold>(
            args));
  }
}

/// Run `launch` with the single-type scan of the descriptor in `args`.
template <int Channels, int Lmax, int SpinMode, bool Canonical, typename Launch>
void dispatch_fold(const Arguments& args, Launch&& launch) {
  if constexpr (folds_low_rank<Channels, Lmax, SpinMode, Canonical>()) {
    if (args.basis_table != nullptr) {
      launch(ScanTag<Scan::LowRank>{});
      return;
    }
  }
  launch(ScanTag<Scan::Direct>{});
}

/// Resident warps per multiprocessor. Divide by warps per block to set
/// the launch bounds. Zero leaves the register budget to the compiler.
template <int Channels, int Lmax, bool HasModes, int SpinMode, bool Backward>
constexpr int edge_resident_warps(Scan fold, int coscheduled_warps) {
  // A co-scheduled slotted block fills the SM. Independent rows share
  // register capacity across blocks according to the radial-mode payload.
  if (slots_types(fold)) {
    return coscheduled_warps ? coscheduled_warps : (HasModes ? 16 : 20);
  }
#if defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ == 890 || (__CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300))
  if (SpinMode) {
    return Lmax == 2 && (!Backward || Channels >= 64) ? 24 : 0;
  }
  return HasModes && Channels >= 64 ? 24 : 0;
#elif defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870)
  return 0;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  if (SpinMode) {
    return Lmax == 2 ? (!Backward || Channels >= 64 ? 24 : 0) : 32;
  }
  return 24;
#else
  if (SpinMode) {
    return Lmax == 2 ? (Backward ? 0 : 24) : 32;
  }
  return Backward && Channels == 8 ? 24 : 32;
#endif
}

/// Spin accumulators limit the number of co-scheduled warps.
constexpr int kSpinLockstepRows = 20;

/// Co-scheduled width of a canonical edge scan, in warps per block: that of
/// `Lockstep`, in blocks of `kSpinLockstepRows` rows for a spin profile.
template <int Channels, int Lmax, int SpinMode, bool Canonical, bool Backward>
constexpr int coscheduled_warps() {
  constexpr int Warps = Lockstep<Channels, Lmax, Backward>::Warps;
  if constexpr (!Canonical || Warps == 1) {
    return 1;
  } else {
    return SpinMode ? kSpinLockstepRows : Warps;
  }
}

/// Rows of a co-scheduled block of a slotted edge scan of 128 registers per
/// thread: sixteen warps, a block of 512 threads.
constexpr int kSlotLockstepRows = 16;

/// At 128 channels, eight-slot forward scans use smaller blocks to keep
/// slot sums in registers. Spin and backward cotangents also constrain
/// block size. A return value of one selects independent rows.
template <int Channels, int Lmax, int SpinMode, bool Backward, int Slots>
constexpr int slot_coscheduled_warps() {
  if constexpr (Channels >= 128 && Slots > 4 && !Backward) {
    return kSlotLockstepRows;
  } else if constexpr (SpinMode) {
    if constexpr (Channels >= 128) {
      return kSpinLockstepRows;
    } else {
      return Lockstep<Channels, Lmax, Backward>::Warps > 1 ? kSlotLockstepRows
                                                           : 1;
    }
  } else if constexpr (Channels < 128) {
    return 1;
  } else {
    return Backward ? kSlotLockstepRows
                    : Lockstep<Channels, Lmax, Backward>::Warps;
  }
}

/// Rows of a block of independent rows of a slotted or a spin edge scan,
/// each a warp of its own. A kernel that does not serve the system retires
/// its blocks, whose count sets the time it takes, and every block holds the
/// shared memory that the driver reserves per block besides its own: four
/// rows a block retire in a quarter of the time of one, and keep the shared
/// memory of a multiprocessor of resident spin scans within the configuration
/// that leaves the most L1, while the rows stay as independent as in blocks
/// of one row.
constexpr int kSlotRows = 4;

/// Launch one edge scan with `Warps` destination rows per block, each row
/// shared by `Split` warps.
template <int Warps, int Split, typename Kernel>
void launch_edge_scan(Kernel kernel,
                      const Arguments& args,
                      cudaStream_t stream) {
  kernel<<<static_cast<int>((args.node_count + Warps - 1) / Warps),
           Warps * Split * kWarpSize, 0, stream>>>(args);
}

/// The type every node of the system carries, or -1 when the scan has to
/// read the ordered pair of every edge. The answer is uniform over the grid.
__device__ __forceinline__ int single_type(const Arguments& args,
                                           int radial_modes) {
  if (args.type_mismatch == nullptr || radial_modes > kFoldedModes ||
      __ldg(args.type_mismatch) != 0) {
    return -1;
  }
  return static_cast<int>(__ldg(args.atype));
}

/// Value of one extra radial feature of a pair-uniform row.
__device__ __forceinline__ float extra_feature(const TableRow& row,
                                               int channels,
                                               int feature,
                                               int radial_modes,
                                               float coordinate) {
  if (feature < radial_modes) {
    return evaluate_table(row, channels + feature, coordinate);
  }
  return feature == radial_modes ? 1.0f : 0.0f;
}

/// Gather the nine reduced harmonic sums of one extra feature onto every
/// lane. After the merge of the edge groups the lane of feature index `f`
/// modulo the group width holds them in its tile `f / Width`.
template <int Width, int Tiles>
__device__ __forceinline__ void gather_extra_feature(
    const float (&extra)[Tiles][9], int feature, float (&sums)[9]) {
#pragma unroll
  for (int component = 0; component < 9; ++component) {
    float value = 0.0f;
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
      if (tile == feature / Width) {
        value = extra[tile][component];
      }
    }
    sums[component] = __shfl_sync(kWarpMask, value, feature % Width);
  }
}

/// Expand one ordered type pair's basis sums in increasing column order.
/// The group at leader supplies the coefficients by warp broadcasts.
template <class P, int Width, int Tiles>
__device__ __forceinline__ void expand_basis(const float* basis,
                                             const float* __restrict__ matrix,
                                             int leader,
                                             int base_channel,
                                             float (&sum)[Tiles]) {
  constexpr int Expanded = P::C0 - P::C1;
#pragma unroll
  for (int k = 0; k < P::Basis; ++k) {
    const float value =
        __shfl_sync(kWarpMask, basis[k / Width], leader + k % Width);
    const float* row = matrix + k * Expanded + base_channel;
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
      sum[tile] = fmaf(__ldg(row + tile * Width), value, sum[tile]);
    }
  }
}

/// Stage the expansion matrix of the low-rank basis transposed into the
/// shared `transposed` with the threads of the block: coefficient `k` of
/// channel `C1 + c` at `c * (Basis + 1) + k`. The lanes of a warp that each
/// project the cotangents of a row onto one basis function then read
/// consecutive words, where the matrix itself places them a row of `C0 - C1`
/// coefficients apart and every load touches a cache line per lane; the
/// padded rows keep the transposing stores free of bank conflicts.
template <class P>
__device__ __forceinline__ void stage_transposed_basis(
    const float* __restrict__ basis_matrix, float* transposed) {
  constexpr int Expanded = P::C0 - P::C1;
  for (int index = threadIdx.x; index < P::Basis * Expanded;
       index += blockDim.x) {
    const int k = index / Expanded;
    const int channel = index - k * Expanded;
    transposed[channel * (P::Basis + 1) + k] = __ldg(basis_matrix + index);
  }
}

/// Expansion coefficients `k` of the four channels from `C1 + first` on of
/// the low-rank basis, for `first` a multiple of four, in one 16-byte load:
/// a lane that projects onto one basis function reads its own row of the
/// matrix, so a load touches a cache line per lane whatever its width, and
/// the wide load serves four channels with it.
template <class P>
__device__ __forceinline__ float4
basis_quad(const float* __restrict__ basis_matrix, int k, int first) {
  static_assert((P::C0 - P::C1) % 4 == 0,
                "the rows of the expansion hold whole quads of channels");
  return __ldg(reinterpret_cast<const float4*>(basis_matrix +
                                               k * (P::C0 - P::C1) + first));
}

/// The coefficients of `basis_quad` from the transpose that the block staged
/// in shared memory (`stage_transposed_basis`).
template <class P>
__device__ __forceinline__ float4 staged_basis_quad(const float* transposed,
                                                    int k,
                                                    int first) {
  constexpr int Stride = P::Basis + 1;
  const float* column = transposed + first * Stride + k;
  return make_float4(column[0], column[Stride], column[2 * Stride],
                     column[3 * Stride]);
}

/// Project the scalar cotangents of the channels from ``C1`` on onto the
/// low-rank basis of a single-type row: the cotangent of basis function ``k``
/// is the sum over those channels, in increasing order, of the channel's
/// cotangent times its expansion coefficient ``k``.
template <class P>
__device__ __forceinline__ void project_basis(
    const float* scalar_gradient,
    const float* __restrict__ basis_matrix,
    float* basis_gradient,
    int lane) {
  for (int k = lane; k < P::Basis; k += kWarpSize) {
    float sum = 0.0f;
    for (int first = 0; first < P::C0 - P::C1; first += 4) {
      const float4 quad = basis_quad<P>(basis_matrix, k, first);
      const float coefficients[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
      for (int offset = 0; offset < 4; ++offset) {
        sum = fmaf(coefficients[offset],
                   scalar_gradient[P::C1 + first + offset], sum);
      }
    }
    basis_gradient[k] = sum;
  }
}

// === Split rows ===
//
// A system with fewer destination rows than the device holds resident warps
// leaves most of it idle under one warp per row, and every warp then runs
// its whole row as one latency-bound chain. The edge scans of such a system
// share each row among `Split` warps of one block instead: every warp scans
// its share of the edges into its own accumulators, the warps past the first
// publish theirs to shared memory, and the first warp adds them in warp order
// before it completes the row as a single warp would. The order of every sum
// therefore depends on `Split` alone, which is a function of the node count
// and of the occupancy the device reports for the kernel, and the result is
// reproducible on a given device.

/// Accumulators exchanged per round of a split-row merge. The exchange
/// buffer holds one round, so that it stays small next to the L1 capacity the
/// table-bound scans depend on.
constexpr int kSplitChunk = 8;

/// Shared floats of the exchange buffer of a row shared by `Split` warps.
template <int Split>
constexpr int split_buffer_floats() {
  return Split > 1 ? (Split - 1) * kSplitChunk * kWarpSize : 1;
}

/// Add the accumulators of the other warps of a shared row onto the first.
///
/// Every warp passes the same visitor, which presents its accumulators in one
/// fixed order. In rounds of `kSplitChunk` accumulators, the warps past the
/// first store theirs and the first adds them in warp order. The function
/// returns whether the calling warp carries on with the row.
template <int Split, int Count, typename Visit>
__device__ __forceinline__ bool merge_split_row(int part,
                                                int lane,
                                                float* buffer,
                                                const Visit& accumulators) {
  if constexpr (Split == 1) {
    return true;
  } else {
#pragma unroll
    for (int first = 0; first < Count; first += kSplitChunk) {
      if (part > 0) {
        int slot = 0;
        accumulators([&](float& value) {
          if (slot >= first && slot < first + kSplitChunk) {
            buffer[((part - 1) * kSplitChunk + slot - first) * kWarpSize +
                   lane] = value;
          }
          ++slot;
        });
      }
      __syncthreads();
      if (part == 0) {
        for (int other = 1; other < Split; ++other) {
          int slot = 0;
          accumulators([&](float& value) {
            if (slot >= first && slot < first + kSplitChunk) {
              value += buffer[((other - 1) * kSplitChunk + slot - first) *
                                  kWarpSize +
                              lane];
            }
            ++slot;
          });
        }
      }
      __syncthreads();
    }
    return part == 0;
  }
}

/// Synchronize the warps that share a row.
template <int Split>
__device__ __forceinline__ void sync_row() {
  if constexpr (Split > 1) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}

/// Shared compile-time channel and type-slot layout of both edge scans.
template <class P,
          int Width,
          bool HasModes,
          bool Canonical,
          Scan Fold,
          int Warps,
          bool Windowed>
struct EdgeLayout {
  static constexpr int WalkWarps = Windowed ? Warps : 1;
  static constexpr bool StageBasis = slots_basis(Fold) && Windowed;
  static constexpr int BasisTiles = slots_basis(Fold) ? P::Basis / Width : 1;
  static constexpr int Groups = kWarpSize / Width;
  static constexpr int ChannelTiles = P::C0 / Width;
  static constexpr int AngularTiles = (P::C1 + Width - 1) / Width;
  static constexpr int TensorTiles = (P::C2 + Width - 1) / Width;
  static constexpr int HighTiles = (P::HighCount + Width - 1) / Width;
  static constexpr bool SlotScan = slots_types(Fold);
  static constexpr bool SlotModes = SlotScan && HasModes;
  static constexpr bool SlotBasis = slots_basis(Fold);
  static constexpr int Slots = type_slots(Fold);
  static constexpr int SlotLanes = Width / kFoldedModes;
  static constexpr bool Foldable =
      foldable<P::C0, Canonical>() && (!P::Cs || Fold == Scan::LowRank);
  static constexpr int ExtraFeatures = (HasModes ? kFoldedModes : 0) + 1;
  static constexpr int ExtraTiles = (ExtraFeatures + Width - 1) / Width;
  static_assert(P::Basis == 0 || (P::C1 % Width == 0 && P::Basis % Width == 0),
                "the low-rank columns tile the lanes of an edge group");
  static_assert(!SlotModes ||
                    (Width % kFoldedModes == 0 && Slots % SlotLanes == 0),
                "the modes of the slots tile the lanes of an edge group");

  __device__ static __forceinline__ int fold_type(const Arguments& args,
                                                  int radial_modes) {
    if constexpr (Foldable && !SlotScan) {
      return single_type(args, radial_modes);
    }
    return -1;
  }

  __device__ static __forceinline__ TypeSlots<Slots> type_table(
      const Arguments& args) {
    if constexpr (SlotScan) {
      return load_type_slots<Slots>(args);
    }
    return {};
  }

  template <int Split, class Index, class Visit>
  __device__ static __forceinline__ void walk(const Arguments& args,
                                              const ScanRow& row,
                                              int group,
                                              int thread,
                                              bool folded,
                                              const Visit& scan_edge) {
    if constexpr (Canonical) {
      prefetch_row<SlotScan, Index>(args, row, thread);
    }
    const auto visit = [&](auto tag) {
      walk_row<WalkWarps, Groups, Split>(
          row.begin, row.end, group, thread, row.part, args.edge_vec,
          args.table_max, [&](long position) { scan_edge(position, tag); });
    };
    if constexpr (SlotScan) {
      visit(ScanTag<Fold>{});
    } else {
      if constexpr (Foldable) {
        if (folded) {
          visit(ScanTag<Fold>{});
          return;
        }
      }
      visit(ScanTag<Scan::Pairwise>{});
    }
  }
};

struct EdgeSample {
  EdgeGeometry geometry;
  TableLocation location;
  TableRow row;
  long pair;
};

template <class P, Scan Kind, bool Bridged, bool Canonical, typename Index>
__device__ __forceinline__ bool read_edge(const Arguments& args,
                                          long edge,
                                          int center_type,
                                          int radial_modes,
                                          EdgeSample& sample) {
  if (args.edge_mask && !args.edge_mask[edge]) {
    return false;
  }
  const long source = static_cast<const Index*>(args.edge_index)[edge];
  const int type = static_cast<int>(args.atype[source]);
  if constexpr (!Canonical) {
    if (center_type >= args.type_count - 1 || type >= args.type_count - 1) {
      return false;
    }
  }
  sample.pair = static_cast<long>(center_type) * args.type_count + type;
  sample.geometry =
      load_geometry<Bridged>(args, edge, source, type, center_type);
  sample.location =
      locate_table<Canonical>(sample.geometry.seen, args.table_stride,
                              args.table_max, args.interval_count);
  sample.row = reads_low_rank(Kind)
                   ? table_row(args.basis_table, sample.location,
                               fold_columns<P, Kind>() + radial_modes)
                   : table_row(args.table, sample.location, args.table_width);
  return true;
}

// === Forward ===

template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          bool Bridged,
          bool Canonical,
          typename index_t,
          int Warps,
          bool Windowed,
          int Split,
          Scan Fold>
__global__ __launch_bounds__(
    Warps * Split * kWarpSize,
    edge_resident_warps<Channels, Lmax, HasModes, SpinMode, false>(
        Fold, Windowed ? Warps : 0) /
        (Warps * Split)) void forward_kernel(Arguments args) {
  using P = Profile<Channels, Lmax, SpinMode>;
  enter_edge_scan<Channels, Lmax, HasModes, SpinMode, Canonical, false, Fold>(
      args);
  constexpr int EdgeWidth = P::ForwardEdgeWidth;
  using Layout =
      EdgeLayout<P, EdgeWidth, HasModes, Canonical, Fold, Warps, Windowed>;
  constexpr int Groups = Layout::Groups;
  constexpr int ChannelTiles = Layout::ChannelTiles;
  constexpr int AngularTiles = Layout::AngularTiles;
  constexpr int TensorTiles = Layout::TensorTiles;
  constexpr int HighTiles = Layout::HighTiles;
  constexpr bool SlotScan = Layout::SlotScan;
  constexpr bool SlotBasis = Layout::SlotBasis;
  constexpr bool SlotModes = Layout::SlotModes;
  constexpr int Slots = Layout::Slots;
  constexpr int SlotLanes = Layout::SlotLanes;
  constexpr int ExtraTiles = Layout::ExtraTiles;
  // The spin families share the neighbour width with degree two, so they
  // inherit its tiling. The single neighbour quadrupole distributes its five
  // components across lanes, exactly as the single-channel high degrees do.
  constexpr int SpinTiles = SpinMode ? TensorTiles : 0;
  constexpr int SpinTensorTiles =
      SpinMode ? (5 + EdgeWidth - 1) / EdgeWidth : 0;

  // Reverse independent low-degree blocks to reuse recently written rows.
  constexpr bool Reversed = !Windowed && Lmax <= 2;
  const long block = Reversed ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  const auto scan_position = scan_row<Warps, Split>(args, block);
  const int thread = threadIdx.x % kWarpSize;
  const int warp = scan_position.warp;
  const int part = scan_position.part;
  const long node = scan_position.node;
  const bool active = scan_position.active;
  const int base_channel = thread & (EdgeWidth - 1);
  const int group = thread / EdgeWidth;
  const int leader = group * EdgeWidth;
  const unsigned mask = subwarp_mask<EdgeWidth>(leader);
  const auto* destination_order =
      static_cast<const index_t*>(args.destination_order);
  const int center_type = static_cast<int>(args.atype[args.node_begin + node]);
  const int radial_modes = HasModes ? args.radial_modes : 0;

  float scalar[ChannelTiles] = {};
  float vector[AngularTiles][3] = {};
  float tensor[TensorTiles][5] = {};
  float high[HighTiles > 0 ? HighTiles : 1] = {};
  float scalar_mass = 0.0f;
  float angular_mass = 0.0f;
  float spin_magnitude[SpinTiles > 0 ? SpinTiles : 1] = {};
  float spin_coordination[SpinTiles > 0 ? SpinTiles : 1] = {};
  float spin_vector[SpinTiles > 0 ? SpinTiles : 1][3] = {};
  float spin_bond[SpinTiles > 0 ? SpinTiles : 1][3] = {};
  float spin_tensor[SpinTensorTiles > 0 ? SpinTensorTiles : 1] = {};

  // Explicitly aligned: the mode residual reads these rows as float4, and
  // a preceding shared array of arbitrary length would otherwise leave the
  // block on a four-byte boundary.
  __shared__ __align__(
      16) float mode_cache[Warps * Split][HasModes ? Groups * kModeStride : 1];
  float* modes = mode_cache[warp + part] + (HasModes ? group * kModeStride : 0);

  // A single-type system accumulates the bare radial features in the moment
  // registers and the extra features in `extra`, laid out as one scalar,
  // three vector and five tensor sums per feature tile.
  float extra[ExtraTiles][9] = {};
  const int fold_type = Layout::fold_type(args, radial_modes);
  const bool folded = fold_type >= 0;
  const auto slots = Layout::type_table(args);
  constexpr int SlotTiles = SlotModes ? slot_tiles<EdgeWidth, Slots>() : 1;
  [[maybe_unused]] float slot_extra[SlotTiles][9] = {};
  // The channel tiles that a scan accumulates edge by edge: every tile, or
  // for a slotted low-rank scan those below `C1`, whose FiLM stays on the
  // edges; the slots of the basis functions provide the others per row.
  constexpr int ScanTiles = SlotBasis ? P::C1 / EdgeWidth : ChannelTiles;
  constexpr int BasisTiles = Layout::BasisTiles;
  static_assert(!SlotBasis || (Groups <= Slots && Slots % Groups == 0 &&
                               EdgeWidth >= Slots),
                "the edge groups share the slots of the basis expansion, and "
                "the lanes of a group hold the envelope sums of the slots");
  [[maybe_unused]] float basis_slot[BasisTiles][Slots] = {};
  [[maybe_unused]] float slot_mass = 0.0f;
  // The high degrees read the full amplitude of the leading channel, whose
  // coefficients a folded scan hoists.
  const long fixed_pair =
      static_cast<long>(center_type) * args.type_count + fold_type;
  const float2 leading_film =
      folded ? __ldg(reinterpret_cast<const float2*>(args.pair_film) +
                     fixed_pair * Channels)
             : make_float2(0.0f, 0.0f);
  const float* leading_mixing =
      HasModes && folded
          ? args.pair_mixing + fixed_pair * Channels * radial_modes
          : nullptr;

  // === Step 1. Reduce the destination row into degree-wise moments ===
  const auto scan_edge = [&](const long position, auto scan) {
    constexpr Scan Kind = decltype(scan)::value;
    constexpr bool Folded = Kind == Scan::Direct || Kind == Scan::LowRank;
    constexpr int FoldColumns = fold_columns<P, Kind>();
    constexpr int FoldTiles = FoldColumns / EdgeWidth;
    // Channel tiles whose FiLM amplitude the edges carry.
    constexpr int EdgeTiles =
        slots_basis(Kind) ? P::C1 / EdgeWidth : ChannelTiles;
    const long edge = edge_at_position<Canonical>(position, destination_order);
    EdgeSample sample;
    if (!read_edge<P, Kind, Bridged, Canonical, index_t>(
            args, edge, center_type, radial_modes, sample)) {
      return;
    }
    const auto& geometry = sample.geometry;
    const auto& location = sample.location;
    const auto& row = sample.row;
    const long pair = sample.pair;
    const float coordinate = location.coordinate;
    float basis[9];
    fill_angular_basis(geometry, basis);
    const float envelope = geometry.envelope;
    const float squared = envelope * envelope;
    // Angular payload of the leading channel, held by the leader of the group,
    // and for a slotted scan its amplitude before the mode mixing.
    float leading_payload = 0.0f;
    [[maybe_unused]] float leading_value = 0.0f;

    const auto neighbor = neighbor_spin<P>(args, geometry, pair, base_channel);
    [[maybe_unused]] float spin_zero = 0.0f;
    const auto accumulate_spin = [&](int channel, int tile, float radial) {
      if constexpr (SpinMode) {
        if (channel < P::Cs) {
          const float2 spin_film = __ldg(neighbor.film + tile * EdgeWidth);
          const float weight =
              fmaf(spin_film.x, radial, spin_film.y) * envelope * envelope;
          spin_magnitude[tile] =
              fmaf(weight, neighbor.magnitude, spin_magnitude[tile]);
          spin_coordination[tile] =
              fmaf(weight, neighbor.gate, spin_coordination[tile]);
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            spin_vector[tile][component] =
                fmaf(weight, neighbor.moment[component],
                     spin_vector[tile][component]);
            if constexpr (P::HasOrbit) {
              const float projected = weight * neighbor.alignment;
              spin_bond[tile][component] = fmaf(projected, basis[1 + component],
                                                spin_bond[tile][component]);
            }
          }
          if (channel == 0) {
            spin_zero = weight;
          }
        }
      }
    };
    const auto accumulate_spin_tensor = [&]() {
      if constexpr (SpinMode) {
        // The single neighbour quadrupole reads the leading spin channel only,
        // so its five components are distributed across the lanes of the edge
        // group and each is evaluated on the one lane that owns it.
        const float weight = __shfl_sync(mask, spin_zero, leader);
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          if (component % EdgeWidth == base_channel) {
            spin_tensor[component / EdgeWidth] =
                fmaf(weight,
                     spin_quadrupole_component(neighbor.moment[0],
                                               neighbor.moment[1],
                                               neighbor.moment[2], component),
                     spin_tensor[component / EdgeWidth]);
          }
        }
      }
    };
    if constexpr (Folded) {
      float leading = 0.0f;
      // A column below ``C1`` is the channel of that index; a low-rank table
      // continues with the basis functions, which feed degree zero alone.
#pragma unroll
      for (int tile = 0; tile < FoldTiles; ++tile) {
        const int channel = base_channel + tile * EdgeWidth;
        const float radial = evaluate_table(row, channel, coordinate);
        scalar[tile] = fmaf(radial, envelope, scalar[tile]);
        const float angular = radial * squared;
        if (channel < P::C1) {
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            vector[tile][component] =
                fmaf(angular, basis[1 + component], vector[tile][component]);
          }
        }
        if (channel < P::C2) {
#pragma unroll
          for (int component = 0; component < 5; ++component) {
            tensor[tile][component] =
                fmaf(angular, basis[4 + component], tensor[tile][component]);
          }
        }
        accumulate_spin(channel, tile, radial);
        if (tile == 0) {
          leading = radial;
        }
      }
      accumulate_spin_tensor();
      float feature_value[ExtraTiles] = {};
#pragma unroll
      for (int tile = 0; tile < ExtraTiles; ++tile) {
        if (tile * EdgeWidth <= radial_modes) {
          const float value =
              extra_feature(row, FoldColumns, base_channel + tile * EdgeWidth,
                            radial_modes, coordinate);
          feature_value[tile] = value;
          extra[tile][0] = fmaf(value, envelope, extra[tile][0]);
          const float angular = value * squared;
#pragma unroll
          for (int component = 1; component < 9; ++component) {
            extra[tile][component] =
                fmaf(angular, basis[component], extra[tile][component]);
          }
        }
      }
      if constexpr (Lmax >= 3) {
        float film_value = fmaf(leading_film.x, leading, leading_film.y);
        if constexpr (HasModes) {
#pragma unroll
          for (int mode = 0; mode < kFoldedModes; ++mode) {
            if (mode < radial_modes) {
              const float profile =
                  __shfl_sync(mask, feature_value[mode / EdgeWidth],
                              leader + mode % EdgeWidth);
              film_value =
                  fmaf(__ldg(leading_mixing + mode), profile, film_value);
            }
          }
        }
        leading_payload = film_value * squared;
      }
    } else {
      if constexpr (HasModes && Kind == Scan::Pairwise) {
        __syncwarp(mask);
        for (int mode = base_channel; mode < radial_modes; mode += EdgeWidth) {
          modes[mode] = evaluate_table(row, Channels + mode, coordinate);
        }
        __syncwarp(mask);
      }
      const float2* film_row = reinterpret_cast<const float2*>(
                                   args.pair_film + pair * Channels * 2) +
                               base_channel;
      [[maybe_unused]] const float* mixing_row =
          HasModes ? args.pair_mixing +
                         (pair * Channels + base_channel) * radial_modes
                   : nullptr;

#pragma unroll
      for (int tile = 0; tile < EdgeTiles; ++tile) {
        const int channel = base_channel + tile * EdgeWidth;
        const float radial = evaluate_table(row, channel, coordinate);
        const float2 film = __ldg(film_row + tile * EdgeWidth);
        float film_value = fmaf(film.x, radial, film.y);
        if constexpr (HasModes && Kind == Scan::Pairwise) {
          accumulate_modes(mixing_row + tile * (EdgeWidth * radial_modes),
                           modes, radial_modes, film_value);
        }
        // Degree zero carries one envelope factor; every non-scalar degree
        // carries a second one.
        const float amplitude = film_value * envelope;
        const float angular = amplitude * envelope;
        scalar[tile] += amplitude;
        if (channel < P::C1) {
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            vector[tile][component] =
                fmaf(angular, basis[1 + component], vector[tile][component]);
          }
        }
        if (channel < P::C2) {
#pragma unroll
          for (int component = 0; component < 5; ++component) {
            tensor[tile][component] =
                fmaf(angular, basis[4 + component], tensor[tile][component]);
          }
        }
        accumulate_spin(channel, tile, radial);
        if (channel == 0) {
          leading_payload = angular;
          leading_value = film_value;
        }
      }

      accumulate_spin_tensor();
      if constexpr (slots_types(Kind)) {
        const int slot = type_slot(slots, geometry.source_type);
        if constexpr (HasModes) {
          // The bare profile of the mode of the lane enters the slot of the
          // source type, on the lanes that own that slot.
          const int mode = base_channel % kFoldedModes;
          const float profile =
              mode < radial_modes
                  ? evaluate_table(row, FoldColumns + mode, coordinate)
                  : 0.0f;
          const float angular = profile * squared;
#pragma unroll
          for (int tile = 0; tile < SlotTiles; ++tile) {
            if (owned_slot<EdgeWidth>(base_channel, tile) == slot) {
              slot_extra[tile][0] =
                  fmaf(profile, envelope, slot_extra[tile][0]);
#pragma unroll
              for (int component = 1; component < 9; ++component) {
                slot_extra[tile][component] = fmaf(angular, basis[component],
                                                   slot_extra[tile][component]);
              }
            }
          }
          if constexpr (Lmax >= 3) {
            // The high degrees read the full amplitude of the leading
            // channel, which the leader completes with the mode mixing of
            // the pair; lane `leader + r` of the group holds the profile of
            // mode `r`.
            const float* pair_modes =
                args.pair_mixing + pair * Channels * radial_modes;
            float value = leading_value;
#pragma unroll
            for (int mixed = 0; mixed < kFoldedModes; ++mixed) {
              if (mixed < radial_modes) {
                value = fmaf(__ldg(pair_modes + mixed),
                             __shfl_sync(mask, profile, leader + mixed), value);
              }
            }
            leading_payload = value * squared;
          }
        }
        if constexpr (slots_basis(Kind)) {
          // The bare basis functions of the lane enter the slot of the source
          // type, and the envelope enters it on the lane of that slot. Every
          // slot takes the product with its weight, the envelope for the
          // slot of the edge and zero for the others, which adds the exact
          // zero and keeps the accumulation free of branches.
          float weight[Slots];
#pragma unroll
          for (int entry = 0; entry < Slots; ++entry) {
            weight[entry] = entry == slot ? envelope : 0.0f;
          }
#pragma unroll
          for (int tile = 0; tile < BasisTiles; ++tile) {
            const float radial = evaluate_table(
                row, P::C1 + base_channel + tile * EdgeWidth, coordinate);
#pragma unroll
            for (int entry = 0; entry < Slots; ++entry) {
              basis_slot[tile][entry] =
                  fmaf(radial, weight[entry], basis_slot[tile][entry]);
            }
          }
          slot_mass += base_channel == slot ? envelope : 0.0f;
        }
      }
    }

    if constexpr (Lmax >= 3) {
      // Degrees three and above read only the leading channel, so their
      // components are distributed across the lanes of the edge group. The
      // component is iterated at compile time and selected with a lane
      // predicate, which folds the harmonic selector and keeps the tile index
      // constant.
      const float amplitude = __shfl_sync(mask, leading_payload, leader);
#pragma unroll
      for (int component = 0; component < P::HighCount; ++component) {
        if (component % EdgeWidth == base_channel) {
          high[component / EdgeWidth] =
              fmaf(amplitude, geometry.harmonics().high(component),
                   high[component / EdgeWidth]);
        }
      }
    }
    if (base_channel == 0) {
      scalar_mass += squared;
      angular_mass = fmaf(squared, squared, angular_mass);
    }
  };
  Layout::template walk<Split, index_t>(args, scan_position, group, thread,
                                        folded, scan_edge);
  if (!active) {
    return;
  }
  // === Step 1b. Merge the warps that share the row ===
  // The split buffer packs the live channel tiles, the two masses and
  // the active spin, extra-feature and type-slot families in visitor order.
  constexpr int Accumulators =
      ScanTiles + (sizeof(vector) + sizeof(tensor)) / sizeof(float) +
      HighTiles + 2 +
      (SpinMode ? (sizeof(spin_magnitude) + sizeof(spin_coordination) +
                   sizeof(spin_vector) + (P::HasOrbit ? sizeof(spin_bond) : 0) +
                   sizeof(spin_tensor)) /
                      sizeof(float)
                : 0) +
      (Layout::Foldable && !SlotScan ? sizeof(extra) / sizeof(float) : 0) +
      (SlotModes ? sizeof(slot_extra) / sizeof(float) : 0) +
      (SlotBasis ? sizeof(basis_slot) / sizeof(float) + 1 : 0);
  __shared__ float split_buffer[split_buffer_floats<Split>()];
  const auto visit_moments = [&](auto&& visit) {
#pragma unroll
    for (int tile = 0; tile < ScanTiles; ++tile) {
      visit(scalar[tile]);
    }
#pragma unroll
    for (int tile = 0; tile < AngularTiles; ++tile) {
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        visit(vector[tile][component]);
      }
    }
#pragma unroll
    for (int tile = 0; tile < TensorTiles; ++tile) {
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        visit(tensor[tile][component]);
      }
    }
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int tile = 0; tile < HighTiles; ++tile) {
        visit(high[tile]);
      }
    }
    if constexpr (SpinMode) {
#pragma unroll
      for (int tile = 0; tile < SpinTiles; ++tile) {
        visit(spin_magnitude[tile]);
        visit(spin_coordination[tile]);
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          visit(spin_vector[tile][component]);
          if constexpr (P::HasOrbit) {
            visit(spin_bond[tile][component]);
          }
        }
      }
#pragma unroll
      for (int tile = 0; tile < SpinTensorTiles; ++tile) {
        visit(spin_tensor[tile]);
      }
    }
  };
  const auto accumulators = [&](auto&& visit) {
    visit_moments(visit);
    visit(scalar_mass);
    visit(angular_mass);
    if constexpr (Layout::Foldable && !SlotScan) {
#pragma unroll
      for (int tile = 0; tile < ExtraTiles; ++tile) {
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          visit(extra[tile][component]);
        }
      }
    }
    if constexpr (SlotModes) {
#pragma unroll
      for (int tile = 0; tile < SlotTiles; ++tile) {
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          visit(slot_extra[tile][component]);
        }
      }
    }
    if constexpr (SlotBasis) {
#pragma unroll
      for (int tile = 0; tile < BasisTiles; ++tile) {
#pragma unroll
        for (int entry = 0; entry < Slots; ++entry) {
          visit(basis_slot[tile][entry]);
        }
      }
      visit(slot_mass);
    }
  };
  if (!merge_split_row<Split, Accumulators>(part, thread, split_buffer,
                                            accumulators)) {
    return;
  }

  // === Step 2. Merge the concurrent edge groups and normalize ===
  if constexpr (Groups > 1) {
    visit_moments(
        [](float& value) { value = reduce_channel_groups<EdgeWidth>(value); });
  }
  const auto mix_mode = [&](const float* mixing_row, int mode,
                            const float (&sums)[9]) {
#pragma unroll
    for (int tile = 0; tile < ChannelTiles; ++tile) {
      const int channel = base_channel + tile * EdgeWidth;
      const float weight =
          __ldg(mixing_row + tile * EdgeWidth * radial_modes + mode);
      scalar[tile] = fmaf(weight, sums[0], scalar[tile]);
      if (channel < P::C1) {
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          vector[tile][component] =
              fmaf(weight, sums[1 + component], vector[tile][component]);
        }
      }
      if (channel < P::C2) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          tensor[tile][component] =
              fmaf(weight, sums[4 + component], tensor[tile][component]);
        }
      }
    }
  };
  if (folded) {
    // After the merge of the edge groups, every lane holds the row totals of
    // its channels, and the lane of each extra feature its sums. The
    // coefficients of the pair turn the bare sums into the moments of the
    // amplitude.
#pragma unroll
    for (int tile = 0; tile < ExtraTiles; ++tile) {
#pragma unroll
      for (int component = 0; component < 9; ++component) {
        extra[tile][component] =
            reduce_channel_groups<EdgeWidth>(extra[tile][component]);
      }
    }
    const long pair =
        static_cast<long>(center_type) * args.type_count + fold_type;
    const float2* film_row =
        reinterpret_cast<const float2*>(args.pair_film + pair * Channels * 2) +
        base_channel;
    if constexpr (Fold == Scan::LowRank) {
      constexpr int Direct = P::C1 / EdgeWidth;
      float expanded[ChannelTiles - Direct] = {};
      expand_basis<P, EdgeWidth>(scalar + Direct, args.basis_matrix, 0,
                                 base_channel, expanded);
#pragma unroll
      for (int tile = 0; tile < ChannelTiles - Direct; ++tile) {
        scalar[Direct + tile] = expanded[tile];
      }
    }
    float sums[9];
    gather_extra_feature<EdgeWidth>(extra, radial_modes, sums);
#pragma unroll
    for (int tile = 0; tile < ChannelTiles; ++tile) {
      const int channel = base_channel + tile * EdgeWidth;
      const float2 film = __ldg(film_row + tile * EdgeWidth);
      scalar[tile] = fmaf(film.x, scalar[tile], film.y * sums[0]);
      if (channel < P::C1) {
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          vector[tile][component] = fmaf(film.x, vector[tile][component],
                                         film.y * sums[1 + component]);
        }
      }
      if (channel < P::C2) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          tensor[tile][component] = fmaf(film.x, tensor[tile][component],
                                         film.y * sums[4 + component]);
        }
      }
    }
    if constexpr (HasModes) {
      const float* mixing_row =
          args.pair_mixing + (pair * Channels + base_channel) * radial_modes;
      for (int mode = 0; mode < radial_modes; ++mode) {
        gather_extra_feature<EdgeWidth>(extra, mode, sums);
        mix_mode(mixing_row, mode, sums);
      }
    }
  }
  if constexpr (SlotBasis) {
    // After the merge of the edge groups every group holds the basis sums of
    // the slots. Edge group `g` expands those of slots `g + j * Groups` into
    // the bare channel sums from `C1` on, in increasing order of the basis
    // functions, as a single-type scan does, and the FiLM scale and shift of
    // the pair of the slot turn them into its share of the moments; the merge
    // of the groups then adds the shares of the slots.
    constexpr int Direct = P::C1 / EdgeWidth;
#pragma unroll
    for (int tile = 0; tile < BasisTiles; ++tile) {
#pragma unroll
      for (int entry = 0; entry < Slots; ++entry) {
        basis_slot[tile][entry] =
            reduce_channel_groups<EdgeWidth>(basis_slot[tile][entry]);
      }
    }
    slot_mass = reduce_channel_groups<EdgeWidth>(slot_mass);
    float share[ChannelTiles - Direct] = {};
#pragma unroll
    for (int round = 0; round < Slots / Groups; ++round) {
      const int slot = group + round * Groups;
      float sums[BasisTiles];
#pragma unroll
      for (int tile = 0; tile < BasisTiles; ++tile) {
        sums[tile] = basis_slot[tile][0];
#pragma unroll
        for (int entry = 1; entry < Slots; ++entry) {
          if (entry == slot) {
            sums[tile] = basis_slot[tile][entry];
          }
        }
      }
      const float mass = __shfl_sync(kWarpMask, slot_mass, leader + slot);
      float expanded[ChannelTiles - Direct] = {};
      expand_basis<P, EdgeWidth>(sums, args.basis_matrix, leader, base_channel,
                                 expanded);
      if (slot < slots.count) {
        const long pair = static_cast<long>(center_type) * args.type_count +
                          slot_type(slots, slot);
        const float2* film_row = reinterpret_cast<const float2*>(
                                     args.pair_film + pair * Channels * 2) +
                                 base_channel;
#pragma unroll
        for (int tile = 0; tile < ChannelTiles - Direct; ++tile) {
          const float2 film = __ldg(film_row + (Direct + tile) * EdgeWidth);
          share[tile] += fmaf(film.x, expanded[tile], film.y * mass);
        }
      }
    }
#pragma unroll
    for (int tile = 0; tile < ChannelTiles - Direct; ++tile) {
      scalar[Direct + tile] = reduce_channel_groups<EdgeWidth>(share[tile]);
    }
  }
  if constexpr (SlotModes) {
    // After the merge of the edge groups every group holds the moments of the
    // slots, and the mode mixing of the pair of each slot turns them into the
    // mode share of the moments of every channel.
#pragma unroll
    for (int tile = 0; tile < SlotTiles; ++tile) {
#pragma unroll
      for (int component = 0; component < 9; ++component) {
        slot_extra[tile][component] =
            reduce_channel_groups<EdgeWidth>(slot_extra[tile][component]);
      }
    }
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
      if (slot < slots.count) {
        const long pair = static_cast<long>(center_type) * args.type_count +
                          slot_type(slots, slot);
        const float* mixing_row =
            args.pair_mixing + (pair * Channels + base_channel) * radial_modes;
#pragma unroll
        for (int mode = 0; mode < kFoldedModes; ++mode) {
          if (mode < radial_modes) {
            float sums[9];
#pragma unroll
            for (int component = 0; component < 9; ++component) {
              sums[component] = __shfl_sync(
                  kWarpMask, slot_extra[slot / SlotLanes][component],
                  slot_owner<EdgeWidth>(slot, mode));
            }
            mix_mode(mixing_row, mode, sums);
          }
        }
      }
    }
  }
  // Both masses are broadcast from lane zero, so every lane forms the same
  // normalizers.
  const float scalar_total = warp_sum(scalar_mass) + args.degree_floor;
  const float angular_total = warp_sum(angular_mass) + args.degree_floor;
  const float scalar_norm = rsqrtf(scalar_total);
  const float angular_norm = rsqrtf(angular_total);
  if (thread < 2) {
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputDivisor + thread,
                     sqrtf(thread == 0 ? scalar_total : angular_total));
  }

  // === Step 3. Publish the normalized moments as the saved state ===
  // The lanes of every edge group hold the merged moments after the
  // reduction, so the leading group stores them in the flat state layout.
  float* const moments = args.state_out + node * P::StateStride;
  if (thread < EdgeWidth) {
#pragma unroll
    for (int tile = 0; tile < ChannelTiles; ++tile) {
      moments[P::ScalarOffset + base_channel + tile * EdgeWidth] =
          scalar[tile] * scalar_norm;
    }
#pragma unroll
    for (int tile = 0; tile < AngularTiles; ++tile) {
      const int channel = base_channel + tile * EdgeWidth;
      if (channel < P::C1) {
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          moments[P::VectorOffset + component * P::C1 + channel] =
              vector[tile][component] * angular_norm;
        }
      }
    }
#pragma unroll
    for (int tile = 0; tile < TensorTiles; ++tile) {
      const int channel = base_channel + tile * EdgeWidth;
      if (channel < P::C2) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          moments[P::TensorOffset + component * P::C2 + channel] =
              tensor[tile][component] * angular_norm;
        }
      }
    }
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int component = 0; component < P::HighCount; ++component) {
        if (component % EdgeWidth == base_channel) {
          moments[P::HighOffset + component] =
              high[component / EdgeWidth] * angular_norm;
        }
      }
    }
    if constexpr (SpinMode) {
      // The reduced spin families carry the same squared envelope as every
      // non-scalar geometric moment and therefore share its normalizer.
#pragma unroll
      for (int tile = 0; tile < SpinTiles; ++tile) {
        const int channel = base_channel + tile * EdgeWidth;
        if (channel < P::Cs) {
          moments[P::SpinMagnitude + channel] =
              spin_magnitude[tile] * angular_norm;
          moments[P::SpinCoordination + channel] =
              spin_coordination[tile] * angular_norm;
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            moments[P::SpinVector + component * P::Cs + channel] =
                spin_vector[tile][component] * angular_norm;
            if constexpr (P::HasOrbit) {
              moments[P::SpinBond + component * P::Cs + channel] =
                  spin_bond[tile][component] * angular_norm;
            }
          }
        }
      }
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        if (component % EdgeWidth == base_channel) {
          moments[P::SpinTensor + component] =
              spin_tensor[component / EdgeWidth] * angular_norm;
        }
      }
    }
  }
  if constexpr (SpinMode) {
    // The on-site families are node local. They are written after the
    // division so that an invariant pairing an on-site channel with a
    // neighbour channel carries exactly one neighborhood normalizer.
    if (thread == 0) {
      const SpinTypeWeights weights =
          load_spin_type(args.spin_type, center_type);
      float center_spin[3];
      load_conditioned_spin(args.spin, weights.scale, args.node_begin + node,
                            center_spin);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        moments[P::SpinOnsiteVector + component] =
            weights.vector * center_spin[component];
      }
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        moments[P::SpinOnsiteTensor + component] =
            weights.quadrupole *
            spin_quadrupole_component(center_spin[0], center_spin[1],
                                      center_spin[2], component);
      }
    }
  }
  if (thread == 0) {
    moments[P::MomentWidth] = scalar_norm;
    moments[P::MomentWidth + 1] = angular_norm;
  }
  if constexpr (P::StateStride > P::StateWidth) {
    if (thread < P::StateStride - P::StateWidth) {
      moments[P::StateWidth + thread] = 0.0f;
    }
  }
}

/// Project the Cartesian components of both angular degrees onto their
/// alignment and probe channels. Lanes share the component-channel products
/// of each degree. Each dot product traverses the inputs in channel order.
template <int Channels, int Lmax, int Width>
__device__ __forceinline__ void project_readout(int lane,
                                                const float* matrices,
                                                const float* moments,
                                                float* aligned,
                                                float* probes) {
  using P = Profile<Channels, Lmax, 0>;
  const auto project = [&](const float* input, float* output, int matrix,
                           int components, int inputs, int outputs) {
    for (int index = lane; index < components * outputs; index += Width) {
      const int component = index / outputs;
      const int channel = index % outputs;
      float value = 0.0f;
      for (int k = 0; k < inputs; ++k) {
        value =
            fmaf(input[component * inputs + k],
                 readout_weight<Channels, Lmax>(matrices, matrix, k, channel),
                 value);
      }
      output[index] = value;
    }
  };
  project(moments + P::VectorOffset, aligned,
          matrix_slot(Projection::Alignment, 1), 3, P::C1, P::C1);
  project(moments + P::TensorOffset, aligned + 3 * P::C1,
          matrix_slot(Projection::Alignment, 2), 5, P::C2, P::C2);
  __syncthreads();
  project(aligned, probes, matrix_slot(Projection::Probe, 1), 3, P::C1, P::K1);
  project(aligned + 3 * P::C1, probes + 3 * P::K1,
          matrix_slot(Projection::Probe, 2), 5, P::C2, P::K2);
  __syncthreads();
}

/// Upper-triangular isometric Gram coordinates of one aligned degree.
template <class P, int Components, int Width>
__device__ __forceinline__ void store_gram(const Arguments& args,
                                           long node,
                                           int thread,
                                           const float* aligned,
                                           int base) {
  for (int pair = thread; pair < triangular(Width); pair += P::Threads) {
    int row, column;
    decode_upper_pair(pair, Width, row, column);
    float value = 0.0f;
#pragma unroll
    for (int component = 0; component < Components; ++component) {
      value = fmaf(aligned[component * Width + row],
                   aligned[component * Width + column], value);
    }
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, base + pair,
                     (row == column ? 1.0f : kSqrtTwo) * value);
  }
}

/// The Gram and probe projections both contribute to the aligned moments.
template <class P, int Lmax, int Degree, int Width, int Rank>
__device__ __forceinline__ void gram_gradient(const Arguments& args,
                                              long node,
                                              int lane,
                                              int base,
                                              const float* aligned,
                                              const float* d_probes,
                                              float* d_aligned) {
  constexpr int Components = 2 * Degree + 1;
  for (int channel = lane; channel < Width; channel += P::NodeWidth) {
    float gradient[Components] = {};
    for (int other = 0; other < Width; ++other) {
      const float upstream =
          (channel == other ? 2.0f : kSqrtTwo) *
          load_output_gradient(
              args.descriptor_gradient, args.output_inv_std, node,
              P::OutputStride,
              base + gram_pair_position(channel, other, Width));
#pragma unroll
      for (int component = 0; component < Components; ++component) {
        gradient[component] = fmaf(upstream, aligned[component * Width + other],
                                   gradient[component]);
      }
    }
    for (int probe = 0; probe < Rank; ++probe) {
      const float weight = readout_weight<P::C0, Lmax>(
          args.readout_matrices, matrix_slot(Projection::Probe, Degree, true),
          probe, channel);
#pragma unroll
      for (int component = 0; component < Components; ++component) {
        gradient[component] = fmaf(weight, d_probes[component * Rank + probe],
                                   gradient[component]);
      }
    }
#pragma unroll
    for (int component = 0; component < Components; ++component) {
      d_aligned[component * Width + channel] = gradient[component];
    }
  }
}

// === Forward readout ===

// The invariant readout of the nodes whose moments the edge scan published:
// the degree alignment, the probe projections and every invariant block of
// the descriptor except the two divisors, which the scan emits itself, or
// which the readout copies from ``divisors`` when it is launched apart from
// the scan. One warp owns one node, as in the scan. The readout is a launch of
// its own because the radial table rows that bound the scan are served by L1,
// whose capacity follows the carveout the scan's shared memory selects; the
// readout buffers of a resident node would double that carveout at full
// occupancy.
template <int Channels, int Lmax, int SpinMode>
__global__ __launch_bounds__(kWarpSize) void forward_readout_kernel(
    Arguments args) {
  using P = Profile<Channels, Lmax, SpinMode>;
  const int thread = threadIdx.x;
  const long node = blockIdx.x;
  if (node >= args.node_count) {
    return;
  }
  const int center_type = static_cast<int>(args.atype[args.node_begin + node]);
  __shared__ float moments[P::MomentWidth];
  stage_shared<P::MomentWidth, P::Threads>(
      moments, args.state_out + node * P::StateStride, thread);
  __syncthreads();

  // === Step 1. Align and project the wide degrees ===
  __shared__ float aligned[P::AlignedWidth];
  __shared__ float probes[P::ProbeWidth];
  project_readout<Channels, Lmax, P::Threads>(thread, args.readout_matrices,
                                              moments, aligned, probes);

  // === Step 2. Emit the invariant blocks ===
  if (args.divisors != nullptr && thread < 2) {
    args.descriptor[node * P::OutputStride + P::OutputDivisor + thread] =
        args.divisors[node * 2 + thread];
  }
  if constexpr (P::OutputStride > P::OutputWidth) {
    if (thread < P::OutputStride - P::OutputWidth) {
      args.descriptor[node * P::OutputStride + P::OutputWidth + thread] = 0.0f;
    }
  }
  for (int channel = thread; channel < Channels; channel += P::Threads) {
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputScalar + channel,
                     moments[P::ScalarOffset + channel]);
    store_descriptor(
        args.descriptor, args.output_mean, args.output_inv_std, node,
        P::OutputStride, P::OutputType + channel,
        __ldg(args.type_embedding + static_cast<long>(center_type) * Channels +
              channel));
  }

  store_gram<P, 3, P::C1>(args, node, thread, aligned, P::OutputGram1);
  store_gram<P, 5, P::C2>(args, node, thread, aligned + 3 * P::C1,
                          P::OutputGram2);
  if constexpr (Lmax >= 3) {
    if (thread < Lmax - 2) {
      const int offset = P::HighOffset + (thread == 0 ? 0 : P::High3);
      const int count = 2 * (3 + thread) + 1;
      float value = 0.0f;
      for (int component = 0; component < count; ++component) {
        const float moment = moments[offset + component];
        value = fmaf(moment, moment, value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputGram3 + thread, value);
    }
  }

  for (int output = thread; output < P::Bis112; output += P::Threads) {
    const int tensor_index = output % P::K2;
    int first, second;
    decode_upper_pair(output / P::K2, P::K1, first, second);
    float packed[5];
    float left[3];
    float right[3];
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      packed[component] = probes[3 * P::K1 + component * P::K2 + tensor_index];
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      left[component] = probes[component * P::K1 + first];
      right[component] = probes[component * P::K1 + second];
    }
    float product[3];
    matrix_vector(packed_to_stf(packed), right, product);
    const float value =
        -kInvSqrtFive *
        (left[0] * product[0] + left[1] * product[1] + left[2] * product[2]);
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputBis112 + output,
                     (first == second ? 1.0f : kSqrtTwo) * value);
  }

  if (thread < P::Bis222) {
    constexpr int entries[4][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    constexpr float scales[4] = {1.0f, kSqrtThree, kSqrtThree, 1.0f};
    Matrix3 matrices[3];
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      float packed[5];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + entries[thread][axis]];
      }
      matrices[axis] = packed_to_stf(packed);
    }
    const float value =
        kBis222Scale *
        matrix_trace(matrix_product(matrix_product(matrices[0], matrices[1]),
                                    matrices[2]));
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputBis222 + thread,
                     scales[thread] * value);
  }

  if constexpr (Lmax >= 3) {
    // The terms of one output are dealt to the lanes of the warp, and one
    // reduction per output completes it.
    for (int record = 0; record < args.coupling_count; ++record) {
      const auto [degrees, nonzero_begin, nonzero_count, probe_begin,
                  probe_count, coordinate] =
          coupling_record(args.coupling_meta, record);
      for (int output = 0; output < probe_count; ++output) {
        const Triple indices =
            decode_triple(__ldg(args.coupling_entry + probe_begin + output));
        float value = 0.0f;
        for (int term = thread; term < nonzero_count; term += P::Threads) {
          const Triple component =
              decode_triple(__ldg(args.coupling_entry + nonzero_begin + term));
          const float weight =
              __ldg(args.coupling_value + nonzero_begin + term);
          const float first =
              probe_value<Channels, Lmax>(probes, moments, degrees[0],
                                          component.index[0], indices.index[0]);
          const float second =
              probe_value<Channels, Lmax>(probes, moments, degrees[1],
                                          component.index[1], indices.index[1]);
          const float third =
              probe_value<Channels, Lmax>(probes, moments, degrees[2],
                                          component.index[2], indices.index[2]);
          value = fmaf(weight * first * second, third, value);
        }
        value = warp_sum(value);
        if (thread == 0) {
          store_descriptor(
              args.descriptor, args.output_mean, args.output_inv_std, node,
              P::OutputStride, coordinate + output,
              value * __ldg(args.coupling_value + probe_begin + output));
        }
      }
    }
  }

  for (int output = thread; output < P::Quartic; output += P::Threads) {
    const int vector_index = output % P::K1;
    const int tensor_index = output / P::K1;
    float packed[5];
    float value[3];
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      packed[component] = probes[3 * P::K1 + component * P::K2 + tensor_index];
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      value[component] = probes[component * P::K1 + vector_index];
    }
    float product[3];
    matrix_vector(packed_to_stf(packed), value, product);
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputQuartic + output,
                     product[0] * product[0] + product[1] * product[1] +
                         product[2] * product[2]);
  }

  // === Step 3. Emit the spin invariants of even spin order ===
  if constexpr (SpinMode) {
    for (int pair = thread; pair < P::SpinGramVector; pair += P::Threads) {
      int row, column;
      decode_upper_pair(pair, P::SpinVectorWidth, row, column);
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value = fmaf(spin_vector_value<Channels, Lmax, SpinMode>(
                         moments, component, row),
                     spin_vector_value<Channels, Lmax, SpinMode>(
                         moments, component, column),
                     value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinGramVector + pair,
                       (row == column ? 1.0f : kSqrtTwo) * value);
    }
    if (thread < P::SpinGramTensor) {
      int row, column;
      decode_spin_tensor_pair(thread, row, column);
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        value = fmaf(spin_tensor_value<Channels, Lmax, SpinMode>(
                         moments, component, row),
                     spin_tensor_value<Channels, Lmax, SpinMode>(
                         moments, component, column),
                     value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinGramTensor + thread,
                       (row == column ? 1.0f : kSqrtTwo) * value);
    }
    // Cross Gram against the unaligned geometric degree-two moments. Both
    // factors have even spin order, and with a unit direction the on-site row
    // evaluates to the single-ion anisotropy sum over neighbours.
    for (int output = thread; output < P::SpinCross; output += P::Threads) {
      const int probe = output / P::C2;
      const int channel = output % P::C2;
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        value =
            fmaf(spin_tensor_value<Channels, Lmax, SpinMode>(moments, component,
                                                             probe),
                 moments[P::TensorOffset + component * P::C2 + channel], value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinCross + output,
                       value);
    }
    for (int channel = thread; channel < P::Cs; channel += P::Threads) {
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinMagnitude + channel,
                       moments[P::SpinMagnitude + channel]);
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride,
                       P::OutputSpinCoordination + channel,
                       moments[P::SpinCoordination + channel]);
    }
  }
}

// === Node readout backward ===

// The four symmetric 222 outputs are
//   k * {tr(Q0^3), sqrt(3) tr(Q0^2 Q1), sqrt(3) tr(Q0 Q1^2), tr(Q1^3)}.
// Their gradients need only Q0^2, Q1^2, and the symmetrized Q0 Q1 product, so
// evaluating this closed form inside the node backward avoids a second probe
// projection and the associated global gradient checkpoint.
template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ void add_bis222_probe_gradient(
    int lane,
    long node,
    const Arguments& args,
    const float* __restrict__ probes,
    float (&d_tensor)[5]) {
  using P = Profile<Channels, Lmax, SpinMode>;
  float packed_0[5];
  float packed_1[5];
#pragma unroll
  for (int component = 0; component < 5; ++component) {
    packed_0[component] = probes[component * P::K2 + 0];
    packed_1[component] = probes[component * P::K2 + 1];
  }
  const Matrix3 matrix_0 = packed_to_stf(packed_0);
  const Matrix3 matrix_1 = packed_to_stf(packed_1);
  const float gradient_000 =
      kBis222Scale * load_output_gradient(args.descriptor_gradient,
                                          args.output_inv_std, node,
                                          P::OutputStride, P::OutputBis222 + 0);
  const float gradient_001 =
      kBis222Scale * kSqrtThree *
      load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                           P::OutputStride, P::OutputBis222 + 1);
  const float gradient_011 =
      kBis222Scale * kSqrtThree *
      load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                           P::OutputStride, P::OutputBis222 + 2);
  const float gradient_111 =
      kBis222Scale * load_output_gradient(args.descriptor_gradient,
                                          args.output_inv_std, node,
                                          P::OutputStride, P::OutputBis222 + 3);

  Matrix3 matrix_gradient{};
#pragma unroll
  for (int row = 0; row < 3; ++row) {
#pragma unroll
    for (int column = 0; column < 3; ++column) {
      float product_00 = 0.0f;
      float product_11 = 0.0f;
      float product_01 = 0.0f;
      float product_10 = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 3; ++inner) {
        product_00 = fmaf(matrix_0.value[row][inner],
                          matrix_0.value[inner][column], product_00);
        product_11 = fmaf(matrix_1.value[row][inner],
                          matrix_1.value[inner][column], product_11);
        product_01 = fmaf(matrix_0.value[row][inner],
                          matrix_1.value[inner][column], product_01);
        product_10 = fmaf(matrix_1.value[row][inner],
                          matrix_0.value[inner][column], product_10);
      }
      matrix_gradient.value[row][column] =
          lane == 0 ? 3.0f * gradient_000 * product_00 +
                          gradient_001 * (product_01 + product_10) +
                          gradient_011 * product_11
                    : gradient_001 * product_00 +
                          gradient_011 * (product_01 + product_10) +
                          3.0f * gradient_111 * product_11;
    }
  }
  float packed_gradient[5];
  matrix_gradient_to_packed(matrix_gradient, packed_gradient);
#pragma unroll
  for (int component = 0; component < 5; ++component) {
    d_tensor[component] += packed_gradient[component];
  }
}

// Index of one coupling operand among the targets of the coupling VJP: the
// probe layout for degrees one and two, followed by the single-channel high
// degrees in the order of the moment layout.
template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ int coupling_target(int degree,
                                               int component,
                                               int rank_index) {
  using P = Profile<Channels, Lmax, SpinMode>;
  if (degree == 1) {
    return component * P::K1 + rank_index;
  }
  if (degree == 2) {
    return 3 * P::K1 + component * P::K2 + rank_index;
  }
  return P::ProbeWidth + (degree == 3 ? 0 : P::High3) + component;
}

// VJP of every sparse coupling of one node, evaluated by the lanes of its node
// group together. Each (output, term) pair of a record contributes to the
// three operands it reads, and the pairs are dealt to the lanes in a fixed
// order. Every lane accumulates into a private shared-memory row indexed by
// `coupling_target`, and the rows are folded in lane order into `total`, so
// the result is deterministic while no lane walks more than its share of the
// pairs. Equal degrees occupy several operand slots of one record and receive
// one contribution per slot.
template <int Channels, int Lmax, int SpinMode, int NodeLanes>
__device__ __forceinline__ void coupling_gradient(
    int lane,
    long node,
    const Arguments& args,
    const float* __restrict__ probes,
    const float* __restrict__ moments,
    float* __restrict__ rows,
    float* __restrict__ total) {
  using P = Profile<Channels, Lmax, SpinMode, NodeLanes>;
  constexpr int Width = P::NodeWidth;
  constexpr int Targets = P::ProbeWidth + P::HighCount;
  float* row = rows + lane * Targets;
#pragma unroll
  for (int target = 0; target < Targets; ++target) {
    row[target] = 0.0f;
  }
  for (int record = 0; record < args.coupling_count; ++record) {
    const auto [degrees, nonzero_begin, nonzero_count, probe_begin, probe_count,
                coordinate] = coupling_record(args.coupling_meta, record);
    const int pairs = probe_count * nonzero_count;
    if (pairs == 0) {
      continue;
    }
    int output = lane / nonzero_count;
    int term = lane - output * nonzero_count;
    for (int pair = lane; pair < pairs; pair += Width) {
      const Triple indices =
          decode_triple(__ldg(args.coupling_entry + probe_begin + output));
      const Triple component =
          decode_triple(__ldg(args.coupling_entry + nonzero_begin + term));
      const float weight =
          __ldg(args.coupling_value + probe_begin + output) *
          __ldg(args.coupling_value + nonzero_begin + term) *
          load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                               node, P::OutputStride, coordinate + output);
      float operand[3];
#pragma unroll
      for (int slot = 0; slot < 3; ++slot) {
        operand[slot] = probe_value<Channels, Lmax>(
            probes, moments, degrees[slot], component.index[slot],
            indices.index[slot]);
      }
#pragma unroll
      for (int slot = 0; slot < 3; ++slot) {
        row[coupling_target<Channels, Lmax, SpinMode>(
            degrees[slot], component.index[slot], indices.index[slot])] +=
            weight * operand[(slot + 1) % 3] * operand[(slot + 2) % 3];
      }
      term += Width;
      while (term >= nonzero_count) {
        term -= nonzero_count;
        ++output;
      }
    }
  }
  __syncthreads();
  for (int target = lane; target < Targets; target += Width) {
    float sum = 0.0f;
    for (int source = 0; source < Width; ++source) {
      sum += rows[source * Targets + target];
    }
    total[target] = sum;
  }
  __syncthreads();
}

// A warp processes one node per lane group. Inactive groups reuse the last
// valid node to reach every barrier and suppress their stores.
template <int Channels, int Lmax, int SpinMode, int NodeLanes>
__global__ __launch_bounds__(
    Profile<Channels, Lmax, SpinMode, NodeLanes>::Threads,
    2) void node_backward_kernel(Arguments args) {
  using P = Profile<Channels, Lmax, SpinMode, NodeLanes>;
  const int thread = threadIdx.x;
  const int group = thread / P::NodeWidth;
  const int lane = thread & (P::NodeWidth - 1);
  const long candidate = static_cast<long>(blockIdx.x) * P::NodeGroups + group;
  const bool active = candidate < args.node_count;
  const long node = active ? candidate : args.node_count - 1;
  const long state_offset = node * P::StateStride;
  if constexpr (Lmax >= 3) {
    // The stages below read the descriptor cotangent of the node many times,
    // mostly from loops whose loads feed the arithmetic of the same
    // iteration, so the first touch of each of its lines would otherwise wait
    // for the one before it. Degrees three and four hold a shared-memory
    // footprint that leaves few warps per multiprocessor to hide those waits,
    // so the node's lines are requested up front. The output scale and the
    // readout matrices are shared by every node and stay cached after the
    // first warp has read them.
    prefetch_lines<CacheLevel::L1>(
        args.descriptor_gradient + node * P::OutputStride, P::OutputWidth, lane,
        P::NodeWidth);
  }

  __shared__ float moments_storage[P::NodeGroups * P::MomentWidth];
  float* moments = moments_storage + group * P::MomentWidth;
  stage_shared<P::MomentWidth, P::NodeWidth>(moments, args.state + state_offset,
                                             lane);
  const float scalar_norm = __ldg(args.state + state_offset + P::MomentWidth);
  const float angular_norm =
      __ldg(args.state + state_offset + P::MomentWidth + 1);
  __syncthreads();

  __shared__ float aligned_storage[P::NodeGroups * P::AlignedWidth];
  float* aligned = aligned_storage + group * P::AlignedWidth;
  __shared__ float probes_storage[P::NodeGroups * P::ProbeWidth];
  float* probes = probes_storage + group * P::ProbeWidth;
  project_readout<Channels, Lmax, P::NodeWidth>(lane, args.readout_matrices,
                                                moments, aligned, probes);

  // Sparse-coupling VJP of the node, one private accumulation row per lane
  // and the folded total per node group.
  constexpr int CouplingTargets = P::ProbeWidth + P::HighCount;
  constexpr int PrivateCouplingWidth =
      Lmax >= 3 ? P::NodeWidth * CouplingTargets : 0;
  constexpr int ScratchWidth = PrivateCouplingWidth > P::MomentWidth
                                   ? PrivateCouplingWidth
                                   : P::MomentWidth;
  __shared__ float scratch[P::NodeGroups * ScratchWidth];
  float* node_scratch = scratch + group * ScratchWidth;
  __shared__ float
      coupling_storage[Lmax >= 3 ? P::NodeGroups * CouplingTargets : 1];
  const float* coupling = coupling_storage + group * CouplingTargets;
  if constexpr (Lmax >= 3) {
    coupling_gradient<Channels, Lmax, SpinMode, NodeLanes>(
        lane, node, args, probes, moments, node_scratch,
        coupling_storage + group * CouplingTargets);
  }

  __shared__ float d_probes_storage[P::NodeGroups * P::ProbeWidth];
  float* d_probes = d_probes_storage + group * P::ProbeWidth;
  if (lane < P::K1) {
    float d_vector[3] = {};
    for (int output = 0; output < P::Bis112; ++output) {
      const int tensor_index = output % P::K2;
      int first, second;
      decode_upper_pair(output / P::K2, P::K1, first, second);
      if (lane != first && lane != second) {
        continue;
      }
      float packed[5];
      float other[3];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + tensor_index];
      }
      const int other_index = lane == first ? second : first;
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        other[component] = probes[component * P::K1 + other_index];
      }
      const float gradient =
          -kInvSqrtFive * (first == second ? 2.0f : kSqrtTwo) *
          load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                               node, P::OutputStride, P::OutputBis112 + output);
      float product[3];
      matrix_vector(packed_to_stf(packed), other, product);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[component] =
            fmaf(gradient, product[component], d_vector[component]);
      }
    }
    for (int tensor_index = 0; tensor_index < P::K2; ++tensor_index) {
      const float gradient = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputQuartic + tensor_index * P::K1 + lane);
      float packed[5];
      float value[3];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + tensor_index];
      }
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value[component] = probes[component * P::K1 + lane];
      }
      const Matrix3 matrix = packed_to_stf(packed);
      float first[3];
      float second[3];
      matrix_vector(matrix, value, first);
      matrix_vector(matrix, first, second);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[component] =
            fmaf(2.0f * gradient, second[component], d_vector[component]);
      }
    }
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[component] += coupling[component * P::K1 + lane];
      }
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      d_probes[component * P::K1 + lane] = d_vector[component];
    }
  }

  if (lane < P::K2) {
    float d_tensor[5] = {};
    add_bis222_probe_gradient<Channels, Lmax, SpinMode>(
        lane, node, args, probes + 3 * P::K1, d_tensor);
    for (int output = lane; output < P::Bis112; output += P::K2) {
      int first, second;
      decode_upper_pair(output / P::K2, P::K1, first, second);
      float left[3];
      float right[3];
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        left[component] = probes[component * P::K1 + first];
        right[component] = probes[component * P::K1 + second];
      }
      const float gradient =
          -kInvSqrtFive * (first == second ? 1.0f : kSqrtTwo) *
          load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                               node, P::OutputStride, P::OutputBis112 + output);
      Matrix3 matrix{};
#pragma unroll
      for (int row = 0; row < 3; ++row) {
#pragma unroll
        for (int column = 0; column < 3; ++column) {
          matrix.value[row][column] = gradient * left[row] * right[column];
        }
      }
      float packed_gradient[5];
      matrix_gradient_to_packed(matrix, packed_gradient);
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[component] += packed_gradient[component];
      }
    }
    for (int vector_index = 0; vector_index < P::K1; ++vector_index) {
      const float gradient = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputQuartic + lane * P::K1 + vector_index);
      float packed[5];
      float value[3];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] = probes[3 * P::K1 + component * P::K2 + lane];
      }
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value[component] = probes[component * P::K1 + vector_index];
      }
      float product[3];
      matrix_vector(packed_to_stf(packed), value, product);
      Matrix3 matrix{};
#pragma unroll
      for (int row = 0; row < 3; ++row) {
#pragma unroll
        for (int column = 0; column < 3; ++column) {
          matrix.value[row][column] =
              2.0f * gradient * product[row] * value[column];
        }
      }
      float packed_gradient[5];
      matrix_gradient_to_packed(matrix, packed_gradient);
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[component] += packed_gradient[component];
      }
    }
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[component] += coupling[3 * P::K1 + component * P::K2 + lane];
      }
    }
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      d_probes[3 * P::K1 + component * P::K2 + lane] = d_tensor[component];
    }
  }
  __syncthreads();

  __shared__ float d_aligned_storage[P::NodeGroups * P::AlignedWidth];
  float* d_aligned = d_aligned_storage + group * P::AlignedWidth;
  gram_gradient<P, Lmax, 1, P::C1, P::K1>(args, node, lane, P::OutputGram1,
                                          aligned, d_probes, d_aligned);
  gram_gradient<P, Lmax, 2, P::C2, P::K2>(
      args, node, lane, P::OutputGram2, aligned + 3 * P::C1,
      d_probes + 3 * P::K1, d_aligned + 3 * P::C1);
  __syncthreads();

  // The barrier in coupling_gradient ends the lifetime of the private
  // rows. Only the folded totals are needed by the moment VJP.
  float* d_moments = node_scratch;
  for (int channel = lane; channel < Channels; channel += P::NodeWidth) {
    d_moments[P::ScalarOffset + channel] =
        load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                             node, P::OutputStride, P::OutputScalar + channel);
  }
  for (int channel = lane; channel < P::C1; channel += P::NodeWidth) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      float value = 0.0f;
      for (int output = 0; output < P::C1; ++output) {
        value = fmaf(
            d_aligned[component * P::C1 + output],
            readout_weight<Channels, Lmax>(
                args.readout_matrices,
                matrix_slot(Projection::Alignment, 1, true), output, channel),
            value);
      }
      d_moments[P::VectorOffset + component * P::C1 + channel] = value;
    }
  }
  if (lane < P::C2) {
    // The spin cross Gram contracts the spin quadrupoles against the
    // unaligned degree-two moments, so its cotangent joins this channel here
    // rather than passing through the alignment transpose above.
    float cross[P::HasOrbit ? 2 : 1];
    if constexpr (P::HasOrbit) {
#pragma unroll
      for (int probe = 0; probe < 2; ++probe) {
        cross[probe] = load_output_gradient(
            args.descriptor_gradient, args.output_inv_std, node,
            P::OutputStride, P::OutputSpinCross + probe * P::C2 + lane);
      }
    }
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      float value = 0.0f;
      for (int output = 0; output < P::C2; ++output) {
        value =
            fmaf(d_aligned[3 * P::C1 + component * P::C2 + output],
                 readout_weight<Channels, Lmax>(
                     args.readout_matrices,
                     matrix_slot(Projection::Alignment, 2, true), output, lane),
                 value);
      }
      if constexpr (P::HasOrbit) {
#pragma unroll
        for (int probe = 0; probe < 2; ++probe) {
          value = fmaf(cross[probe],
                       spin_tensor_value<Channels, Lmax, SpinMode>(
                           moments, component, probe),
                       value);
        }
      }
      d_moments[P::TensorOffset + component * P::C2 + lane] = value;
    }
  }
  if constexpr (Lmax >= 3) {
    if (lane < Lmax - 2) {
      const int degree = 3 + lane;
      const int offset = P::HighOffset + (lane == 0 ? 0 : P::High3);
      const int count = 2 * degree + 1;
      const float gram =
          2.0f * load_output_gradient(args.descriptor_gradient,
                                      args.output_inv_std, node,
                                      P::OutputStride, P::OutputGram3 + lane);
      const float* high_coupling =
          coupling + P::ProbeWidth + (lane == 0 ? 0 : P::High3);
      for (int component = 0; component < count; ++component) {
        d_moments[offset + component] =
            fmaf(gram, moments[offset + component], high_coupling[component]);
      }
    }
  }

  // === Spin readout VJP and on-site magnetic gradient ===
  if constexpr (SpinMode) {
    float onsite_vector[3] = {0.0f, 0.0f, 0.0f};
    float onsite_tensor[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int channel = lane; channel < P::SpinVectorWidth;
         channel += P::NodeWidth) {
      float gradient[3] = {0.0f, 0.0f, 0.0f};
      for (int other = 0; other < P::SpinVectorWidth; ++other) {
        const float upstream =
            (channel == other ? 2.0f : kSqrtTwo) *
            load_output_gradient(
                args.descriptor_gradient, args.output_inv_std, node,
                P::OutputStride,
                P::OutputSpinGramVector +
                    gram_pair_position(channel, other, P::SpinVectorWidth));
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          gradient[component] =
              fmaf(upstream,
                   spin_vector_value<Channels, Lmax, SpinMode>(
                       moments, component, other),
                   gradient[component]);
        }
      }
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        if (channel == 0) {
          // The on-site family carries no normalizer, so its cotangent leaves
          // through the magnetic gradient below and must not reach the edge
          // scan or the mass VJP.
          onsite_vector[component] = gradient[component];
          d_moments[P::SpinOnsiteVector + component] = 0.0f;
        } else {
          const int coordinate =
              spin_vector_offset<Channels, Lmax, SpinMode>(component, channel);
          d_moments[coordinate] = gradient[component];
        }
      }
    }
    if (lane < 2) {
      float gradient[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int entry = 0; entry < P::SpinGramTensor; ++entry) {
        int row, column;
        decode_spin_tensor_pair(entry, row, column);
        if (lane != row && lane != column) {
          continue;
        }
        const int other = lane == row ? column : row;
        const float upstream =
            (row == column ? 2.0f : kSqrtTwo) *
            load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                                 node, P::OutputStride,
                                 P::OutputSpinGramTensor + entry);
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          gradient[component] =
              fmaf(upstream,
                   spin_tensor_value<Channels, Lmax, SpinMode>(
                       moments, component, other),
                   gradient[component]);
        }
      }
      for (int channel = 0; channel < (P::HasOrbit ? P::C2 : 0); ++channel) {
        const float upstream = load_output_gradient(
            args.descriptor_gradient, args.output_inv_std, node,
            P::OutputStride, P::OutputSpinCross + lane * P::C2 + channel);
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          gradient[component] = fmaf(
              upstream, moments[P::TensorOffset + component * P::C2 + channel],
              gradient[component]);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          onsite_tensor[component] = gradient[component];
          d_moments[P::SpinOnsiteTensor + component] = 0.0f;
        }
      } else {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          d_moments[P::SpinTensor + component] = gradient[component];
        }
      }
    }
    for (int channel = lane; channel < P::Cs; channel += P::NodeWidth) {
      d_moments[P::SpinMagnitude + channel] = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputSpinMagnitude + channel);
      d_moments[P::SpinCoordination + channel] = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputSpinCoordination + channel);
    }
    // Lane zero owns both on-site cotangents, so the magnetic gradient of the
    // centre closes here without a shuffle.
    if (active && lane == 0) {
      const int center_type =
          static_cast<int>(args.atype[args.node_begin + node]);
      const SpinTypeWeights weights =
          load_spin_type(args.spin_type, center_type);
      float center_spin[3];
      load_conditioned_spin(args.spin, weights.scale, args.node_begin + node,
                            center_spin);
      float quadrupole[3];
      spin_quadrupole_vjp(onsite_tensor, 1.0f, center_spin, quadrupole);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        args.spin_gradient[node * 3 + component] =
            weights.scale * fmaf(weights.quadrupole, quadrupole[component],
                                 weights.vector * onsite_vector[component]);
      }
    }
  }
  __syncthreads();

  // === Normalizer VJPs ===
  // The scalar and non-scalar blocks carry independent envelope masses, so
  // each contributes its own smooth normalizer cotangent.
  float scalar_dot = 0.0f;
  float angular_dot = 0.0f;
  for (int coordinate = lane; coordinate < P::MomentWidth;
       coordinate += P::NodeWidth) {
    const float product = d_moments[coordinate] * moments[coordinate];
    if (coordinate < Channels) {
      scalar_dot += product;
    } else {
      angular_dot += product;
    }
  }
  const unsigned node_mask = subwarp_mask<P::NodeWidth>(group * P::NodeWidth);
  scalar_dot = subwarp_sum<P::NodeWidth>(scalar_dot, node_mask);
  angular_dot = subwarp_sum<P::NodeWidth>(angular_dot, node_mask);
  // Each mass reaches the output twice: through the moments it normalizes,
  // whose cotangent carries the factor -n^2/2, and through its own divisor
  // sqrt(mass + floor), whose derivative is n/2.
  const float scalar_mass_gradient =
      0.5f * scalar_norm *
      (load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                            P::OutputStride, P::OutputDivisor + 0) -
       scalar_dot * scalar_norm);
  const float angular_mass_gradient =
      0.5f * angular_norm *
      (load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                            P::OutputStride, P::OutputDivisor + 1) -
       angular_dot * angular_norm);
  for (int coordinate = lane; coordinate < P::MomentWidth;
       coordinate += P::NodeWidth) {
    const float value = d_moments[coordinate] *
                        (coordinate < Channels ? scalar_norm : angular_norm);
    if (active) {
      args.moment_gradient[node * P::StateStride + coordinate] = value;
    }
  }
  if (active && lane == 0) {
    args.moment_gradient[node * P::StateStride + P::MomentWidth] =
        scalar_mass_gradient;
    args.moment_gradient[node * P::StateStride + P::MomentWidth + 1] =
        angular_mass_gradient;
  }
}

// === Edge recomputation backward ===

__device__ __forceinline__ void clear_vector(float* gradient, long edge) {
  if (gradient) {
    gradient[edge * 3] = 0.0f;
    gradient[edge * 3 + 1] = 0.0f;
    gradient[edge * 3 + 2] = 0.0f;
  }
}

/// Zero the stored cotangents of an edge that contributes nothing. A backward
/// that assembles the force itself may skip either store.
template <int SpinMode>
__device__ __forceinline__ void clear_edge_cotangents(const Arguments& args,
                                                      long edge) {
  clear_vector(args.edge_gradient, edge);
  if constexpr (SpinMode) {
    clear_vector(args.edge_spin_gradient, edge);
  }
}

template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          bool Bridged,
          bool Canonical,
          typename index_t,
          int Warps,
          bool Windowed,
          int Split,
          Scan Fold>
__global__ __launch_bounds__(
    Warps * Split * kWarpSize,
    edge_resident_warps<Channels, Lmax, HasModes, SpinMode, true>(
        Fold, Windowed ? Warps : 0) /
        (Warps * Split)) void edge_backward_kernel(Arguments args) {
  using P = Profile<Channels, Lmax, SpinMode>;
  enter_edge_scan<Channels, Lmax, HasModes, SpinMode, Canonical, true, Fold>(
      args);
  constexpr int EdgeWidth = P::BackwardEdgeWidth;
  using Layout =
      EdgeLayout<P, EdgeWidth, HasModes, Canonical, Fold, Warps, Windowed>;
  constexpr int Groups = Layout::Groups;
  constexpr int ChannelTiles = Layout::ChannelTiles;
  constexpr int AngularTiles = Layout::AngularTiles;
  constexpr int TensorTiles = Layout::TensorTiles;
  constexpr int HighTiles = Layout::HighTiles;
  constexpr bool SlotScan = Layout::SlotScan;
  constexpr bool SlotBasis = Layout::SlotBasis;
  constexpr bool SlotModes = Layout::SlotModes;
  constexpr int Slots = Layout::Slots;
  constexpr int SlotLanes = Layout::SlotLanes;
  constexpr int ExtraTiles = Layout::ExtraTiles;
  const auto scan_position = scan_row<Warps, Split>(args, blockIdx.x);
  const int thread = threadIdx.x % kWarpSize;
  const int warp = scan_position.warp;
  const int part = scan_position.part;
  const long node = scan_position.node;
  const bool active = scan_position.active;
  const int base_channel = thread & (EdgeWidth - 1);
  const int group = thread / EdgeWidth;
  const int leader = group * EdgeWidth;
  const unsigned mask = subwarp_mask<EdgeWidth>(leader);
  const auto* destination_order =
      static_cast<const index_t*>(args.destination_order);
  const int center_type = static_cast<int>(args.atype[args.node_begin + node]);
  const int radial_modes = HasModes ? args.radial_modes : 0;
  const long gradient_offset = node * P::StateStride;
  const float scalar_mass_gradient =
      __ldg(args.moment_gradient + gradient_offset + P::MomentWidth);
  const float angular_mass_gradient =
      __ldg(args.moment_gradient + gradient_offset + P::MomentWidth + 1);
  // Only a bridged specialization carries the analytical pair potential, and
  // its descriptor-only backward still runs without one. Half of every pair
  // energy belongs to the destination, so the half and the node's energy
  // cotangent fold into one weight of the radial slope.
  const bool has_pair = Bridged && args.pair_table != nullptr;
  const float pair_weight =
      has_pair ? 0.5f * static_cast<float>(args.pair_seed[node]) : 0.0f;
  float pair_energy = 0.0f;

  // The scalar cotangent is one vector of width C0 that every edge rereads.
  // Holding it in registers costs one entry per channel tile and spills the
  // widest profiles; shared memory serves it as a conflict-free broadcast
  // because concurrent edge groups address identical channels. The warps of
  // a shared row stage it together, each its own share of the channels.
  __shared__ float scalar_gradient_storage[Warps][Channels];
  float* const scalar_gradient = scalar_gradient_storage[warp];
  for (int channel = part * kWarpSize + thread; channel < Channels;
       channel += Split * kWarpSize) {
    scalar_gradient[channel] = __ldg(args.moment_gradient + gradient_offset +
                                     P::ScalarOffset + channel);
  }
  // The reduced spin cotangent is a node constant that every edge rereads and
  // that every lane of a group needs in full, so it is staged in shared
  // memory for the same reason as the scalar cotangent above.
  __shared__ float spin_gradient_storage[SpinMode ? Warps : 1]
                                        [SpinMode ? P::SpinEdgeWidth : 1];
  float* const spin_gradient = SpinMode ? spin_gradient_storage[warp] : nullptr;
  if constexpr (SpinMode) {
    for (int coordinate = part * kWarpSize + thread;
         coordinate < P::SpinEdgeWidth; coordinate += Split * kWarpSize) {
      spin_gradient[coordinate] = __ldg(args.moment_gradient + gradient_offset +
                                        P::SpinOffset + coordinate);
    }
  }
  float d_vector[AngularTiles][3] = {};
  float d_tensor[TensorTiles][5] = {};
  float d_high[HighTiles > 0 ? HighTiles : 1] = {};
#pragma unroll
  for (int tile = 0; tile < AngularTiles; ++tile) {
    const int channel = base_channel + tile * EdgeWidth;
    if (channel < P::C1) {
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[tile][component] =
            __ldg(args.moment_gradient + gradient_offset + P::VectorOffset +
                  component * P::C1 + channel);
      }
    }
  }
#pragma unroll
  for (int tile = 0; tile < TensorTiles; ++tile) {
    const int channel = base_channel + tile * EdgeWidth;
    if (channel < P::C2) {
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[tile][component] =
            __ldg(args.moment_gradient + gradient_offset + P::TensorOffset +
                  component * P::C2 + channel);
      }
    }
  }
  if constexpr (Lmax >= 3) {
#pragma unroll
    for (int component = 0; component < P::HighCount; ++component) {
      if (component % EdgeWidth == base_channel) {
        d_high[component / EdgeWidth] = __ldg(
            args.moment_gradient + gradient_offset + P::HighOffset + component);
      }
    }
  }

  // Explicitly aligned when active: the pairwise mode residual reads these rows
  // as float4. Slotted scans evaluate mode profiles directly without caching.
  constexpr bool NeedsModeCache = HasModes && !SlotScan;
  alignas(NeedsModeCache ? 16 : 4)
      __shared__ float mode_cache[NeedsModeCache ? Warps * Split : 1]
                                 [NeedsModeCache ? Groups * kModeStride : 1];
  alignas(NeedsModeCache ? 16 : 4) __shared__ float
      mode_derivative_cache[NeedsModeCache ? Warps * Split : 1]
                           [NeedsModeCache ? Groups * kModeStride : 1];
  const int mode_offset = NeedsModeCache ? group * kModeStride : 0;
  float* modes =
      NeedsModeCache ? mode_cache[warp + part] + mode_offset : nullptr;
  float* mode_derivatives =
      NeedsModeCache ? mode_derivative_cache[warp + part] + mode_offset
                     : nullptr;
  // A co-scheduled block of a slotted low-rank scan stages the transpose of
  // its expansion matrix for the projections of the cotangents of its rows
  // onto the basis functions of the slots. The blocks of the single-type
  // scans, which also serve the systems that scan every edge pairwise and
  // never project, and the smaller blocks keep the shared memory to the L1
  // cache that their table reads use.
  constexpr bool StageBasis = Layout::StageBasis;
  __shared__ float
      transposed_basis[StageBasis ? (P::C0 - P::C1) * (P::Basis + 1) : 1];
  if constexpr (StageBasis) {
    stage_transposed_basis<P>(args.basis_matrix, transposed_basis);
    __syncthreads();
  } else {
    // The warps of a shared row read the node cotangents once all of them
    // have staged their shares.
    sync_row<Split>();
  }

  // === Folded cotangents of a single-type system ===
  // With the pair fixed, the coefficients move from the edges onto the node
  // cotangents: the FiLM scale multiplies the channel cotangents, and each
  // extra feature receives the coefficient-weighted sums of the channel
  // cotangents, held by the lane that owns the feature in `extra`.
  float extra[ExtraTiles][9] = {};
  const int fold_type = Layout::fold_type(args, radial_modes);
  const bool folded = fold_type >= 0;
  const auto slots = Layout::type_table(args);
  // A spin profile keeps the slot cotangents of its modes in shared memory,
  // one row per mode of a slot, which the lanes of the modes of an edge group
  // read at the slot of every edge: the spin families leave no registers for
  // them. A row holds the nine cotangents of the harmonic components padded
  // to twelve floats, so that two `float4` loads and one float read it. A
  // spin-free profile keeps them in registers, in the slot tiles of
  // `slot_extra`.
  constexpr bool SharedSlots = SlotModes && SpinMode;
  constexpr int CotangentStride = 12;
  constexpr int SlotTiles =
      SlotModes && !SharedSlots ? slot_tiles<EdgeWidth, Slots>() : 1;
  [[maybe_unused]] float slot_extra[SlotTiles][9] = {};
  alignas(SharedSlots ? 16 : 4) __shared__ float slot_cotangent_storage
      [SharedSlots ? Warps : 1]
      [SharedSlots ? Slots * kFoldedModes * CotangentStride : 1];
  [[maybe_unused]] float* const slot_cotangent =
      SharedSlots ? slot_cotangent_storage[warp] : nullptr;
  // Cotangents of the basis functions of a low-rank single-type scan, which
  // replace those of the channels they expand.
  constexpr bool HasBasisGrad = Fold == Scan::LowRank;
  __shared__ float basis_gradient_storage[HasBasisGrad ? Warps : 1]
                                         [HasBasisGrad ? P::Basis : 1];
  float* const basis_gradient =
      HasBasisGrad ? basis_gradient_storage[warp] : nullptr;
  // Cotangents of the basis functions of each slot of a slotted low-rank
  // scan, in rows of `Basis + 1` floats: the basis functions, then the
  // cotangent of the FiLM shift of the channels from `C1` on of the slot. A
  // lane holds `BasisTiles` basis functions.
  constexpr int BasisTiles = Layout::BasisTiles;
  constexpr int BasisStride = P::Basis + 1;
  __shared__ float slot_basis_storage[SlotBasis ? Warps : 1]
                                     [SlotBasis ? Slots * BasisStride : 1];
  float* const slot_basis_gradient =
      SlotBasis ? slot_basis_storage[warp] : nullptr;
  float2 leading_film = make_float2(0.0f, 0.0f);
  const float* leading_mixing = nullptr;
  const auto project_mode = [&](int tile, int channel, float weight,
                                float (&sums)[9]) {
    sums[0] = fmaf(weight, scalar_gradient[channel], sums[0]);
    if (channel < P::C1) {
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        sums[1 + component] =
            fmaf(weight, d_vector[tile][component], sums[1 + component]);
      }
    }
    if (channel < P::C2) {
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        sums[4 + component] =
            fmaf(weight, d_tensor[tile][component], sums[4 + component]);
      }
    }
  };
  if (folded) {
    const long pair =
        static_cast<long>(center_type) * args.type_count + fold_type;
    const float2* film_row =
        reinterpret_cast<const float2*>(args.pair_film + pair * Channels * 2) +
        base_channel;
    const float* mixing_row =
        HasModes
            ? args.pair_mixing + (pair * Channels + base_channel) * radial_modes
            : nullptr;
    leading_film = __ldg(reinterpret_cast<const float2*>(args.pair_film) +
                         pair * Channels);
    leading_mixing =
        HasModes ? args.pair_mixing + pair * Channels * radial_modes : nullptr;
#pragma unroll
    for (int feature = 0; feature < Layout::ExtraFeatures; ++feature) {
      if (feature <= radial_modes) {
        float sums[9] = {};
#pragma unroll
        for (int tile = 0; tile < ChannelTiles; ++tile) {
          const int channel = base_channel + tile * EdgeWidth;
          const float weight =
              feature == radial_modes
                  ? __ldg(film_row + tile * EdgeWidth).y
                  : __ldg(mixing_row + tile * EdgeWidth * radial_modes +
                          feature);
          project_mode(tile, channel, weight, sums);
        }
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          sums[component] = subwarp_allsum<EdgeWidth>(sums[component], mask);
          if (feature % EdgeWidth == base_channel) {
            extra[feature / EdgeWidth][component] = sums[component];
          }
        }
      }
    }
    // Every warp of the row has read the staged scalar cotangent before the
    // first one scales it in place.
    sync_row<Split>();
#pragma unroll
    for (int tile = 0; tile < ChannelTiles; ++tile) {
      const int channel = base_channel + tile * EdgeWidth;
      const float scale = __ldg(film_row + tile * EdgeWidth).x;
      if (group == 0 && part == 0) {
        scalar_gradient[channel] *= scale;
      }
      if (channel < P::C1) {
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          d_vector[tile][component] *= scale;
        }
      }
      if (channel < P::C2) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          d_tensor[tile][component] *= scale;
        }
      }
    }
    sync_row<Split>();
    if constexpr (Fold == Scan::LowRank) {
      if (part == 0) {
        project_basis<P>(scalar_gradient, args.basis_matrix, basis_gradient,
                         thread);
      }
      sync_row<Split>();
    }
  }
  if constexpr (SlotModes) {
    // Each mode of a slot receives the sums of the channel cotangents
    // weighted by the mode mixing of the pair of the slot, held by the lane
    // that owns the mode of the slot in `slot_extra`.
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
      if (slot < slots.count) {
        const long pair = static_cast<long>(center_type) * args.type_count +
                          slot_type(slots, slot);
        const float* mixing_row =
            args.pair_mixing + (pair * Channels + base_channel) * radial_modes;
#pragma unroll
        for (int mode = 0; mode < kFoldedModes; ++mode) {
          if (mode < radial_modes) {
            float sums[9] = {};
#pragma unroll
            for (int tile = 0; tile < ChannelTiles; ++tile) {
              const int channel = base_channel + tile * EdgeWidth;
              const float weight =
                  __ldg(mixing_row + tile * EdgeWidth * radial_modes + mode);
              project_mode(tile, channel, weight, sums);
            }
#pragma unroll
            for (int component = 0; component < 9; ++component) {
              sums[component] =
                  subwarp_allsum<EdgeWidth>(sums[component], mask);
              if constexpr (SharedSlots) {
                // Every warp of a shared row forms the same sums; the first
                // one publishes them.
                if (part == 0 && thread == component) {
                  slot_cotangent[(slot * kFoldedModes + mode) *
                                     CotangentStride +
                                 component] = sums[component];
                }
              } else if (base_channel == slot_owner<EdgeWidth>(slot, mode)) {
                slot_extra[slot / SlotLanes][component] = sums[component];
              }
            }
          }
        }
      }
    }
    if constexpr (SharedSlots) {
      sync_row<Split>();
    }
  }
  if constexpr (SlotBasis) {
    // The cotangent of basis function `k` of a slot is the sum, over the
    // channels from `C1` on in increasing order, of the channel cotangent
    // times the FiLM scale of the pair of the slot times expansion
    // coefficient `k` of the channel; that of the FiLM shift of the slot is
    // the sum of the channel cotangents times the shifts. Lane `k` of the
    // first warp of the row forms the cotangents of basis function `k` of
    // every slot, and lane zero those of the shifts, for every warp of the
    // row.
    static_assert(P::Basis == kWarpSize,
                  "every lane forms the cotangents of one basis function");
    if (part == 0) {
      constexpr int Expanded = P::C0 - P::C1;
      const float2* film_rows[Slots];
#pragma unroll
      for (int slot = 0; slot < Slots; ++slot) {
        const int type = slot_type(slots, slot < slots.count ? slot : 0);
        film_rows[slot] =
            reinterpret_cast<const float2*>(
                args.pair_film +
                (static_cast<long>(center_type) * args.type_count + type) *
                    Channels * 2) +
            P::C1;
      }
      float basis_sums[Slots] = {};
      float shift_sums[Slots] = {};
      for (int first = 0; first < Expanded; first += 4) {
        const float4 quad =
            StageBasis ? staged_basis_quad<P>(transposed_basis, thread, first)
                       : basis_quad<P>(args.basis_matrix, thread, first);
        const float coefficients[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
        for (int offset = 0; offset < 4; ++offset) {
          const int channel = first + offset;
          const float gradient = scalar_gradient[P::C1 + channel];
#pragma unroll
          for (int slot = 0; slot < Slots; ++slot) {
            if (slot < slots.count) {
              const float2 film = __ldg(film_rows[slot] + channel);
              basis_sums[slot] = fmaf(coefficients[offset], gradient * film.x,
                                      basis_sums[slot]);
              shift_sums[slot] = fmaf(gradient, film.y, shift_sums[slot]);
            }
          }
        }
      }
#pragma unroll
      for (int slot = 0; slot < Slots; ++slot) {
        slot_basis_gradient[slot * BasisStride + thread] = basis_sums[slot];
        if (thread == 0) {
          slot_basis_gradient[slot * BasisStride + P::Basis] = shift_sums[slot];
        }
      }
    }
    sync_row<Split>();
  }

  // A whole virial row on the force lane shares its gradient and three
  // bond loads. Striping individual entries balances a two-lane group and
  // limits register pressure for spin, more than eight channel tiles or
  // eight type slots. Unslotted scans also stripe when they carry mode or
  // high-degree gradients or merge the totals of several warps.
  constexpr bool WholeRows =
      EdgeWidth >= 3 && ChannelTiles <= 8 && !SpinMode &&
      (SlotScan ? Slots == 4 : Split == 1 && !HasModes && HighTiles == 0);
  constexpr int ForceSlots = (3 + EdgeWidth - 1) / EdgeWidth;
  constexpr int VirialSlots = WholeRows ? 3 : (9 + EdgeWidth - 1) / EdgeWidth;
  const bool assemble = args.force != nullptr;
  float destination_force[ForceSlots] = {};
  float node_virial[VirialSlots] = {};

  // Offsets of the five spin families inside the staged cotangent row.
  constexpr int SpinMagnitudeSlot = P::SpinMagnitude - P::SpinOffset;
  constexpr int SpinCoordinationSlot = P::SpinCoordination - P::SpinOffset;
  constexpr int SpinVectorSlot = P::SpinVector - P::SpinOffset;
  constexpr int SpinBondSlot = P::SpinBond - P::SpinOffset;
  constexpr int SpinTensorSlot = P::SpinTensor - P::SpinOffset;

  const auto scan_edge = [&](const long position, auto scan) {
    constexpr Scan Kind = decltype(scan)::value;
    constexpr bool Folded = Kind == Scan::Direct || Kind == Scan::LowRank;
    constexpr int FoldColumns = fold_columns<P, Kind>();
    constexpr int FoldTiles = FoldColumns / EdgeWidth;
    // The tiles of a low-rank scan from ``C1 / EdgeWidth`` on hold basis
    // functions, whose cotangents replace those of the channels.
    constexpr int DirectTiles =
        Kind == Scan::LowRank ? P::C1 / EdgeWidth : FoldTiles;
    // Channel tiles whose FiLM amplitude the edges carry.
    constexpr int EdgeTiles =
        slots_basis(Kind) ? P::C1 / EdgeWidth : ChannelTiles;
    const long edge = edge_at_position<Canonical>(position, destination_order);
    EdgeSample sample;
    if (!read_edge<P, Kind, Bridged, Canonical, index_t>(
            args, edge, center_type, radial_modes, sample)) {
      if (thread == leader) {
        clear_edge_cotangents<SpinMode>(args, edge);
      }
      return;
    }
    const auto& geometry = sample.geometry;
    const auto& location = sample.location;
    const auto& row = sample.row;
    const long pair = sample.pair;
    // The pair term depends on the geometry alone, so it starts here and runs
    // alongside the channel scan; its slope joins the radial cotangent at the
    // tail, which keeps the exponentials off the dependency chain of the scan.
    float pair_slope = 0.0f;
    if (has_pair) {
      const deepmd::PairTerm term = deepmd::pair_term<EdgeWidth>(
          args.pair_table + pair * deepmd::kPairRow, base_channel,
          geometry.squared_distance);
      pair_energy = fmaf(0.5f, term.energy, pair_energy);
      // The scan projects radial cotangents along displacement /
      // geometry.radius.
      pair_slope = term.gradient_scale * geometry.radius;
    }
    const float coordinate = location.coordinate;
    const bool clamped = location.clamped;
    if constexpr (HasModes) {
      if constexpr (Kind == Scan::Pairwise) {
        __syncwarp(mask);
        for (int mode = base_channel; mode < radial_modes; mode += EdgeWidth) {
          const float2 value = evaluate_table_with_derivative(
              row, Channels + mode, coordinate, clamped);
          modes[mode] = value.x;
          mode_derivatives[mode] = value.y;
        }
        __syncwarp(mask);
      }
    }

    float basis[9];
    fill_angular_basis(geometry, basis);
    const float envelope = geometry.envelope;

    // The high-degree cotangent enters the leading channel only, so its
    // angular contraction is reduced onto the lane that owns that channel.
    [[maybe_unused]] float high_angular = 0.0f;
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int component = 0; component < P::HighCount; ++component) {
        if (component % EdgeWidth == base_channel) {
          high_angular =
              fmaf(d_high[component / EdgeWidth],
                   geometry.harmonics().high(component), high_angular);
        }
      }
      high_angular = subwarp_sum<EdgeWidth>(high_angular, mask);
    }

    const auto neighbor = neighbor_spin<P>(args, geometry, pair, base_channel);
    [[maybe_unused]] float spin_cotangent[3] = {};
    float radial_gradient = 0.0f;
    float envelope_gradient = 0.0f;
    float d_basis[9] = {};
    // Direction cotangent of every family that evaluates its own angular chain
    // rule: the single-channel high degrees, which fill it after the channel
    // loop, and the bond-projected spin channels, which fill it inside. Both
    // reach the coordinate gradient through the one transverse projection in
    // `basis_vjp`, so no family is reduced separately.
    float direction_gradient[3] = {0.0f, 0.0f, 0.0f};
    // Angular payload of the leading channel, held by the leader of the group,
    // and the slope of that channel that the high degrees read: of its bare
    // radial feature in a folded scan, and in the other scans of its FiLM
    // amplitude before the mode mixing, whose value `leading_value` holds.
    [[maybe_unused]] float leading_payload = 0.0f;
    [[maybe_unused]] float leading_value = 0.0f;
    [[maybe_unused]] float leading_slope = 0.0f;
    const auto accumulate_spin_vjp = [&](int channel, int tile, float2 radial) {
      if constexpr (SpinMode) {
        if (channel < P::Cs) {
          const float2 spin_film = __ldg(neighbor.film + tile * EdgeWidth);
          const float profile = fmaf(spin_film.x, radial.x, spin_film.y);
          const float envelope_squared = envelope * envelope;
          const float weight = profile * envelope_squared;
          const float magnitude_gradient =
              spin_gradient[SpinMagnitudeSlot + channel];
          // The two degree-one cotangents are read once and used by the
          // amplitude, the magnetic and the angular accumulations below.
          float vector_gradient[3];
          [[maybe_unused]] float bond_gradient[3] = {};
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            vector_gradient[component] =
                spin_gradient[SpinVectorSlot + component * P::Cs + channel];
            if constexpr (P::HasOrbit) {
              bond_gradient[component] =
                  spin_gradient[SpinBondSlot + component * P::Cs + channel];
            }
          }
          // Component of the bond cotangent along the bond. The
          // bond-projected family is `P = w (s . u) u`, so this one dot
          // product carries all three of its VJPs: `dP/dw` contracts to
          // `(s . u) (dP . u)`, `dP/ds` to `w (dP . u) u`, and the direction
          // term below reuses it once more.
          float bond_projection = 0.0f;
          if constexpr (P::HasOrbit) {
#pragma unroll
            for (int component = 0; component < 3; ++component) {
              bond_projection = fmaf(bond_gradient[component],
                                     basis[1 + component], bond_projection);
            }
          }
          float sigma = fmaf(
              magnitude_gradient, neighbor.magnitude,
              spin_gradient[SpinCoordinationSlot + channel] * neighbor.gate);
          if constexpr (P::HasOrbit) {
            sigma = fmaf(neighbor.alignment, bond_projection, sigma);
          }
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            sigma = fmaf(vector_gradient[component], neighbor.moment[component],
                         sigma);
          }
          // Magnetic cotangent of the source moment. The coordination family
          // reads the type gate rather than the moment, so it contributes
          // nothing here.
          const float linear = 2.0f * weight * magnitude_gradient;
          [[maybe_unused]] const float projected = weight * bond_projection;
#pragma unroll
          for (int component = 0; component < 3; ++component) {
            if constexpr (P::HasOrbit) {
              spin_cotangent[component] =
                  fmaf(linear, neighbor.moment[component],
                       fmaf(projected, basis[1 + component],
                            fmaf(weight, vector_gradient[component],
                                 spin_cotangent[component])));
            } else {
              spin_cotangent[component] =
                  fmaf(linear, neighbor.moment[component],
                       fmaf(weight, vector_gradient[component],
                            spin_cotangent[component]));
            }
          }
          // Angular cotangent of the bond-projected family. Differentiating
          // `(s . u) u` with respect to `u` at fixed `s` gives the rank-one
          // sum `s (dP . u) + (s . u) dP`, which the transverse projection in
          // `basis_vjp` turns into the coordinate gradient. Every other spin
          // family is independent of the direction and contributes nothing.
          if constexpr (P::HasOrbit) {
            const float aligned_weight = weight * neighbor.alignment;
#pragma unroll
            for (int component = 0; component < 3; ++component) {
              direction_gradient[component] =
                  fmaf(projected, neighbor.moment[component],
                       fmaf(aligned_weight, bond_gradient[component],
                            direction_gradient[component]));
            }
          }
          if (channel == 0) {
            // The single neighbour quadrupole rides the leading spin channel.
            // Both of its contributions are formed here rather than hoisted,
            // so its five cotangent components never stay live across the
            // channel loop.
#pragma unroll
            for (int component = 0; component < 5; ++component) {
              sigma = fmaf(spin_gradient[SpinTensorSlot + component],
                           spin_quadrupole_component(
                               neighbor.moment[0], neighbor.moment[1],
                               neighbor.moment[2], component),
                           sigma);
            }
            float quadrupole[3];
            spin_quadrupole_vjp(spin_gradient + SpinTensorSlot, weight,
                                neighbor.moment, quadrupole);
#pragma unroll
            for (int component = 0; component < 3; ++component) {
              spin_cotangent[component] += quadrupole[component];
            }
          }
          // w = chi^2 (gamma g + beta): the distance enters through the table
          // and through the envelope, and `sigma` is the cotangent of that
          // shared amplitude over all five families.
          radial_gradient = fmaf(envelope_squared * sigma,
                                 spin_film.x * radial.y, radial_gradient);
          envelope_gradient =
              fmaf(2.0f * envelope * profile, sigma, envelope_gradient);
        }
      }
    };
    const auto low_contraction = [&](int tile, int channel) {
      float angular = 0.0f;
      if (channel < P::C1) {
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          angular =
              fmaf(d_vector[tile][component], basis[1 + component], angular);
        }
      }
      if (channel < P::C2) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          angular =
              fmaf(d_tensor[tile][component], basis[4 + component], angular);
        }
      }
      return angular;
    };
    const auto pullback_basis = [&](int tile, int channel, float amplitude) {
      if (channel < P::C1) {
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          d_basis[1 + component] = fmaf(d_vector[tile][component], amplitude,
                                        d_basis[1 + component]);
        }
      }
      if (channel < P::C2) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          d_basis[4 + component] = fmaf(d_tensor[tile][component], amplitude,
                                        d_basis[4 + component]);
        }
      }
    };
    if constexpr (Folded) {
      // The pair coefficients live in the folded cotangents, so a channel
      // contributes through its bare radial feature, and every extra feature
      // through its own value on the lane that owns it. The angular cotangent
      // accumulates without the squared envelope, which multiplies it once.
      const float squared = envelope * envelope;
      float leading = 0.0f;
#pragma unroll
      for (int tile = 0; tile < FoldTiles; ++tile) {
        const int channel = base_channel + tile * EdgeWidth;
        const float2 radial =
            evaluate_table_with_derivative(row, channel, coordinate, clamped);
        const float angular = low_contraction(tile, channel);
        const float scaled = envelope * angular;
        const float gradient = tile < DirectTiles
                                   ? scalar_gradient[channel]
                                   : basis_gradient[channel - P::C1];
        radial_gradient =
            fmaf(envelope * (gradient + scaled), radial.y, radial_gradient);
        envelope_gradient =
            fmaf(fmaf(2.0f, scaled, gradient), radial.x, envelope_gradient);
        pullback_basis(tile, channel, radial.x);
        accumulate_spin_vjp(channel, tile, radial);
        if (tile == 0) {
          leading = radial.x;
          leading_slope = radial.y;
        }
      }
      float feature_value[ExtraTiles] = {};
      float feature_slope[ExtraTiles] = {};
#pragma unroll
      for (int tile = 0; tile < ExtraTiles; ++tile) {
        const int feature = base_channel + tile * EdgeWidth;
        if (tile * EdgeWidth <= radial_modes) {
          const float2 value =
              feature < radial_modes
                  ? evaluate_table_with_derivative(row, FoldColumns + feature,
                                                   coordinate, clamped)
                  : make_float2(feature == radial_modes ? 1.0f : 0.0f, 0.0f);
          feature_value[tile] = value.x;
          feature_slope[tile] = value.y;
          float angular = 0.0f;
#pragma unroll
          for (int component = 1; component < 9; ++component) {
            angular = fmaf(extra[tile][component], basis[component], angular);
          }
          const float scaled = envelope * angular;
          radial_gradient = fmaf(envelope * (extra[tile][0] + scaled), value.y,
                                 radial_gradient);
          envelope_gradient = fmaf(fmaf(2.0f, scaled, extra[tile][0]), value.x,
                                   envelope_gradient);
#pragma unroll
          for (int component = 1; component < 9; ++component) {
            d_basis[component] =
                fmaf(extra[tile][component], value.x, d_basis[component]);
          }
        }
      }
      if constexpr (Lmax >= 3) {
        // The high-degree cotangent reaches the leading channel through its
        // full amplitude, which the leader reassembles from the bare feature,
        // its coefficients and the mode profiles of the group.
        float film_value = fmaf(leading_film.x, leading, leading_film.y);
        float film_slope = leading_film.x * leading_slope;
        if constexpr (HasModes) {
#pragma unroll
          for (int mode = 0; mode < kFoldedModes; ++mode) {
            if (mode < radial_modes) {
              const int owner = leader + mode % EdgeWidth;
              const float weight = __ldg(leading_mixing + mode);
              film_value = fmaf(
                  weight,
                  __shfl_sync(mask, feature_value[mode / EdgeWidth], owner),
                  film_value);
              film_slope = fmaf(
                  weight,
                  __shfl_sync(mask, feature_slope[mode / EdgeWidth], owner),
                  film_slope);
            }
          }
        }
        if (thread == leader) {
          radial_gradient =
              fmaf(squared * high_angular, film_slope, radial_gradient);
          envelope_gradient = fmaf(2.0f * envelope * high_angular, film_value,
                                   envelope_gradient);
        }
        leading_payload = film_value * squared;
      }
#pragma unroll
      for (int component = 1; component < 9; ++component) {
        d_basis[component] *= squared;
      }
    } else {
      const float2* film_row = reinterpret_cast<const float2*>(
                                   args.pair_film + pair * Channels * 2) +
                               base_channel;
      [[maybe_unused]] const float* mixing_row =
          HasModes ? args.pair_mixing +
                         (pair * Channels + base_channel) * radial_modes
                   : nullptr;
#pragma unroll
      for (int tile = 0; tile < EdgeTiles; ++tile) {
        const int channel = base_channel + tile * EdgeWidth;
        const float2 radial =
            evaluate_table_with_derivative(row, channel, coordinate, clamped);
        const float2 film = __ldg(film_row + tile * EdgeWidth);
        // ``film_value`` is the pre-envelope FiLM amplitude phi; the reduced
        // payload is phi * chi for degree zero and phi * chi^2 above it.
        float film_value = fmaf(film.x, radial.x, film.y);
        float film_derivative = film.x * radial.y;
        if constexpr (HasModes && Kind == Scan::Pairwise) {
          accumulate_modes_with_derivative(
              mixing_row + tile * (EdgeWidth * radial_modes), modes,
              mode_derivatives, radial_modes, film_value, film_derivative);
        }
        float angular = low_contraction(tile, channel);
        if constexpr (Lmax >= 3 && Kind == Scan::Pairwise) {
          if (channel == 0) {
            angular += high_angular;
          }
        }
        // d/dphi   = chi * (p + chi * a)
        // d/dchi   = phi * (p + 2 * chi * a)
        const float scaled = envelope * angular;
        const float film_gradient = scalar_gradient[channel] + scaled;
        radial_gradient =
            fmaf(envelope * film_gradient, film_derivative, radial_gradient);
        envelope_gradient =
            fmaf(film_gradient + scaled, film_value, envelope_gradient);
        const float angular_payload = film_value * envelope * envelope;
        pullback_basis(tile, channel, angular_payload);
        accumulate_spin_vjp(channel, tile, radial);
        if constexpr (Lmax >= 3) {
          if (channel == 0) {
            leading_payload = angular_payload;
            leading_value = film_value;
            leading_slope = film_derivative;
          }
        }
      }
      if constexpr (slots_types(Kind)) {
        const int slot = type_slot(slots, geometry.source_type);
        [[maybe_unused]] const float squared = envelope * envelope;
        [[maybe_unused]] float2 profile = make_float2(0.0f, 0.0f);
        if constexpr (HasModes) {
          // The mode of the lane contributes through its bare profile, on the
          // lanes that own the slot of the source type, as an extra feature
          // of a single-type scan does.
          const int mode = base_channel % kFoldedModes;
          if (mode < radial_modes) {
            profile = evaluate_table_with_derivative(row, FoldColumns + mode,
                                                     coordinate, clamped);
          }
          // The contribution of mode `mode` of the slot of the edge, from its
          // nine cotangents `cotangent`.
          const auto add_mode = [&](const float (&cotangent)[9]) {
            float angular = 0.0f;
#pragma unroll
            for (int component = 1; component < 9; ++component) {
              angular = fmaf(cotangent[component], basis[component], angular);
            }
            const float scaled = envelope * angular;
            radial_gradient = fmaf(envelope * (cotangent[0] + scaled),
                                   profile.y, radial_gradient);
            envelope_gradient = fmaf(fmaf(2.0f, scaled, cotangent[0]),
                                     profile.x, envelope_gradient);
            const float weight = profile.x * squared;
#pragma unroll
            for (int component = 1; component < 9; ++component) {
              d_basis[component] =
                  fmaf(cotangent[component], weight, d_basis[component]);
            }
          };
          if constexpr (SharedSlots) {
            // The lanes of the modes of the descriptor read the row of their
            // mode of the slot of the edge; the rows of the modes past
            // `radial_modes` hold no cotangents. A slotted launch carries at
            // most `kFoldedModes` modes, so lane `l < radial_modes` is the
            // lane of mode `l`.
            if (base_channel < radial_modes) {
              const float* const cotangent_row =
                  slot_cotangent +
                  (slot * kFoldedModes + mode) * CotangentStride;
              const float4 low =
                  reinterpret_cast<const float4*>(cotangent_row)[0];
              const float4 high =
                  reinterpret_cast<const float4*>(cotangent_row)[1];
              const float cotangent[9] = {low.x,  low.y,  low.z,
                                          low.w,  high.x, high.y,
                                          high.z, high.w, cotangent_row[8]};
              add_mode(cotangent);
            }
          } else {
#pragma unroll
            for (int tile = 0; tile < SlotTiles; ++tile) {
              if (owned_slot<EdgeWidth>(base_channel, tile) == slot) {
                add_mode(slot_extra[tile]);
              }
            }
          }
        }
        if constexpr (slots_basis(Kind)) {
          // The basis functions of the lane contribute through their bare
          // values with the cotangents of the slot of the source type, and
          // the FiLM shift of the slot through the envelope on the leader.
          const float* const basis_cotangent =
              slot_basis_gradient + slot * BasisStride;
#pragma unroll
          for (int tile = 0; tile < BasisTiles; ++tile) {
            const int function = base_channel + tile * EdgeWidth;
            const float2 radial = evaluate_table_with_derivative(
                row, P::C1 + function, coordinate, clamped);
            const float gradient = basis_cotangent[function];
            radial_gradient =
                fmaf(envelope * gradient, radial.y, radial_gradient);
            envelope_gradient = fmaf(gradient, radial.x, envelope_gradient);
          }
          if (thread == leader) {
            envelope_gradient += basis_cotangent[P::Basis];
          }
        }
        if constexpr (Lmax >= 3) {
          // The high-degree cotangent reaches the leading channel through its
          // full amplitude, which the leader completes with the mode mixing
          // of the pair; lane `leader + r` of the group holds the profile of
          // mode `r`.
          float value = leading_value;
          float slope = leading_slope;
          if constexpr (HasModes) {
            const float* const pair_modes =
                args.pair_mixing + pair * Channels * radial_modes;
#pragma unroll
            for (int mixed = 0; mixed < kFoldedModes; ++mixed) {
              if (mixed < radial_modes) {
                const float weight = __ldg(pair_modes + mixed);
                value =
                    fmaf(weight, __shfl_sync(mask, profile.x, leader + mixed),
                         value);
                slope =
                    fmaf(weight, __shfl_sync(mask, profile.y, leader + mixed),
                         slope);
              }
            }
          }
          if (thread == leader) {
            radial_gradient =
                fmaf(squared * high_angular, slope, radial_gradient);
            envelope_gradient =
                fmaf(2.0f * envelope * high_angular, value, envelope_gradient);
          }
          leading_payload = value * squared;
        }
      }
    }

    if constexpr (Lmax >= 3) {
      const float amplitude = __shfl_sync(mask, leading_payload, leader);
#pragma unroll
      for (int component = 0; component < P::HighCount; ++component) {
        if (component % EdgeWidth == base_channel) {
          geometry.harmonics().add_high_gradient(
              component, d_high[component / EdgeWidth] * amplitude,
              direction_gradient);
        }
      }
    }

    // Both envelope masses contribute once per edge, so their cotangent joins
    // the single lane that also owns the leading channel.
    if (thread == leader) {
      const float squared = envelope * envelope;
      envelope_gradient =
          fmaf(4.0f * squared * envelope, angular_mass_gradient,
               fmaf(2.0f * envelope, scalar_mass_gradient, envelope_gradient));
    }
    // The table and envelope terms above differentiate the length they read;
    // the pair potential acts on the true length and joins after the chain
    // rule.
    radial_gradient =
        radial_chain(geometry, args.rcut, radial_gradient, envelope_gradient);
    if constexpr (Bridged) {
      radial_gradient = fmaf(pair_weight, pair_slope, radial_gradient);
    }

    // The basis VJP is linear in the radial and angular cotangents, so
    // applying it per lane reduces three Cartesian components instead of the
    // full set of angular components across the edge group.
    float output[3];
    basis_vjp(geometry, d_basis, direction_gradient, radial_gradient, output);
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      output[component] = subwarp_allsum<EdgeWidth>(output[component], mask);
    }
    if (thread == leader && args.edge_gradient != nullptr) {
      args.edge_gradient[edge * 3 + 0] = output[0];
      args.edge_gradient[edge * 3 + 1] = output[1];
      args.edge_gradient[edge * 3 + 2] = output[2];
    }
    if (assemble) {
      // The source half of the force belongs to a node this warp does not
      // own; the destination half and the virial accumulate in registers.
      // Lane c of a group adds component c, so the source atomics of an edge
      // share one instruction and one sector once the group spans the three
      // components.
      const float* bond = args.edge_vec + edge * 3;
#pragma unroll
      for (int first = 0; first < 3; first += EdgeWidth) {
        const int component = first + base_channel;
        if (component < 3) {
          const float value = vector_component(output, component);
          unsigned long long* const source_words =
              args.force + geometry.source * kForceWords;
          check_force_range(value, source_words);
          atomicAdd(source_words + component, fixed_point(-value));
          destination_force[first / EdgeWidth] += value;
          if constexpr (WholeRows) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
              node_virial[k] = fmaf(-value, __ldg(bond + k), node_virial[k]);
            }
          }
        }
      }
      if constexpr (!WholeRows) {
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          if (component % EdgeWidth == base_channel) {
            node_virial[component / EdgeWidth] =
                fmaf(-output[component / 3], bond[component % 3],
                     node_virial[component / EdgeWidth]);
          }
        }
      }
    }
    if constexpr (SpinMode) {
      // The magnetic cotangent belongs to the source node, which this
      // destination-major scan does not own. It is either emitted per edge
      // and reduced onto sources by the shared edge assembly, or added onto
      // its source by the fused assembly. Every contribution above
      // differentiates the conditioned moment, so the source scale is the
      // single remaining chain factor to the raw input moment.
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        spin_cotangent[component] =
            neighbor.scale *
            subwarp_allsum<EdgeWidth>(spin_cotangent[component], mask);
      }
      if (thread == leader && args.edge_spin_gradient != nullptr) {
        args.edge_spin_gradient[edge * 3 + 0] = spin_cotangent[0];
        args.edge_spin_gradient[edge * 3 + 1] = spin_cotangent[1];
        args.edge_spin_gradient[edge * 3 + 2] = spin_cotangent[2];
      }
      if (assemble && neighbor.scale != 0.0f) {
#pragma unroll
        for (int first = 0; first < 3; first += EdgeWidth) {
          const int component = first + base_channel;
          if (component < 3) {
            const float value = vector_component(spin_cotangent, component);
            check_force_range(value,
                              args.force + geometry.source * kForceWords);
            atomicAdd(
                args.spin_force + geometry.source * kForceWords + component,
                fixed_point(value));
          }
        }
      }
    }
  };
  Layout::template walk<Split, index_t>(args, scan_position, group, thread,
                                        folded, scan_edge);
  if (!active) {
    return;
  }
  // The node totals of the warps that share the row, which `accumulators`
  // visits in its order.
  constexpr int Accumulators = ForceSlots + VirialSlots + (Bridged ? 1 : 0);
  __shared__ float split_buffer[split_buffer_floats<Split>()];
  const auto accumulators = [&](auto&& visit) {
#pragma unroll
    for (int slot = 0; slot < ForceSlots; ++slot) {
      visit(destination_force[slot]);
    }
#pragma unroll
    for (int slot = 0; slot < VirialSlots; ++slot) {
      visit(node_virial[slot]);
    }
    if constexpr (Bridged) {
      visit(pair_energy);
    }
  };
  if (!merge_split_row<Split, Accumulators>(part, thread, split_buffer,
                                            accumulators)) {
    return;
  }
  if (assemble) {
    // Every group holds partial totals of its own edges in the same slots,
    // so one merge over the groups completes the node.
#pragma unroll
    for (int slot = 0; slot < ForceSlots; ++slot) {
      destination_force[slot] =
          reduce_channel_groups<EdgeWidth>(destination_force[slot]);
    }
#pragma unroll
    for (int slot = 0; slot < VirialSlots; ++slot) {
      node_virial[slot] = reduce_channel_groups<EdgeWidth>(node_virial[slot]);
    }
    if (thread < EdgeWidth) {
      const long absolute = args.node_begin + node;
#pragma unroll
      for (int first = 0; first < 3; first += EdgeWidth) {
        const int component = first + base_channel;
        if (component < 3) {
          const float value = destination_force[first / EdgeWidth];
          check_force_range(value, args.force + absolute * kForceWords);
          atomicAdd(args.force + absolute * kForceWords + component,
                    fixed_point(value));
          if constexpr (WholeRows) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
              args.node_virial[node * 9 + 3 * component + k] = node_virial[k];
            }
          }
        }
      }
      if constexpr (!WholeRows) {
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          if (component % EdgeWidth == base_channel) {
            args.node_virial[node * 9 + component] =
                node_virial[component / EdgeWidth];
          }
        }
      }
    }
  }
  if (has_pair) {
    // The lanes hold disjoint terms of disjoint edge groups, so one reduction
    // over the warp is the pair energy of the node.
    const float total = warp_sum(pair_energy);
    if (thread == 0) {
      args.pair_energy[node] += static_cast<double>(total);
    }
  }
}

template <bool Canonical, typename index_t>
__global__ void zero_padding_kernel(long node_count,
                                    long edge_count,
                                    const index_t* destination_order,
                                    const long* destination_row_ptr,
                                    float* edge_gradient,
                                    float* edge_spin_gradient) {
  const long valid_edge_count = destination_row_ptr[node_count];
  for (long position = valid_edge_count + blockIdx.x * blockDim.x + threadIdx.x;
       position < edge_count;
       position += static_cast<long>(blockDim.x) * gridDim.x) {
    const long edge = edge_at_position<Canonical>(position, destination_order);
    clear_vector(edge_gradient, edge);
    clear_vector(edge_spin_gradient, edge);
  }
}

// === Launch dispatch ===

/// Independent rows, or a single row shared by several warps on compact
/// canonical graphs with 32-bit indices.
template <class Family, int Rows, Scan Fold, bool Canonical, typename index_t>
void launch_row_scans(const Arguments& args, cudaStream_t stream) {
  if constexpr (Canonical && std::is_same_v<index_t, std::uint32_t>) {
    switch (row_split<Family::template kernel<Rows, false, 1, Fold>, Rows>(
        args.system_node_count)) {
      case kMaxSplit:
        launch_edge_scan<1, kMaxSplit>(
            Family::template kernel<1, false, kMaxSplit, Fold>, args, stream);
        return;
      case 4:
        launch_edge_scan<1, 4>(Family::template kernel<1, false, 4, Fold>, args,
                               stream);
        return;
      case 2:
        launch_edge_scan<1, 2>(Family::template kernel<1, false, 2, Fold>, args,
                               stream);
        return;
      default:
        break;
    }
  }
  launch_edge_scan<Rows, 1>(Family::template kernel<Rows, false, 1, Fold>, args,
                            stream);
}

/// Co-schedule a full window of rows when the system fills the device.
template <class Family, int Warps, Scan Fold>
bool launch_coscheduled_scans(const Arguments& args, cudaStream_t stream) {
  if constexpr (Warps > 1) {
    if (fills_coscheduled<Warps>(args.system_node_count)) {
      launch_edge_scan<Warps, 1>(Family::template kernel<Warps, true, 1, Fold>,
                                 args, stream);
      return true;
    }
  }
  return false;
}

/// The slotted scan of `Slots` slots of a descriptor whose single-type scan
/// is `Fold`: the one that slots the basis functions of its low-rank table,
/// or the one that reads the radial table.
template <Scan Fold, int Slots>
constexpr Scan slotted_scan() {
  if constexpr (Slots > 4) {
    return Fold == Scan::LowRank ? Scan::SlottedLowRank8 : Scan::Slotted8;
  } else {
    return Fold == Scan::LowRank ? Scan::SlottedLowRank4 : Scan::Slotted4;
  }
}

/// A device bitmap identifies the active slots. A profile with too few
/// rows for co-scheduling uses independent or split rows.
template <class Family,
          bool Backward,
          int Channels,
          int Lmax,
          int SpinMode,
          bool Canonical,
          typename index_t,
          Scan Slotted>
void launch_slot_scans(const Arguments& args, cudaStream_t stream) {
  if (args.type_present == nullptr) {
    return;
  }
  constexpr int Warps = slot_coscheduled_warps<Channels, Lmax, SpinMode,
                                               Backward, type_slots(Slotted)>();
  if (!launch_coscheduled_scans<Family, Warps, Slotted>(args, stream)) {
    launch_row_scans<Family, kSlotRows, Slotted, Canonical, index_t>(args,
                                                                     stream);
  }
}

/// Launch the single-type/pairwise scan and the eligible slotted variants.
/// Device-side type summaries select which of the kernels scans each row.
template <class Family,
          bool Backward,
          bool HasModes,
          int Channels,
          int Lmax,
          int SpinMode,
          bool Canonical,
          typename index_t>
void launch_edge_scans(const Arguments& args, cudaStream_t stream) {
  dispatch_fold<Channels, Lmax, SpinMode, Canonical>(args, [&](auto fold) {
    constexpr Scan Fold = decltype(fold)::value;
    constexpr int Warps =
        coscheduled_warps<Channels, Lmax, SpinMode, Canonical, Backward>();
    if (!launch_coscheduled_scans<Family, Warps, Fold>(args, stream)) {
      launch_row_scans<Family, SpinMode ? kSlotRows : 1, Fold, Canonical,
                       index_t>(args, stream);
    }
    // Native bases expand one ordered pair per node. Their multi-type scans
    // retain the raw table rather than duplicating the larger expansion in
    // every type slot.
    constexpr Scan SlotFold = SpinMode ? Scan::Direct : Fold;
    const auto launch_slots = [&](auto count) {
      constexpr int Slots = decltype(count)::value;
      if constexpr (runs_slotted<Channels, HasModes, SpinMode, Canonical,
                                 Backward, SlotFold, Slots>()) {
        launch_slot_scans<Family, Backward, Channels, Lmax, SpinMode, Canonical,
                          index_t, slotted_scan<SlotFold, Slots>()>(args,
                                                                    stream);
      }
    };
    launch_slots(std::integral_constant<int, 4>{});
    launch_slots(std::integral_constant<int, 8>{});
  });
}

template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          bool Bridged,
          bool Canonical,
          typename index_t>
struct ForwardLauncher {
  template <int Warps, bool Windowed, int Split, Scan Fold>
  static constexpr auto kernel = forward_kernel<Channels,
                                                Lmax,
                                                HasModes,
                                                SpinMode,
                                                Bridged,
                                                Canonical,
                                                index_t,
                                                Warps,
                                                Windowed,
                                                Split,
                                                Fold>;

  static void run(const Arguments& args, cudaStream_t stream) {
    launch_edge_scans<ForwardLauncher, false, HasModes, Channels, Lmax,
                      SpinMode, Canonical, index_t>(args, stream);
  }
};

template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          bool Bridged,
          bool Canonical,
          typename index_t>
struct BackwardLauncher {
  template <int Warps, bool Windowed, int Split, Scan Fold>
  static constexpr auto kernel = edge_backward_kernel<Channels,
                                                      Lmax,
                                                      HasModes,
                                                      SpinMode,
                                                      Bridged,
                                                      Canonical,
                                                      index_t,
                                                      Warps,
                                                      Windowed,
                                                      Split,
                                                      Fold>;

  static void run(const Arguments& args, cudaStream_t stream) {
    launch_edge_scans<BackwardLauncher, true, HasModes, Channels, Lmax,
                      SpinMode, Canonical, index_t>(args, stream);
    // The reserved edge slots beyond the physical count are only known on the
    // device, so the grid is sized from the storage bound and the surplus
    // blocks retire immediately.
    if (args.clear_padding && args.edge_gradient != nullptr) {
      constexpr int kPaddingThreads = 128;
      constexpr long kPaddingBlockLimit = 1024;
      const long padding_blocks = min(
          kPaddingBlockLimit,
          max(1L, (args.edge_count + kPaddingThreads - 1) / kPaddingThreads));
      zero_padding_kernel<Canonical, index_t>
          <<<static_cast<int>(padding_blocks), kPaddingThreads, 0, stream>>>(
              args.node_count, args.edge_count,
              static_cast<const index_t*>(args.destination_order),
              args.destination_row_ptr, args.edge_gradient,
              SpinMode ? args.edge_spin_gradient : nullptr);
    }
  }
};

// A signed and an unsigned 32-bit index share their representation over the
// non-negative range that node and edge identifiers occupy, so the topology
// collapses to two element widths.
template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          bool Bridged,
          template <int, int, bool, int, bool, bool, typename> class L>
void dispatch_topology(const Arguments& args, cudaStream_t stream) {
  const bool wide = args.index_kind == IndexKind::Bits64;
  if (args.canonical) {
    if (wide) {
      L<Channels, Lmax, HasModes, SpinMode, Bridged, true, long>::run(args,
                                                                      stream);
    } else {
      L<Channels, Lmax, HasModes, SpinMode, Bridged, true, std::uint32_t>::run(
          args, stream);
    }
  } else {
    if (wide) {
      L<Channels, Lmax, HasModes, SpinMode, Bridged, false, long>::run(args,
                                                                       stream);
    } else {
      L<Channels, Lmax, HasModes, SpinMode, Bridged, false, std::uint32_t>::run(
          args, stream);
    }
  }
}

// Zone bridging is a compile-time specialization for the same reason as the
// native spin: a plain descriptor must not carry the switch arithmetic of the
// edge envelope, nor the accumulator and the branch of the analytical pair
// potential, of a bridged one.
template <int Channels,
          int Lmax,
          bool HasModes,
          int SpinMode,
          template <int, int, bool, int, bool, bool, typename> class L>
void dispatch_bridging(const Arguments& args, cudaStream_t stream) {
  if (args.contact_edges || args.pair_table) {
    dispatch_topology<Channels, Lmax, HasModes, SpinMode, true, L>(args,
                                                                   stream);
  } else {
    dispatch_topology<Channels, Lmax, HasModes, SpinMode, false, L>(args,
                                                                    stream);
  }
}

template <int Channels, int Lmax, int SpinMode>
struct NodeLauncher {
  static void readout(const Arguments& args, cudaStream_t stream) {
    using P = Profile<Channels, Lmax, SpinMode>;
    forward_readout_kernel<Channels, Lmax, SpinMode>
        <<<static_cast<int>(args.node_count), P::Threads, 0, stream>>>(args);
  }

  // Wider groups reduce shared memory at the cost of repeated loads. Use
  // them only if residency increases and narrow groups occupy less than
  // one quarter of the SM's warp capacity.
  static bool prefer_wide_nodes() {
    static DeviceMemo preferences;
    return preferences.get([](int device) {
      using Narrow = Profile<Channels, Lmax, SpinMode, kNodeLanesNarrow>;
      using Wide = Profile<Channels, Lmax, SpinMode, kNodeLanesWide>;
      int narrow_blocks = 0;
      int wide_blocks = 0;
      check_query(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &narrow_blocks,
              node_backward_kernel<Channels, Lmax, SpinMode, kNodeLanesNarrow>,
              Narrow::Threads, 0),
          "the occupancy query of the node backward");
      check_query(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &wide_blocks,
              node_backward_kernel<Channels, Lmax, SpinMode, kNodeLanesWide>,
              Wide::Threads, 0),
          "the occupancy query of the node backward");
      int threads_per_sm = 0;
      check_query(
          cudaDeviceGetAttribute(
              &threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device),
          "the thread capacity of a multiprocessor");
      const int warps_per_sm = threads_per_sm / kWarpSize;
      const int narrow_warps = narrow_blocks * (Narrow::Threads / kWarpSize);
      return static_cast<long>(wide_blocks > narrow_blocks &&
                               narrow_warps * 4 < warps_per_sm);
    }) != 0;
  }

  template <int NodeLanes>
  static void launch_node_backward(const Arguments& args, cudaStream_t stream) {
    using NodeProfile = Profile<Channels, Lmax, SpinMode, NodeLanes>;
    const int node_blocks =
        static_cast<int>((args.node_count + NodeProfile::NodeGroups - 1) /
                         NodeProfile::NodeGroups);
    node_backward_kernel<Channels, Lmax, SpinMode, NodeLanes>
        <<<node_blocks, NodeProfile::Threads, 0, stream>>>(args);
  }

  /// The readout VJP of every node of the launch into its moment gradient.
  static void backward(const Arguments& args, cudaStream_t stream) {
    if (prefer_wide_nodes()) {
      launch_node_backward<kNodeLanesWide>(args, stream);
    } else {
      launch_node_backward<kNodeLanesNarrow>(args, stream);
    }
  }
};

template <SpinLayout Layout, class Launch>
void dispatch_spin(const Arguments& args, const Launch& launch) {
  if constexpr (Layout == SpinLayout::None) {
    launch(std::integral_constant<int, 0>{});
  } else if (args.spin_mode == 2) {
    launch(std::integral_constant<int, 2>{});
  } else {
    launch(std::integral_constant<int, 1>{});
  }
}

template <int Channels,
          int Lmax,
          int SpinMode,
          template <int, int, bool, int, bool, bool, typename> class L>
void dispatch_modes(const Arguments& args, cudaStream_t stream) {
  if (args.radial_modes > 0) {
    dispatch_bridging<Channels, Lmax, true, SpinMode, L>(args, stream);
  } else {
    dispatch_bridging<Channels, Lmax, false, SpinMode, L>(args, stream);
  }
}

template <int Channels, int Lmax, SpinLayout Layout>
void launch_forward(const Arguments& args, cudaStream_t stream) {
  dispatch_spin<Layout>(args, [&](auto mode) {
    constexpr int SpinMode = decltype(mode)::value;
    dispatch_modes<Channels, Lmax, SpinMode, ForwardLauncher>(args, stream);
    NodeLauncher<Channels, Lmax, SpinMode>::readout(args, stream);
  });
}

template <int Channels, int Lmax, SpinLayout Layout>
void launch_backward(const Arguments& args, cudaStream_t stream) {
  dispatch_spin<Layout>(args, [&](auto mode) {
    constexpr int SpinMode = decltype(mode)::value;
    NodeLauncher<Channels, Lmax, SpinMode>::backward(args, stream);
    dispatch_modes<Channels, Lmax, SpinMode, BackwardLauncher>(args, stream);
  });
}

template <int Channels, int Lmax, SpinLayout Layout>
void launch_first_stage(FirstStage stage,
                        const Arguments& args,
                        cudaStream_t stream) {
  if (args.node_count == 0) {
    return;
  }
  dispatch_spin<Layout>(args, [&](auto mode) {
    constexpr int SpinMode = decltype(mode)::value;
    using Nodes = NodeLauncher<Channels, Lmax, SpinMode>;
    switch (stage) {
      case FirstStage::Readout:
        Nodes::readout(args, stream);
        return;
      case FirstStage::NodeBackward:
        Nodes::backward(args, stream);
        return;
      case FirstStage::EdgeBackward:
        dispatch_modes<Channels, Lmax, SpinMode, BackwardLauncher>(args,
                                                                   stream);
        return;
    }
  });
}

}  // namespace deepmd_dpa4c
