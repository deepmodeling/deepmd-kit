// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host-side launch interface of the compressed DPA4C descriptor.
//
// The kernel templates are instantiated in generated translation units
// (sources.cmake), one per angular degree for the widest scalar widths and one
// per width for the others, which keeps the compile time of the topology
// specializations bounded and parallel. The dispatching translation unit only
// sees the plain argument bundle declared here.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "dpa4c/infer/geometry.h"
#include "layout.h"

namespace deepmd_dpa4c {

/// Element type of the topology indices, folded to two widths because a
/// signed and an unsigned 32-bit index share their representation over the
/// non-negative range that node and edge identifiers occupy.
enum class IndexKind : int { Bits32 = 0, Bits64 = 1 };

/// Words of the presence bitmap of the node types of a system, which covers
/// the types below 32 times this count (`Arguments::type_present`).
constexpr int kTypeWords = 4;

/// Mode profiles that a folded scan carries as extra features and that a
/// slotted scan holds in the slots of its types. A model with more modes
/// scans unfolded.
constexpr int kFoldedModes = 4;

/// Complete argument bundle of one descriptor launch.
///
/// Pointers that a given direction does not read stay null. All tensors are
/// contiguous. The tables, weights and per-node and per-edge features are
/// fp32. Topology indices and coupling records are integers. The node-type
/// summary contains an integer mismatch flag and a presence bitmap. Force
/// totals use 64-bit fixed point. Each node accumulates pair terms in
/// float32 and adds the sum to its float64 energy.
struct Arguments {
  long node_count = 0;
  // Rows of the whole system that the operator evaluates -- every node, or the
  // owned nodes of a node set with halo rows -- from which the edge scans
  // choose their row split and their co-scheduled blocks, both of which change
  // the summation order of a row, so that every run of a tiled system takes
  // the schedule of the whole system.
  long system_node_count = 0;
  // Slots of the edge storage, at least the edges of every row.
  long edge_count = 0;
  int lmax = 2;
  int interval_count = 0;
  int type_count = 0;
  int table_width = 0;
  int radial_modes = 0;
  // First node of the launched run within the system. Node-indexed buffers are
  // already offset by the caller; the atom type table is not, because neighbor
  // lookups index it with absolute source indices.
  long node_begin = 0;
  // Whether this run owns the reserved edge slots past the physical count.
  // They lie beyond every destination row, so only the run that ends at the
  // last node may clear them; an earlier run would erase the gradients that
  // later runs are about to write.
  bool clear_padding = true;
  // Whether the canonical edge scans request the bond vectors of each row into
  // L2 as the row starts, and the slotted scans its source indices as well.
  // Set when the bond vectors of the edge storage exceed the L2 cache, as
  // those of a graph that fills the storage then stream from DRAM: a row's
  // vectors are contiguous, the lanes of a warp that scans the row request
  // one 128-byte line each until the row is covered, and the transfer then
  // overlaps the scan of the row instead of stalling the first use of every
  // line. A caller may size the storage beyond the edges.
  bool prefetch_bonds = false;
  int coupling_count = 0;
  float table_stride = 0.0f;
  float table_max = 0.0f;
  float rcut = 0.0f;
  float eps = 0.0f;
  float degree_floor = 0.0f;
  // Inner fraction `a` of the contact clamp, in (0, 1): the separation a
  // pair is read at is frozen at and below `a` times its data edge
  // (`contact_edges`). Zero without a clamp.
  float contact_inner = 0.0f;
  bool canonical = false;
  // Native-spin symmetry: zero without spin, one for orbit, two for exchange.
  // The channel width follows the degree profile.
  std::uint8_t spin_mode = 0;
  IndexKind index_kind = IndexKind::Bits64;

  const void* edge_index = nullptr;
  const void* destination_order = nullptr;
  const float* edge_vec = nullptr;
  const bool* edge_mask = nullptr;
  const long* destination_row_ptr = nullptr;
  const long* atype = nullptr;
  const float* table = nullptr;
  // Low-rank radial table of the single-type and slotted scans, null when
  // the descriptor carries none: the leading ``C1`` channels, the ``Basis``
  // functions on which the scalar-only channels are expanded, then the radial
  // modes, in the layout of ``table``. ``basis_matrix`` is the transpose of
  // the expansion, of shape ``(Basis, C0 - C1)``: channel ``c >= C1`` is the
  // sum over ``k`` of ``basis_matrix[k * (C0 - C1) + c - C1]`` times basis
  // function ``k``.
  const float* basis_table = nullptr;
  const float* basis_matrix = nullptr;
  const float* pair_film = nullptr;
  const float* pair_mixing = nullptr;
  const float* type_embedding = nullptr;
  const float* readout_matrices = nullptr;
  const int* coupling_meta = nullptr;
  const int* coupling_entry = nullptr;
  const float* coupling_value = nullptr;
  const float* output_mean = nullptr;
  const float* output_inv_std = nullptr;
  // Data edge of every ordered type pair in Å, the shortest separation that the
  // configured number of training frames reach, in row
  // `center * type_count + neighbor` over the whole type table including the
  // padding row. Null without a contact clamp.
  // Read by the bridged specializations only.
  const float* contact_edges = nullptr;
  const float* descriptor_gradient = nullptr;
  const float* state = nullptr;
  // Device word that stays zero while every node of the system carries the
  // type of node zero. A canonical launch of such a system scans the bare
  // radial features; null disables that scan.
  const int* type_mismatch = nullptr;
  // === Native spin ===
  // Present together or not at all. ``spin`` is indexed by absolute node id,
  // like ``atype``, because neighbour lookups address it with source indices.
  // ``spin_type`` packs the four per-type scalars a node needs -- the fused
  // gate over reference magnitude, the bare gate that the magnetic
  // coordination family counts, and the two on-site weights -- so one node
  // reads them in a single 128-bit load.
  const float* spin = nullptr;
  const float* spin_pair = nullptr;
  const float* spin_type = nullptr;

  // === Analytical pair potential ===
  // Present together or not at all, and read by the edge backward only, which
  // is the one scan that sees an edge together with the energy cotangent of
  // its destination. Each table row defines a truncated screened potential.
  // ``pair_seed`` is that cotangent and ``pair_energy`` the fp64 node energies
  // onto which the scan adds phi/2 per edge. Both are node indexed and offset
  // by the caller, like ``descriptor``.
  const float* pair_table = nullptr;
  const double* pair_seed = nullptr;
  double* pair_energy = nullptr;

  float* descriptor = nullptr;
  float* state_out = nullptr;
  float* moment_gradient = nullptr;
  // Divisor columns of the descriptor, two per node and offset by the caller
  // like ``descriptor``, which a readout launched apart from the scan that
  // emits them copies (FirstStage::Readout); null for every other launch.
  const float* divisors = nullptr;
  // Per-edge energy cotangent. A null pointer skips the store, which a
  // backward that assembles the force itself only needs for the per-atom
  // virial.
  float* edge_gradient = nullptr;
  // Per-node on-site magnetic gradient and the per-edge contribution to the
  // source node's magnetic gradient. The latter is reduced onto source nodes
  // either by the shared edge force assembly, which walks the source CSR, or
  // by the fused assembly below.
  float* spin_gradient = nullptr;
  float* edge_spin_gradient = nullptr;

  // === Fused force assembly ===
  // Present together or not at all. The edge backward then closes the
  // conservative force and the virial itself:
  //
  //   force[i] = sum(dst=i) g_e - sum(src=i) g_e
  //   W_i      = sum(dst=i) -g_e (x) r_e
  //
  // ``force`` and, for a spin-conditioned launch, ``spin_force`` (the source
  // totals of the magnetic edge cotangent) hold signed fixed-point sums in
  // units of ``1 / kForceFixedScale`` over the absolute node axis, like
  // ``atype``, because the source half lands on nodes of other runs; node
  // ``n`` owns the ``kForceWords`` words from ``n * kForceWords``.
  // ``node_virial`` holds the nine destination-attributed components of each
  // node of the run, offset by the caller like ``descriptor``.
  unsigned long long* force = nullptr;
  unsigned long long* spin_force = nullptr;
  float* node_virial = nullptr;

  // === Node types of the system ===
  // Bitmap of the node types of the system, `kTypeWords` device words in
  // which bit `t % 32` of word `t / 32` is set when a node carries type `t`,
  // written by the scan of the node types that also writes `type_mismatch`.
  // A canonical launch of a system of a few types slots the mode profiles
  // and the low-rank basis functions of every edge by the type of its source
  // (see `TypeSlots`). It is null, which disables the slotted scans, for a
  // launch that is not canonical, of more types than the bitmap covers, the
  // padding type included, of more than `kFoldedModes` radial modes, and of a
  // descriptor without modes and without a low-rank table.
  const unsigned* type_present = nullptr;
};

/// Resolution of the fixed-point force sums, 2^32 per unit.
///
/// Integer addition is associative, so the totals do not depend on the order
/// in which concurrent atomics land and the force is reproducible bit for bit.
/// Each contribution is rounded to the nearest multiple of 2^-32 eV/Å, an
/// absolute error of at most 1.2e-10 eV/Å that lies below its fp32 rounding
/// once it exceeds about 2e-3 eV/Å, and a node keeps a range of 2^31 eV/Å
/// (see kForceFixedLimit).
constexpr float kForceFixedScale = 4294967296.0f;

/// Fixed-point words per node of the force sums: the three components and the
/// range word, so that the 32 bytes of a node fill exactly one sector. The
/// three atomics an edge adds onto its source then land in one sector and
/// travel in one instruction, which is what bounds the source scatter of the
/// edge backward.
constexpr int kForceWords = 4;

/// Word of the fixed-point totals of a node that a contribution of
/// kForceFixedLimit or more sets; the node then reports its energy as not a
/// number, which marks the forces of its frame.
constexpr int kForceRangeWord = 3;

/// Magnitude in eV/Å from which a force contribution lies outside the range
/// of the fixed-point totals: half the range of a node, which every
/// contribution whose conversion would saturate reaches, while any two
/// contributions below it sum within the range. The check covers each
/// contribution: a total that leaves the range through three or more
/// contributions below the limit is not detected, which takes three
/// neighbours of one atom within 0.001 Å (carbon) to 0.01 Å (uranium) of it
/// under the unscreened Coulomb repulsion, and closer under any screened pair
/// term.
constexpr float kForceFixedLimit = 1073741824.0f;

// === Compile-time descriptor profile ===

// Certified low-rank expansions cover the scalar-only channels from C1
// onward. The basis width must tile complete edge groups. Native-spin
// expansions serve only the single-type geometry scan.
constexpr int low_rank_basis(int channels, int spin_mode = 0) {
  if (spin_mode) {
    return channels == 128 ? 64 : 0;
  }
  return channels == 64 || channels == 128 ? 32 : 0;
}

// NodeLauncher::prefer_wide_nodes selects a width from measured occupancy.
// Wider groups reduce the number of nodes sharing the block's scratch space.
constexpr int kNodeLanesNarrow = 8;
constexpr int kNodeLanesWide = 16;

// A warp handles 32 / width edges concurrently. Each lane owns one channel
// per tile, so narrower groups increase both concurrency and register use.
// Spin and backward scans carry additional moments and cotangents.
template <int Channels>
struct EdgeMap;

template <>
struct EdgeMap<8> {
  static constexpr int Forward = 2;
  static constexpr int Backward = 2;
  static constexpr int SpinForward = 4;
  static constexpr int SpinBackward = 2;
};
template <>
struct EdgeMap<16> {
  static constexpr int Forward = 4;
  static constexpr int Backward = 4;
  static constexpr int SpinForward = 4;
  static constexpr int SpinBackward = 4;
};
template <>
struct EdgeMap<32> {
  static constexpr int Forward = 8;
  static constexpr int Backward = 4;
  static constexpr int SpinForward = 8;
  static constexpr int SpinBackward = 4;
};
template <>
struct EdgeMap<64> {
  static constexpr int Forward = 8;
  static constexpr int Backward = 8;
  static constexpr int SpinForward = 8;
  static constexpr int SpinBackward = 4;
};
template <>
struct EdgeMap<128> {
  static constexpr int Forward = 16;
  static constexpr int Backward = 8;
  static constexpr int SpinForward = 16;
  static constexpr int SpinBackward = 8;
};

// ``SpinMode`` is zero without spin, one for orbit and two for exchange.
// It is deliberately without a default because it changes the moment
// layout and the descriptor width, so an instantiation that omits it would
// silently read a spin-free layout out of a spin-conditioned buffer.
// ``NodeLanes`` overrides the node-group width; zero selects the narrow
// candidate. Only the node kernels instantiate the override, so the edge
// kernels and every existing use of ``Profile`` are unaffected.
template <int Channels, int Lmax, int SpinMode, int NodeLanes = 0>
struct Profile {
  static constexpr bool HasOrbit = SpinMode == 1;
  static constexpr GeometryLayout Geometry{Channels, Lmax};
  static constexpr int C0 = Channels;
  static constexpr int C1 = Geometry.degree_channels[1];
  static constexpr int C2 = Geometry.degree_channels[2];
  static constexpr int K1 = Geometry.ranks[0];
  static constexpr int K2 = Geometry.ranks[1];
  // Capacity of the certified scalar-only expansion. Native channels stay
  // in the degree-one prefix and retain their edge-local amplitudes.
  static constexpr int Basis = low_rank_basis(Channels, SpinMode);

  // === Native spin widths ===
  // The neighbour spin width follows the degree-two width. Exchange omits
  // the bond-projected vector family and the geometric quadrupole cross Gram.
  static constexpr int Cs = SpinMode ? C2 : 0;
  // Reduced families: neighbour moment magnitude, magnetic coordination, the
  // isotropic neighbour spin vector, the bond-projected neighbour spin vector,
  // and the single neighbour spin quadrupole.
  static constexpr int SpinEdgeWidth =
      SpinMode ? (HasOrbit ? 8 : 5) * Cs + 5 : 0;
  // Node-local on-site vector and quadrupole, written outside the division.
  static constexpr int SpinNodeWidth = SpinMode ? 8 : 0;
  static constexpr int SpinMomentWidth = SpinEdgeWidth + SpinNodeWidth;
  // Channel width of the joint degree-one spin block: the on-site moment, the
  // isotropic neighbor channels and, in orbit mode, bond-projected channels.
  // The two neighbour families share one grading, so one Gram over the joint
  // block emits every admissible degree-one spin invariant.
  static constexpr int SpinVectorWidth =
      SpinMode ? 1 + (HasOrbit ? 2 : 1) * Cs : 0;

  // Flat moment layout: degree zero, degree one, degree two, the
  // single-channel high degrees in increasing order, then the spin families.
  static constexpr int ScalarOffset = 0;
  static constexpr int VectorOffset = C0;
  static constexpr int TensorOffset = C0 + 3 * C1;
  static constexpr int HighOffset = TensorOffset + 5 * C2;
  static constexpr int High3 = Lmax >= 3 ? 7 : 0;
  static constexpr int High4 = Lmax >= 4 ? 9 : 0;
  static constexpr int HighCount = High3 + High4;
  static constexpr int SpinOffset = Geometry.moment_width;
  static constexpr int SpinMagnitude = SpinOffset;             // Cs
  static constexpr int SpinCoordination = SpinMagnitude + Cs;  // Cs
  static constexpr int SpinVector = SpinCoordination + Cs;     // 3 * Cs
  static constexpr int SpinBond = SpinVector + 3 * Cs;         // 3 * Cs
  static constexpr int SpinTensor = SpinBond + (HasOrbit ? 3 * Cs : 0);  // 5
  static constexpr int SpinOnsiteVector = SpinTensor + 5;                // 3
  static constexpr int SpinOnsiteTensor = SpinOnsiteVector + 3;          // 5
  static constexpr int MomentWidth = SpinOffset + SpinMomentWidth;
  static constexpr int StateWidth = MomentWidth + 2;
  // Row stride of the state and moment-gradient buffers, rounded up to an
  // eight-float (32-byte) sector boundary so warp-wide reads and writes align
  // to single cache sectors on every profile.
  static constexpr int StateStride = aligned8(StateWidth);

  // Cached intermediates of the invariant readout.
  static constexpr int AlignedWidth = 3 * C1 + 5 * C2;
  static constexpr int ProbeWidth = 3 * K1 + 5 * K2;

  // Descriptor layout.
  static constexpr int Gram1 = triangular(C1);
  static constexpr int Gram2 = triangular(C2);
  static constexpr int Bis112 = triple_outputs(1, 1, 2, K1, K2);
  static constexpr int Bis222 = triple_outputs(2, 2, 2, K1, K2);
  static constexpr int Quartic = K1 * K2;
  static constexpr int OutputScalar = 0;
  static constexpr int OutputGram1 = Geometry.gram_base;
  static constexpr int OutputGram2 = OutputGram1 + Gram1;
  static constexpr int OutputGram3 = OutputGram2 + Gram2;
  static constexpr int OutputBis112 = Geometry.bispectrum_base;
  static constexpr int OutputBis222 = Geometry.closed_222_base;
  static constexpr int OutputQuartic = Geometry.quartic_base;

  // Spin invariants of even spin order. The quadrupole Gram omits its
  // on-site self-term, which the identity |B_2(s)|^2 = |s|^4 makes a per-type
  // constant times the square of the vector block's on-site self-term.
  static constexpr int SpinGramVector =
      SpinMode ? triangular(SpinVectorWidth) : 0;
  static constexpr int SpinGramTensor = SpinMode ? 2 : 0;
  static constexpr int SpinCross = HasOrbit ? 2 * C2 : 0;
  static constexpr int SpinDim =
      SpinGramVector + SpinGramTensor + SpinCross + 2 * Cs;
  static constexpr int OutputSpinGramVector = Geometry.divisor_base;
  static constexpr int OutputSpinGramTensor =
      OutputSpinGramVector + SpinGramVector;
  static constexpr int OutputSpinCross = OutputSpinGramTensor + SpinGramTensor;
  static constexpr int OutputSpinMagnitude = OutputSpinCross + SpinCross;
  static constexpr int OutputSpinCoordination = OutputSpinMagnitude + Cs;
  // The two moment divisors close the geometric block. Normalization is
  // otherwise irreversible, so without them neither the readout nor the
  // fitting network can see the effective coordination they encode.
  static constexpr int OutputDivisor = Geometry.divisor_base + SpinDim;
  static constexpr int OutputType = Geometry.type_base + SpinDim;
  static constexpr int OutputWidth = Geometry.output_width + SpinDim;
  // Row stride of internal descriptor and descriptor-gradient buffers, rounded
  // up to an eight-float (32-byte) sector boundary so 16-byte vector loads and
  // 32-byte sector-aligned stagers apply unconditionally across every profile.
  static constexpr int OutputStride = aligned8(OutputWidth);

  // The group width does not widen for the high angular degrees. Their
  // single-channel components add one accumulator per lane and tile, but every
  // measured widening lost more to the reduced edge concurrency than it
  // recovered in register pressure.
  static constexpr int ForwardEdgeWidth =
      SpinMode ? EdgeMap<Channels>::SpinForward : EdgeMap<Channels>::Forward;
  static constexpr int BackwardEdgeWidth =
      SpinMode ? EdgeMap<Channels>::SpinBackward : EdgeMap<Channels>::Backward;
  static constexpr int NodeWidth =
      NodeLanes != 0 ? NodeLanes : kNodeLanesNarrow;
  static constexpr int NodeGroups = kWarpSize / NodeWidth;
  static constexpr int Threads = kWarpSize;
};

/// Widths with a known layout. Only enabled shapes have CUDA kernels.
#define DPA4C_FOR_EACH_CHANNEL(macro) \
  macro(8) macro(16) macro(32) macro(64) macro(128)

/// Compile-time spin shard layout for bispectrum descriptors.
enum class SpinLayout : int { None = 0, Inline = 1 };

/// One direction of the descriptor for one scalar width, angular degree, and
/// spin layout. Instantiated across generated parallel shards
/// (``c<width>_l<degrees>[_spin_inline].cu``).
template <int Channels, int Lmax, SpinLayout Layout>
void launch_forward(const Arguments& arguments, cudaStream_t stream);
template <int Channels, int Lmax, SpinLayout Layout>
void launch_backward(const Arguments& arguments, cudaStream_t stream);

/// Stages of the first block that the composition of several blocks launches
/// one at a time, where a single block launches them together.
enum class FirstStage : int {
  /// The invariant readout of ``state_out`` into ``descriptor``.
  Readout = 0,
  /// The readout VJP of ``descriptor_gradient`` at ``state`` into
  /// ``moment_gradient``.
  NodeBackward = 1,
  /// The edge scans of the backward from ``moment_gradient``.
  EdgeBackward = 2,
};

/// One stage of the first block, instantiated beside launch_forward /
/// launch_backward for each SpinLayout shard.
template <int Channels, int Lmax, SpinLayout Layout>
void launch_first_stage(FirstStage stage,
                        const Arguments& arguments,
                        cudaStream_t stream);

}  // namespace deepmd_dpa4c
