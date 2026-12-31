// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host-side launch interface of the further message-passing blocks of the
// compressed DPA4C descriptor.
//
// Block k reads per-node features of the edge sources -- keys, an encoded
// state and the neighbor term of an edge hidden layer -- that the node maps
// form from the moments and the invariants of block k - 1, and corrects the
// moments of the first block over the edges inside its own cutoff (see
// deepmd.execution.kernels.dpa4c.attention for the equations and the block
// record layout). Its stages are:
//
//   maps          node maps of block k from block k - 1: the source features,
//                 the null-mass logits of every centre and the divisor columns
//                 of the descriptor;
//   forward       the edge scan of block k over destination rows, which writes
//                 the moments of block k in the state layout of the first
//                 block together with the transport of every row, from which
//                 the readout of the first block forms the invariants of
//                 block k;
//   cotangents    the node part of the backward of block k: from the moment
//                 gradient of block k, the cotangents of every destination
//                 that its edges read and the moment gradient carried back to
//                 the first block;
//   backward      the edge scan of the backward over source rows: a canonical
//                 graph holds both directions of every bond, so the entries of
//                 the row of a source are the edges it emits, and the scan
//                 reduces source cotangents within a panel in registers
//                 and across panels in shared memory;
//   map_backward  the backward of the node maps, into the descriptor
//                 cotangent of block k - 1 and the moment gradient of its keys.
//
// Halo nodes can supply features to owned rows. Their own destination rows
// are empty. Between stages the caller refreshes the required halo features
// and destination cotangents from their owners (border_exchange.h).

#pragma once

#include <cuda_runtime.h>

#include "graph_compress_launch.h"

namespace deepmd_dpa4c {

/// Candidate row counts are powers of two, smallest first.
constexpr int kBlockRowCounts = 3;
__host__ __device__ constexpr int rows_per_block(int choice) {
  return 1 << choice;
}
constexpr int kBlockRows = rows_per_block(kBlockRowCounts - 1);

/// The time of the waves of the blocks of an edge scan over the rows of the
/// whole system for one, two, ..., kBlockRows rows per block, in a unit of
/// the scan (scan_waves).
struct ScanWaves {
  long time[kBlockRowCounts] = {};
};

constexpr int kBlockThreads = 256;
constexpr int kBlockWarps = kBlockThreads / kWarpSize;

/// Attention heads and hidden width of the state encoder of a further block,
/// widths the compiled operator specializes on.
constexpr int kBlockHeads = 2;
constexpr int kBlockStateHidden = 16;
/// Header of an attention record, followed by two padding words.
constexpr int kCutoff = 0;
constexpr int kInvariantKnee = 1;
constexpr int kKeyKnee = 2;
constexpr int kAmplitudeKnee = 3;
constexpr int kLogitCap = 4;
constexpr int kNullFloor = 5;
constexpr int kBlockHeader = 8;

/// Widths of a further block and the offsets of the sections of its record,
/// matching ``block_layout`` in deepmd.execution.kernels.dpa4c.attention.
///
/// The record is independent of any native-spin specialization: only the
/// descriptor-facing node-map matrices scale with ``descriptor_stride``, and
/// every edge-map offset after them is fixed relative to the start of the edge
/// section (``edge_section_offset(descriptor_stride)``).
template <int Channels, int Lmax>
struct BlockProfile {
  using P = Profile<Channels, Lmax, 0>;
  static constexpr int Heads = kBlockHeads;
  static constexpr int StateHidden = kBlockStateHidden;
  /// Non-scalar harmonic components, those of the keys of a node.
  static constexpr int Harmonics = (Lmax + 1) * (Lmax + 1) - 1;
  static constexpr int MaxComponents = 2 * Lmax + 1;
  static constexpr int KeyWidth = Harmonics * Heads;
  /// Fields of an edge, one per non-scalar degree and head.
  static constexpr int Fields = Lmax * Heads;
  /// Contraction depth of both edge maps: the fields, then a channel vector.
  static constexpr int Operand = Fields + Channels;

  /// Source features of a node: the keys, harmonic-major with the heads
  /// innermost, the encoded state and the neighbor term of the hidden layer.
  /// The keys are padded to a 16-byte multiple, so that the channels of the
  /// state and of the hidden term start on 16-byte boundaries and load as
  /// vectors.
  static constexpr int SourceState = aligned4(KeyWidth);
  static constexpr int SourceHidden = SourceState + Channels;
  static constexpr int SourceWidth = SourceHidden + Channels;
  /// Moments of degrees zero through Lmax, which a further block corrects.
  static constexpr int GeometricWidth = P::SpinOffset;
  /// Cotangents of a destination that its edges read: the moment gradient of
  /// the geometric degrees, padded to a 16-byte boundary, then that of the
  /// transported keys and of the softmax denominators.
  static constexpr int CotangentTransport = aligned4(GeometricWidth);
  static constexpr int CotangentMass = CotangentTransport + KeyWidth;
  static constexpr int CotangentWidth = aligned4(CotangentMass + Heads);
  /// Transport of a row: the transported keys over their denominators, then
  /// the denominators.
  static constexpr int TransportWidth = KeyWidth + Heads;
  /// Gate, value and neighbor projections. The first column tile reuses
  /// saturated inputs for the two separately weighted null-mass logits.
  static constexpr int NodeHidden = 2 * StateHidden;
  static constexpr int NodeWidth = NodeHidden + Channels;

  // Select compile-time coordinates even for a runtime degree. Indexing
  // the geometry arrays dynamically spills the layout into local memory.
  struct Degree {
    int width;
    int offset;
  };

  template <int L = 0>
  static constexpr Degree coordinates(int degree) {
    if constexpr (L < Lmax) {
      if (degree != L) {
        return coordinates<L + 1>(degree);
      }
    }
    return {P::Geometry.degree_channels[L], P::Geometry.degree_offset(L)};
  }
  static constexpr int width_of(int degree) {
    return coordinates(degree).width;
  }
  static constexpr int moment_offset(int degree) {
    return coordinates(degree).offset;
  }

  /// First harmonic of a degree from one in the key layout.
  static constexpr int harmonic_offset(int degree) {
    return degree * degree - 1;
  }

  static constexpr int harmonic_degree(int harmonic) {
    int degree = 1;
    for (int l = 2; l <= Lmax; ++l) {
      degree += harmonic >= harmonic_offset(l);
    }
    return degree;
  }

  static constexpr int projection_offset(int degree) {
    int offset = 0;
    for (int l = 1; l < degree; ++l) {
      offset += aligned4(width_of(l) * Heads);
    }
    return offset;
  }

  static constexpr int key_offset(int degree) {
    return kBlockHeader + projection_offset(degree);
  }

  /// Fixed prefix offset of the node input layer ``(descriptor_stride,
  /// NodeWidth)``.
  static constexpr int NodeWeight = key_offset(Lmax + 1);

  /// Offsets of the node-map tail and edge section for a given 32-byte aligned
  /// ``descriptor_stride``. Every section begins on a 16-byte boundary.
  static constexpr int state_output_offset(int descriptor_stride) {
    return NodeWeight + descriptor_stride * NodeWidth;
  }
  /// Head-major null-mass weights ``(Heads, descriptor_stride)``.
  static constexpr int null_weight_offset(int descriptor_stride) {
    return state_output_offset(descriptor_stride) + StateHidden * Channels;
  }
  /// Null-mass bias ``(Heads,)``, padded to a 16-byte multiple.
  static constexpr int null_bias_offset(int descriptor_stride) {
    return null_weight_offset(descriptor_stride) +
           aligned4(Heads * descriptor_stride);
  }
  /// Start of the edge-map section of the record.
  static constexpr int edge_section_offset(int descriptor_stride) {
    return null_bias_offset(descriptor_stride) + aligned4(Heads);
  }

  /// Offsets of the edge-map sections relative to ``edge_section_offset``.
  static constexpr int EdgeField = 0;
  static constexpr int EdgeAmplitude = EdgeField + Fields * Channels;
  static constexpr int EdgeGain = EdgeAmplitude + Channels * Channels;
  static constexpr int EdgeOutput = EdgeGain + Fields * Channels;
  static constexpr int EdgeAmplitudeT = EdgeOutput + Channels * Channels;
  static constexpr int EdgeOutputT = EdgeAmplitudeT + Channels * Channels;
  static constexpr int EdgeTransport = EdgeOutputT + Channels * Channels;
  static constexpr int output_offset(int degree) {
    return EdgeTransport + Channels * Heads + projection_offset(degree);
  }
  static constexpr int EdgeSectionWidth = output_offset(Lmax + 1);

  static constexpr int record_width(int descriptor_stride) {
    return edge_section_offset(descriptor_stride) + EdgeSectionWidth;
  }
};

/// Arguments of one stage of a further block over one run of nodes.
///
/// ``edges`` carries the graph and the radial representation of the first
/// block exactly as the descriptor launches read them, with its node range
/// set to the run. Buffers of the whole node set are indexed by absolute node
/// id, like ``edges.atype``, because the edges of a run read the rows of
/// other runs; buffers of the run are offset by the caller, like
/// ``edges.descriptor``. Node maps read the preceding readout's descriptor and
/// state directly from ``edges``. Their backward replaces the descriptor with
/// its cotangent. Edge scans write the current block's ``edges.state_out``.
struct BlockArguments {
  Arguments edges;
  /// Record of the block, BlockProfile layout.
  const float* record = nullptr;
  /// Runtime descriptor and state strides of the active first-block profile,
  /// keeping every further-block kernel independent of ``SpinMode``.
  int descriptor_width = 0;
  int descriptor_stride = 0;
  int descriptor_divisor_offset = 0;
  int moment_width = 0;
  int state_stride = 0;
  /// Destination rows per block of the edge scans for which the grid of a
  /// launch provides; the blocks take as many or more (scan_block_rows).
  int grid_rows = 0;
  /// Waves of the blocks of an edge scan, from which they choose their rows.
  ScanWaves waves;
  /// Rows of the run that the edge scans visit, ascending, and their number,
  /// both in device memory; null for every row of the run. The grid of a
  /// launch covers every row of the run, and its blocks past the visited rows
  /// retire.
  const int* scan_rows = nullptr;
  const int* scan_row_count = nullptr;

  // === All nodes, including halo rows ===
  /// Source features, (N, SourceWidth).
  float* sources = nullptr;
  /// Destination cotangents, (N, CotangentWidth).
  float* cotangents = nullptr;

  // === Owned nodes ===
  /// Moments and norms of the first block, (owned, StateStride).
  const float* first_state = nullptr;
  /// Null-mass logits, (owned, Heads).
  float* centers = nullptr;
  /// Calibrated divisor columns carried by every block, (owned, 2).
  float* divisors = nullptr;
  /// Moment gradient carried back to the first block, (owned, StateStride).
  float* carried = nullptr;
  /// Whether the cotangent stage adds to ``carried`` rather than writing it.
  bool accumulate_carried = false;

  // === Run ===
  /// Transport for the backward, (run, TransportWidth), null for energies
  /// alone.
  float* transport = nullptr;
  /// Node-backward output at the moments of block k, (run, StateStride).
  const float* moment_gradient = nullptr;
  /// Cotangent of the null-mass logits, (run, Heads).
  float* center_gradient = nullptr;
  /// Cotangent of the source features of every row, (run, SourceWidth).
  float* source_gradient = nullptr;
  /// Virial of the edges every row emits, which the backward adds, (run, 9).
  float* source_virial = nullptr;
  /// Moment gradient of the keys of block k, in the node-backward layout of
  /// block k - 1, (run, StateStride).
  float* keys_gradient = nullptr;
  /// Cotangent of the node input layer of every row, which the backward of the
  /// node maps passes between its two kernels, (run, NodeWidth).
  float* map_cotangent = nullptr;
};

/// Stages of a further block; see the head of this file.
enum class BlockStage : int {
  Maps = 0,
  Forward = 1,
  Cotangents = 2,
  Backward = 3,
  MapBackward = 4,
};

/// Each enabled DPA4C_BISPECTRUM_BLOCK entry instantiates one specialization.
template <int Channels, int Lmax>
void launch_block(BlockStage stage,
                  const BlockArguments& arguments,
                  cudaStream_t stream);

}  // namespace deepmd_dpa4c
