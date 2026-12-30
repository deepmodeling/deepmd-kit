// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stdint.h>

/**
 * @brief Spatial subdivision of a canonical graph into replicated domains.
 *
 * A positive hop count covers the entire dependency neighborhood of each
 * owned node. The memory estimate excludes graph buffers owned by the caller.
 * All fields are zero when the model supplies no usable subdivision plan.
 */
typedef struct DP_CanonicalSlab {
  int hops;            /**< Number of neighbor shells around each owner. */
  int64_t node_bytes;  /**< Workspace per node, including replicas. */
  int64_t fixed_bytes; /**< Workspace independent of the node count. */
} DP_CanonicalSlab;

/** Width of node indices in bytes; edge counts and CSR positions are int64. */
typedef enum DP_CanonicalIndexWidth {
  DP_CANONICAL_INDEX32 = 4,
  DP_CANONICAL_INDEX64 = 8
} DP_CanonicalIndexWidth;

/**
 * @brief Halo exchange of the node set of one domain of a decomposed system,
 * the forward communication of a LAMMPS brick decomposition in model-node
 * space.
 *
 * The node set holds the ``nloc`` owned nodes first, then the halo nodes,
 * images of atoms that the swaps deliver. Swap ``s`` sends ``sendnum[s]``
 * nodes to rank ``sendproc[s]`` and receives ``recvnum[s]`` nodes from rank
 * ``recvproc[s]`` into the consecutive halo nodes from ``firstrecv[s]``; the
 * first swap receives into node ``nloc``, every further swap into the node
 * after those of the swap before it, and together they fill every halo node.
 * A swap whose two ranks are the caller's copies its nodes. The swaps run in
 * order, so a swap may send halo nodes that an earlier swap received. The
 * arrays of the swaps reside in host memory and the send list on the model
 * device.
 *
 * A single-device step for a model admitting replicated domains may instead
 * provide an explicitly empty exchange for a complete replica domain. The first
 * nloc nodes own the energies. Additional rows cover the entire message
 * dependency closure, including the initial embedding. The caller sets the
 * frame atom count and accumulates force and atomic virial from every replica.
 */
typedef struct DP_HaloExchange {
  /** Number of swaps. */
  int nswap;
  /** Rank each swap sends to, shape ``(nswap)``. */
  const int* sendproc;
  /** Rank each swap receives from, shape ``(nswap)``. */
  const int* recvproc;
  /** Nodes each swap sends, shape ``(nswap)``. */
  const int* sendnum;
  /** Nodes each swap receives, shape ``(nswap)``. */
  const int* recvnum;
  /** First halo node each swap receives into, shape ``(nswap)``. */
  const int* firstrecv;
  /** Nodes the swaps send, concatenated in swap order, on the device. */
  const int* d_sendlist;
  /** Nonzero identity of an immutable border plan within this partition.
   * Advance on every rank at each rebuild, including changes to the device,
   * domain or plan producer that reuse storage. Zero disables caching. */
  uint64_t plan_generation;
  /** Optional device mask of shape ``(nall_nodes)``. A nonzero ghost entry
   * denotes a possible source before the next rebuild, including the neighbor
   * skin. Intermediate forwarding nodes are inferred from the swaps. */
  const int* d_required;
  /** All ranks of the partition participate in the same rebuild and model
   * evaluations. Required for collective preparation and pruning. */
  int collective;
} DP_HaloExchange;

/** Borrowed, contiguous three-component vector field on the model device. */
typedef struct DP_DeviceField {
  const void* data;
  int item_size;
} DP_DeviceField;

/** Stream-ordered operations of one engine step.
 *
 * The producer fills a preallocated graph and the consumer enqueues reads of
 * the contiguous force rows while the evaluator still owns them. Components
 * are IEEE floating-point values of the indicated byte width. Both callbacks
 * retain no borrowed storage. For warmup and capture, bind_stream can
 * select a non-blocking stream for both callbacks. The backend orders this
 * work with the caller stream. Binding a null stream restores the caller
 * stream and must not throw. During graph
 * replay only their recorded device work executes. The layout therefore
 * includes every captured device address, extent and scalar of the callbacks.
 */
typedef struct DP_CanonicalStep {
  void* context;
  void (*bind_stream)(void*, void*);
  void (*fill)(void*);
  void (*consume)(void*, const DP_DeviceField*, int);
  const int64_t* layout;
  int64_t layout_size;
  /** Sorted, unique model indices of all mapped real elements on the host.
   * Empty when the set may change between calls without a host update. */
  const int64_t* mapped_types;
  int64_t mapped_count;
} DP_CanonicalStep;

#ifdef __cplusplus
namespace deepmd {
/** Logical model rows for graph replay, independent of storage capacity. */
class CanonicalNodeBucket {
 public:
  int64_t update(int64_t count, int64_t limit) {
    constexpr int64_t width = 256;
    const int64_t padding = (width - count % width) % width;
    const int64_t rounded = padding > limit - count ? limit : count + padding;
    if (count == 0 || rows_ < rounded || rows_ > limit ||
        rows_ - rounded > width) {
      rows_ = rounded;
    }
    return rows_;
  }

 private:
  int64_t rows_ = 0;
};

/** Select node-index width, preserving signed words at native host boundaries.
 */
inline DP_CanonicalIndexWidth canonical_index_width(int64_t node_count) {
  return node_count <= (int64_t{1} << 31) ? DP_CANONICAL_INDEX32
                                          : DP_CANONICAL_INDEX64;
}
}  // namespace deepmd
#endif
