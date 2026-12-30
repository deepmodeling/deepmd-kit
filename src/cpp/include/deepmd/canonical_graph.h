// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stdint.h>

/**
 * @file
 * @brief Compact canonical graphs for GPU inference.
 *
 * @par Graph arrays
 * All d_* arrays are contiguous on the model device. The cell (box),
 * communicator (world), DP_HaloExchange and DP_CanonicalStep descriptors
 * are on the host. Store nloc owned nodes first, then halo nodes, with
 * one int64 model type in d_atype per node. Each edge points from a
 * destination to the selected periodic image of a source, in angstroms.
 * Multi-block DPA4C requires a reverse edge with opposite displacement
 * for every edge, including periodic images. Another rank can own the
 * reverse destination row. The caller ensures this on each graph update.
 *
 * Group edges by destination. A compressed sparse row (CSR) array has
 * nall_nodes + 1 int64 offsets starting at zero and ending at the number
 * of real edges. Rows of d_destination_row_ptr identify destinations.
 * For a nonempty domain, allocate edge_storage >= max(2, real edge count)
 * slots for d_source, FP32 triples in d_edge_vec and, when present,
 * int64 positions in d_source_order. Padding belongs to neither CSR.
 * d_source contains signed node indices aligned to index_width bytes.
 * Use four or eight bytes, with eight required above 2^31 nodes.
 * d_source_row_ptr groups positions in d_source_order by source. Omit
 * both only when no atomic virial is requested and the model's source
 * CSR query returns false.
 *
 * @par Results
 * Supply d_atom_energy for nloc owners and d_force for nall_nodes Cartesian
 * triples. Native spin also needs d_force_mag with the same shape. Optional
 * d_virial and d_atom_virial hold nine row-major values for the domain
 * and per node, respectively. See DP_CanonicalStep for callback outputs.
 * Return ghost force and atomic virial contributions to their owners.
 * Setting collective alone does not enable force return. A C++ engine
 * can bind deepmd::CanonicalForceFold in canonical_binding.h to the
 * exchange on each rank for a collective step with nonzero plan_generation
 * and no atomic virial. Only then does the consumer read the owned force
 * prefix. A model that does not read halo features accepts an exchange
 * only for this bound force return.
 *
 * @par Complete systems and domains
 * A long-range model reads d_coord (nall_nodes, 3) and requires a complete
 * system. On one rank, nall_nodes equals nloc for a nonperiodic system.
 * Periodic halo nodes are images of owned nodes. Pass nine host cell
 * values with lattice vectors as rows for a periodic system and null
 * otherwise. Positions and cell lengths use angstroms. Only models with
 * periodic long-range support can use a cell for long-range interactions.
 * Across ranks the model reads owned positions on every rank, including
 * ranks without nodes. Only a distributed long-range call permits a domain
 * with nall_nodes, nloc and edge_storage all zero and null node and edge
 * buffers.
 *
 * A model requiring halo features needs an exchange when halo nodes are
 * present. Include every participating rank on each step, even those
 * without owned nodes. Pass the address of the partition's MPI_Comm in
 * world, or null for a single rank. Serialize calls on each communicator
 * in the same order on all ranks. For overlapping evaluations, duplicate
 * distinct communicators collectively in the same order on every rank.
 * Concurrent MPI calls require MPI_THREAD_MULTIPLE.
 *
 * @par Streams and lifetimes
 * A null stream selects the calling thread's current stream on the model
 * device and waits for completion. A non-null CUDA stream orders input,
 * evaluation and consumption, and work can remain in flight on return.
 * Keep device buffers and the model alive until the caller stream finishes.
 * Evaluations of one model on different streams run in call order.
 * Repeated calls with a stable layout may use graph replay. Changing a
 * periodic long-range cell waits for earlier reads. Setting the charge
 * and spin condition waits for prior evaluations of that model and
 * completes the update before returning.
 */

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
 * For a nonempty domain, supply a non-null caller stream, bind_stream,
 * consume and a host layout array with positive layout_size. The fill
 * callback is optional. Keep this descriptor and its context valid through
 * the call. The consumer must enqueue reads on the bound stream before
 * returning. It receives the spatial force field, followed by the magnetic
 * force field for native spin. With a consumer, the evaluator does not
 * write the force arrays. Energy and virial outputs can be null.
 *
 * A native-spin step supplying only mapped types, with all callbacks null,
 * uses the pointer outputs. Supply both force arrays and owned energies.
 *
 * The producer fills a preallocated graph. Force components are IEEE
 * floating-point values of the indicated byte width. Neither callback
 * retains borrowed storage. During warmup and capture, bind_stream can
 * select a non-blocking stream for both callbacks. The backend orders
 * this work with the caller stream. Binding a null stream restores the
 * caller stream and must not throw. Replay executes only recorded device
 * work. Include each captured device address, extent and scalar in layout.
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
