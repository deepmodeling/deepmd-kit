// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#ifdef DEEPMD_BUILDING_LIBRARY
#define DP_API __declspec(dllexport)
#else
#define DP_API __declspec(dllimport)
#endif
#else
#define DP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** ABI of the structures below. The SDK target supplies DP_BUILD_ID. */
#define DP_ABI_VERSION 11u
#ifndef DP_BUILD_ID
#define DP_BUILD_ID ((const char*)0)
#endif

typedef struct DP_Program DP_Program;
typedef struct DP_Session DP_Session;
typedef struct DP_Result DP_Result;

typedef int32_t DP_Status;
enum DP_StatusCode {
  DP_OK = 0,
  DP_INVALID_ARGUMENT = 1,
  DP_UNSUPPORTED = 2,
  DP_NOT_REQUESTED = 3,
  DP_INSUFFICIENT_CAPACITY = 4,
  DP_OUT_OF_MEMORY = 5,
  DP_RUNTIME_ERROR = 6,
  DP_ABI_MISMATCH = 7,
  DP_BUILD_MISMATCH = 8,
  DP_INVALID_PROGRAM = 9
};

/**
 * Optional caller-owned diagnostic. Set message and capacity before the call.
 * required includes the terminating null. On DP_INSUFFICIENT_CAPACITY,
 * required_bytes gives the minimum accessible span of the named input or
 * output in this domain. It is zero for a rejection from another domain.
 * DP_ABI_MISMATCH leaves the entire structure untouched.
 */
typedef struct DP_Error {
  char* message;
  uint64_t capacity;
  uint64_t required;
  uint64_t required_bytes;
} DP_Error;

enum DP_DeviceKind { DP_CPU = 0, DP_CUDA = 1 };

typedef struct DP_Device {
  int32_t kind;
  int32_t index;
} DP_Device;

/**
 * The CUDA handle is a borrowed cudaStream_t on the specified device.
 * A null handle selects its default stream. A null stream descriptor at
 * submission selects the session device's current stream. The caller orders
 * production of every input and previous use of every buffer before it.
 */
typedef struct DP_Stream {
  DP_Device device;
  void* handle;
} DP_Stream;

enum DP_DataType {
  DP_BOOL = 1,
  DP_INT32 = 2,
  DP_INT64 = 3,
  DP_FLOAT32 = 4,
  DP_FLOAT64 = 5
};

/**
 * Shapes and strides count elements. NULL strides denote contiguous row-major
 * storage. Zero strides are allowed for reads. accessible_bytes starts at data.
 */
typedef struct DP_Layout {
  DP_Device device;
  int32_t dtype;
  uint32_t rank;
  const int64_t* shape;
  const int64_t* strides;
  uint64_t accessible_bytes;
} DP_Layout;

typedef struct DP_View {
  const void* data;
  DP_Layout layout;
} DP_View;

typedef struct DP_Buffer {
  void* data;
  DP_Layout layout;
} DP_Buffer;

/**
 * A named condition uses its declared dtype and axes after the frame axis.
 * charge_spin accepts one shared pair or (F,2). Packed atomic conditions
 * use the same row boundaries as positions. The optional boolean masks
 * frame_present (F,) and row_present are mutually exclusive. Atomic inputs
 * accept row_present (F,S) or packed (C,). Required atomic conditions must
 * be present on every occupied slot.
 *
 * For density, supply grid as finite query positions in angstroms. Without
 * point_offsets use (P,3) shared across frames or (F,P,3). With point_offsets
 * use (Q,3) in frame order. Every frame requires at least one point. For
 * grid, row_present has shape (F,P), (P,) for one frame or packed (Q,).
 * All supplied grid presence flags must be true. The last type_map index
 * is reserved for queries and cannot occur in atom_types.
 *
 * When declared, first_atom_type is the type_map index at slot zero of
 * each original physical frame, before reordering or partitioning. Use zero
 * for a vacant first slot. Supply DP_INT64 (F,1) without masks on every
 * domain, including empty ones. For one frame (1,) is also accepted.
 * A complete frame in original order may omit it together with stable_ids.
 *
 * CUDA callers supply values and masks on the session device and guarantee
 * finite floating-point values on present, occupied rows. Index range
 * and required presence checks may synchronize with the host. Declared
 * defaults are resident on the device.
 */
typedef struct DP_Input {
  const char* name;
  DP_View values;
  const DP_View* frame_present;
  const DP_View* row_present;
} DP_Input;

/**
 * Equal-width frames require positions (F,S,3) in angstroms and atom_types
 * (S,) or (F,S) of type DP_INT32 or DP_INT64 in type_map order. Type -1
 * denotes padding in a complete frame. Its positions and atomic conditions
 * are ignored. Occupied positions must be finite. Positions and cell use
 * their respective input dtypes in the selected entry. A reciprocal sum
 * requires a DP_FLOAT64 cell even for DP_FLOAT32 positions.
 *
 * pbc has shape (F,3) with all flags matching the entry. Periodic entries
 * require cell (F,3,3), with lattice vectors as rows in angstroms. Use NULL
 * for open boundaries. For one frame, positions, pbc and cell also accept
 * (S,3), (3,) and (3,3). Periodic cells require finite, linearly independent
 * rows. With reciprocal-space terms, the absolute volume divided by the
 * product of the three vector lengths must exceed 1e-6.
 *
 * CPU DP_PADDED entries accept independent slot_offsets and point_offsets.
 * CPU DP_CANDIDATES and DP_SELECTED accept slot_offsets only. Each view
 * contains F+1 increasing DP_INT64 boundaries starting at zero. Repeated
 * boundaries are allowed only for slots of CPU DP_PADDED entries with
 * dynamic slot width that accept frames with zero real atoms.
 * slot_offsets ends at the number C of packed slots, with positions (C,3)
 * and atom_types (C,). point_offsets ends at the number Q of packed grid
 * points. Leave unused offsets NULL, including both for CUDA and DP_DOMAIN.
 *
 * CUDA entries take equal-width frames with host pbc flags and device
 * positions and types. The cell may also reside in contiguous pinned host
 * memory. Device producers guarantee finite occupied positions, nonsingular
 * cells and in-range types on occupied slots.
 */
typedef struct DP_Frames {
  const DP_View* positions;
  DP_View atom_types;
  DP_View pbc;
  const DP_View* cell;
  const DP_View* slot_offsets;
  const DP_View* point_offsets;
  const DP_Input* inputs;
  uint64_t input_count;
} DP_Frames;

/** Half-open interval of valid indices for one condition column. */
typedef struct DP_IndexRange {
  int64_t begin;
  int64_t end;
} DP_IndexRange;

/** Ordered names of the channels on a single logical axis. */
typedef struct DP_ChannelLabels {
  const char* const* names;
  uint64_t count;
} DP_ChannelLabels;

/** Logical axes of one frame. Equal-width batches prepend a frame axis.
 * For a single atom or point axis with corresponding offsets, omit the
 * frame axis and use the combined row count at that axis.
 * Fixed channel counts are decimal strings. A null unit means unspecified.
 * For fparam and aparam inputs, a non-null unit lists one nonempty unit
 * per column in order, separated by commas. "1" denotes dimensionless. */
typedef struct DP_Quantity {
  const char* name;
  const char* unit;
  int32_t dtype;
  uint32_t rank;
  const char* const* axes;
  /** Optional names of the model validity mask, reference column and
   * contributor mask for a frame reduction. */
  const char* validity;
  const char* reference;
  const char* contributors;
  /** Optional condition vectors have the width of the final axis.
   * Fixed values constrain the caller even when folded into the program. */
  const double* default_values;
  const double* fixed_values;
  /** One range per index column, NULL for continuous inputs. */
  const DP_IndexRange* index_ranges;
  /** Output ownership after any in-program exchanges. DP_OWNED_ROWS
   * covers a single atom or point axis. Ignore on inputs. */
  int32_t distribution;
  /** NULL when all axes are unnamed. Otherwise contains rank entries,
   * with zero names for unnamed axes. axes retains the decimal width. */
  const DP_ChannelLabels* channel_labels;
} DP_Quantity;

enum DP_Distribution {
  DP_WHOLE_FRAME = 0,
  DP_OWNED_ROWS = 1,
  DP_FRAME_SHARE = 2,
  DP_PARTIAL_ROWS = 3
};
enum DP_Boundary { DP_OPEN = 0, DP_PERIODIC = 1 };
enum DP_LayoutKind {
  DP_PADDED = 0,
  DP_CANDIDATES = 1,
  DP_DOMAIN = 2,
  DP_SELECTED = 3
};
enum DP_Exchange { DP_NO_EXCHANGE = 0, DP_ADD_TO_OWNERS = 1, DP_FRAME_SUM = 2 };

typedef struct DP_EntryInfo {
  const char* entry_id;
  int32_t device_kind;
  int32_t boundary;
  /** DP_LayoutKind determines the required neighbor and partition inputs. */
  int32_t layout;
  /** Fixed extents of each compiled call. Zero denotes a dynamic axis.
   * slot_count is the slot width, including any padding or copies. */
  int64_t frame_count;
  int64_t slot_count;
  int64_t edge_count;
  /** Lower bounds on compiled frame count and slot width. The slot width
   * includes padding and is independent of limits on real atom counts. */
  int64_t frame_min;
  int64_t slot_min;
  const DP_Quantity* inputs;
  uint64_t input_count;
  const DP_Quantity* outputs;
  uint64_t output_count;
  /** Per-output DP_Exchange for a domain entry, NULL for complete frames.
   * Every rank participates even if it does not request that output. */
  const int32_t* exchange;
  /** DP_SELECTED declares one mixed width or one width per type in
   * type_map order. The other layouts report zero and NULL. */
  uint64_t neighbor_slot_count;
  const int64_t* neighbor_slots;
} DP_EntryInfo;

typedef struct DP_ProgramInfo {
  const char* identity;
  /** NULL for an unnamed task. */
  const char* task;
  const char* const* type_map;
  uint64_t type_count;
  /** Interaction cutoff in angstroms. */
  double cutoff;
  const DP_EntryInfo* entries;
  uint64_t entry_count;
  /** NULL for a nonmagnetic model, otherwise "native" or "virtual".
   * Virtual models supply one signed displacement scale per type in
   * angstroms per Bohr magneton. External candidates must cover cutoff
   * plus twice the largest displacement of a magnetic site. */
  const char* spin_scheme;
  const double* virtual_scale;
  const char* const* citations;
  uint64_t citation_count;
} DP_ProgramInfo;

/** Each omitted buffer is managed by the result. Supplied buffers are
 * exclusive and must not overlap any live inputs or other output buffers. */
typedef struct DP_OutputRequest {
  const char* name;
  const DP_Buffer* values_buffer;
  const DP_Buffer* valid_buffer;
} DP_OutputRequest;

/**
 * Directed rows in original atom order. Pass NULL for DP_PADDED.
 * For C slots and E records, offsets (C+1,) starts at zero, is nondecreasing
 * and ends at E. Each occupied source (E,) is an absolute slot in the frame of
 * its center. image_shifts (E,3) adds integer multiples of the cell rows to
 * the stored source position. Use zero shifts for open frames. All arrays
 * use DP_INT64.
 *
 * DP_SELECTED takes complete frames with exactly W records per center,
 * where W is the sum of neighbor_slots. Preserve every column, including
 * holes (source -1 and zero shift). Vacant centers have only holes.
 * Occupied sources must address real atoms in the declared type segment
 * for per-type widths. The program applies exclusions and cutoff without
 * reordering or refilling slots. Pass NULL for stable_ids.
 *
 * DP_CANDIDATES and DP_DOMAIN require all potential contributors and
 * forbid holes. The program decides which candidates contribute.
 * For DP_DOMAIN only the O owned rows are centers. offsets has O+1 elements
 * and source addresses any of the P rows, including translated copies.
 *
 * CUDA neighbor arrays reside on the session device. Their producer must
 * guarantee offsets, frame membership, image shifts and, for DP_SELECTED,
 * column order, occupancy and type segments before submission.
 */
typedef struct DP_Neighbors {
  DP_View offsets;
  DP_View source;
  DP_View image_shifts;
  /** Stable int64 IDs for entries that rank ties, one ID per atom slot.
   * Each physical atom has a distinct ID within the frame. All its copies
   * use the same ID. A complete frame in original atom order may omit IDs
   * to use slot numbers. Domains require IDs for ranked entries. Pass NULL
   * when the entry does not declare stable_ids. */
  const DP_View* stable_ids;
} DP_Neighbors;

/**
 * A spatial domain of one physical frame. The first owned_count (O) rows
 * are owned. The remaining H rows are images or copies of owners. Provide
 * P = O + H positions and types in this order, without padding. Both O and
 * P may be zero. Atomic results have shape (1,O,...) after any return of
 * copy contributions. Ranks with no local requests pass output_count zero
 * and still participate.
 *
 * Before dp_submit, the host agrees on the group, program, entry, cell,
 * boundary and effective frame inputs (including fparam and charge_spin).
 * The host keeps types, spin and aparam consistent with the corresponding
 * owners and updates generation whenever ownership or routing changes.
 * Each rank validates its own views and requires a working agree callback.
 *
 * The context owns the group and route through production. Callbacks run
 * on the submitting thread and must not throw. They complete on return or
 * order their last access on the supplied stream. Packets reside on the
 * session device. CPU transfers receive a NULL stream. CUDA transfers receive
 * the actual production stream even when the caller omits its descriptor.
 * Row packets are contiguous matrices with shapes (O,D) and (H,D).
 * read_rows fills the copies in order.
 * add_to_owners adds the transpose to existing owner values, reversing any
 * relay stages. frame_sum writes the sum of equally shaped, contiguous
 * shares. Open domains with long-range interactions also use frame_sum
 * for DP_INT64 owner counts (size,) and floating-point source matrices
 * (N,D) in rank order, where N is the sum of the owner counts. Empty
 * domains participate in these reductions with zero contributions.
 *
 * Before transfers, agree returns a common DP_Status through group_status.
 * A failure takes precedence over DP_INSUFFICIENT_CAPACITY and then DP_OK.
 * The callback return code reports transport failures, which are terminal.
 */
typedef struct DP_Partition {
  int32_t rank;
  int32_t size;
  int64_t owned_count;
  uint64_t generation;
  void* context;
  DP_Status (*read_rows)(void* context,
                         const DP_View* owned,
                         DP_Buffer* copies,
                         const DP_Stream* stream);
  DP_Status (*add_to_owners)(void* context,
                             const DP_View* copies,
                             DP_Buffer* owned,
                             const DP_Stream* stream);
  DP_Status (*frame_sum)(void* context,
                         const DP_View* share,
                         DP_Buffer* whole,
                         const DP_Stream* stream);
  DP_Status (*agree)(void* context,
                     DP_Status local_status,
                     DP_Status* group_status);
} DP_Partition;

typedef struct DP_Call {
  DP_Frames frames;
  const DP_Neighbors* neighbors;
  const DP_Partition* partition;
  const DP_OutputRequest* outputs;
  uint64_t output_count;
  const DP_Stream* stream;
} DP_Call;

/**
 * All descriptors and managed data are borrowed until dp_release. A NULL
 * valid view denotes all rows valid. Atomic outputs without a model mask
 * use slot occupancy as their validity. The optional contributors view gives
 * the source slots of a frame reduction, independent of output validity.
 * Equal-width outputs keep the frame axis even for a single frame. Packed
 * values and validity masks follow the corresponding slot or point order.
 * row_map is NULL for outputs in caller order. Virials have force axis first.
 * Each supplied frame boundary array is copied into the result. All outputs
 * borrow the same immutable CPU DP_INT64 views, NULL for omitted offsets.
 */
typedef struct DP_OutputView {
  DP_Quantity definition;
  DP_View values;
  const DP_View* valid;
  const DP_View* row_map;
  const DP_View* contributors;
  int32_t distribution;
  const DP_View* slot_offsets;
  const DP_View* point_offsets;
} DP_OutputView;

/** Check the ABI and expected build before registering operators.
 * SDK consumers pass DP_BUILD_ID before creating their first session.
 * A standalone caller may pass NULL to accept any build of this ABI.
 * Opening and describing a program require no operator registration. */
DP_API DP_Status dp_initialize(uint32_t abi,
                               const char* expected_build,
                               DP_Error* error);

/** Pin a trusted deployment archive without instantiating its entries. */
DP_API DP_Status dp_open(uint32_t abi,
                         const char* path,
                         DP_Program** program,
                         DP_Error* error);

/** The information and its nested arrays remain valid until dp_close. */
DP_API DP_Status dp_describe(const DP_Program* program,
                             DP_ProgramInfo* info,
                             DP_Error* error);

/** Query a DP_CANDIDATES entry for a matching DP_DOMAIN calculation.
 * For one complete, unpadded frame, a host may use this entry with a
 * size-one partition to share the arithmetic of a distributed run.
 * Returns DP_OK and NULL when there is no preference. A non-NULL entry
 * is borrowed until dp_close. The query neither binds nor loads code. */
DP_API DP_Status dp_single_domain(const DP_Program* program,
                                  const char* candidate_id,
                                  const DP_EntryInfo** domain,
                                  DP_Error* error);

/** Bind exactly one declared entry. CPU has index zero. */
DP_API DP_Status dp_create_session(const DP_Program* program,
                                   const char* entry_id,
                                   DP_Device device,
                                   DP_Session** session,
                                   DP_Error* error);

/**
 * Serialize submissions to each session. Descriptors may be discarded on
 * return. Keep input arrays unmodified until production finishes. On failure
 * no result is returned. Rejected requests leave output buffers unchanged.
 * Keep pinned cells and device inputs alive until production completes.
 * CUDA outputs, including masks, reside on the session device.
 */
DP_API DP_Status dp_submit(DP_Session* session,
                           const DP_Call* call,
                           DP_Result** result,
                           DP_Error* error);

DP_API DP_Status dp_get_output(const DP_Result* result,
                               const char* name,
                               DP_OutputView* output,
                               DP_Error* error);

/** A NULL stream waits for production on the host. Otherwise enqueue the
 * dependency before the first read on a consumer stream of the same device. */
DP_API DP_Status dp_wait(const DP_Result* result,
                         const DP_Stream* consumer_stream,
                         DP_Error* error);

/** Release a non-NULL result once. An invalid stream leaves ownership
 * with the caller. A host release requires all external reads to be done.
 * For an asynchronous release, order all readers before last_reader_stream.
 * The caller retains ownership of supplied buffers through their final use.
 * After session destruction the release waits for the reader on the host. */
DP_API DP_Status dp_release(DP_Result* result,
                            const DP_Stream* last_reader_stream,
                            DP_Error* error);

/** Closing a session does not invalidate outstanding results. */
DP_API DP_Status dp_destroy_session(DP_Session* session, DP_Error* error);

/** Closing a program does not invalidate its sessions. */
DP_API DP_Status dp_close(DP_Program* program, DP_Error* error);

/**
 * Compare equally weighted members in common units, order and validity.
 * The caller returns ghost contributions and sums each frame's shares first.
 * Members are DP_FLOAT32 or DP_FLOAT64 views of one quantity:
 *   energy (F,) or virial (F,3,3), in eV, with atom_counts (F,) of type
 *   DP_INT64 counting each participating physical atom once;
 *   force or force_mag (N,3) or (F,S,3), in eV/angstrom or eV/Bohr magneton,
 *   with NULL atom_counts. Use the magnetic force before host field scaling.
 * valid is a common DP_BOOL mask over frames or force rows. NULL selects all.
 * relative_level is NULL for absolute deviations, otherwise it points to a
 * host scalar in eV/atom, eV/angstrom or eV/Bohr magneton, respectively.
 * The scale must be finite and positive. CUDA requires an explicit stream
 * on the device shared by all inputs, outputs and the error flag.
 */
typedef struct DP_Comparison {
  const char* quantity;
  const DP_View* members;
  uint64_t member_count;
  const DP_View* valid;
  const DP_View* atom_counts;
  const double* relative_level;
  const DP_Stream* stream;
} DP_Comparison;

/** Exclusive DP_FLOAT64 and DP_BOOL buffers with the shape of the mask. */
typedef struct DP_Destination {
  DP_Buffer values;
  DP_Buffer valid;
  /**
   * NULL for CPU. CUDA requires one device DP_INT32 element with shape (1,).
   * Initialize to zero on the comparison stream before the first call.
   * The same flag can accumulate errors across comparisons in one step.
   * Keep it separate from every input, mask and output array.
   */
  const DP_Buffer* error_flag;
} DP_Destination;

/**
 * Write the RMS distance from the ensemble mean. Frame totals are divided by
 * atom_counts before comparison. Zero counts invalidate the corresponding row.
 * Virials use the Frobenius norm over all nine entries. Relative deviations
 * divide by the norm of the mean plus relative_level and are dimensionless.
 * CPU calls complete synchronously with a NULL stream. CUDA calls enqueue
 * work on the supplied stream. Metadata and relative_level are borrowed
 * until return, arrays until stream completion. A negative atom count,
 * non-finite selected member or non-finite deviation sets error_flag to 1.
 * Check submission status, stream completion and the shared flag before
 * using any result in the group. Reject the entire group on any error.
 * Validity describes the physical domain only.
 */
DP_API DP_Status dp_deviation(uint32_t abi,
                              const DP_Comparison* comparison,
                              const DP_Destination* destination,
                              DP_Error* error);

#ifdef __cplusplus
}
#endif
