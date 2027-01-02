# Call a deployed model from C or C++

Start in the writable `water/` copy from `dp skills example water`.
Follow `quickstart/README.md` to train a DPA4C Nano model and freeze
`model.pt2` for the CPU. Install the SDK following
`dp skills read deepmd-install references/source.md`. Set `SDK` to its
absolute prefix and use `dp skills read deepmd-install references/native.md`
to make matching LibTorch libraries available.

## Build and run the examples

Open `deployment/native/README.md` in the example for the build commands
and a Python comparison. The clients need CMake 3.25.2 or newer and a
C99 compiler. A C++17 compiler enables the two C++ clients. All three
link to `DeePMD::c` from `find_package(DeePMD CONFIG REQUIRED)`. Build
in a new directory after changing SDKs. ABI 11 adds neighbor widths to `DP_EntryInfo`.
Recompile all clients and plugins against the matching headers.

| Client              | Header              | Input layout                                             |
| ------------------- | ------------------- | -------------------------------------------------------- |
| `infer_water_c`     | `deepmd/c_api.h`    | Whole frame, with neighbors built by the program         |
| `infer_water_hpp`   | `deepmd/deepmd.hpp` | Same calculation with C++ objects managing the C handles |
| `infer_water_nlist` | `deepmd/deepmd.hpp` | Positions and candidate neighbors supplied by the caller |

Check `dp show model.pt2 deployment` for a periodic CPU entry accepting
double-precision coordinates and a cell. It must provide energy, force
and virial together. The first two clients use the `padded` layout.
The third requires a `candidates` entry. Check that both entries are
present in the same program before comparing all three clients.

Each client evaluates the H–O–H molecule from `deployment/native/water.h`
in a periodic 10 Å cube. For model type order O, H, its indices are
`1, 0, 1`. Compare the total energy in eV, all nine Cartesian force
components in eV/Å and all nine virial components in eV with the Python
prediction for this molecule. The two training frames each contain 192
atoms and have different total energies.

## Model runtime

Use one installation of `libdeepmd` in the process. On Linux check
`ldd native-build/infer_water_c` for the SDK library and its dependencies.
The SDK must match the library loaded at runtime, including its build
identity. A Python process using the same runtime must load that build.
Check the model's task, element order, units, device and declared inputs
before submitting a frame.

For a CUDA comparison with Python deployment, configure the SDK host
process to use `highest` float32 matrix multiplication precision in
LibTorch and disable CUDA autocast on the calling thread. External BLAS
calls can depend on the host setting.

In C, check the `DP_Status` after each call. Only use results from
successful calls. Supply a writable message buffer and its capacity in
`DP_Error` for diagnostics. Handle `DP_ABI_MISMATCH` using the status
itself because the library leaves the error structure untouched.
The C++ wrapper reports failures as `deepmd::Error`.

1. Call `dp_initialize` with `DP_ABI_VERSION` and `DP_BUILD_ID`. Open
   the program with `dp_open`. The information returned by `dp_describe`,
   including its entry list, is valid until `dp_close`.
1. Choose an entry that supports the input layout and all requested
   outputs. Use its `entry_id` and a concrete device to create a
   `DP_Session` with `dp_create_session`. CPU uses index zero. Reuse
   the session for compatible calls and serialize submissions to it.
1. Provide `DP_Frames`, the output names and optional buffers in a
   `DP_Call`. For equal-width inputs, positions have shape `(F, S, 3)`
   in Å and element indices have shape `(S,)` or `(F, S)`. Here F counts
   frames and S counts atom slots. Give three periodicity flags per
   frame. Periodic cells have shape `(F, 3, 3)` in Å, with cell vectors
   as rows. Use named `DP_Input` entries for additional conditions.
1. Call `dp_submit` to obtain a `DP_Result`. Keep input arrays unchanged
   until production finishes. For a host read, wait with
   `dp_wait(result, NULL, &error)`. In C++, `Session::evaluate` submits
   and waits. `Session::submit` returns a result that still needs a wait.
1. Call `dp_get_output` by name. Check the unit, data type, shape and
   row order of each `DP_OutputView` before reading. A null `valid`
   view means every row is valid. Otherwise, use only the valid rows.
   A zero value can be valid. A virial has its force axis first, in
   row-major order `xx xy xz yx yy yz zx zy zz`.
1. After the final host read, call `dp_release(result, NULL, &error)`
   once. The output views and managed values then expire. Close the
   session with `dp_destroy_session` and the program with `dp_close`.
   Closing a session leaves its outstanding results valid. Closing a
   program leaves its sessions valid.

## Pack atom slots and query points

For each compiled call, `slot_count` gives the fixed width or zero for
a dynamic width. `slot_min` gives its lower bound. Both count slots,
including padding. The deployment's `min_frame_size` and `max_frame_size`
constrain the number of real atoms per frame. A type of `-1` marks a
vacant slot in a complete frame.

For density, choose a `DP_PADDED` entry declaring `grid`. Pass Cartesian
positions in Å as the named `grid` input in `DP_Frames.inputs`. Use the
declared dtype and finite coordinates for every point. Each frame requires
at least one point. Query points never supply neighboring atoms. Reserve
the final type index for queries and exclude it from `atom_types`. With no
`point_offsets`, provide a shared grid of shape `(P, 3)` or a separate
grid per frame of shape `(F, P, 3)`. Both give density and validity of
shape `(F, P)`, even when the atom slots are packed.

For CPU `DP_PADDED` entries, pack either row axis independently or both.
Supply each boundary array as a CPU `DP_INT64` view of length F + 1
starting at zero and ending at the corresponding total row count.
Leave unused offset pointers null.

- With `slot_offsets`, concatenate positions, types and atomic conditions
  in frame order. Use increasing offsets. Adjacent offsets may coincide
  for a dynamic slot width when the entry accepts zero real atoms.
- With `point_offsets`, concatenate the grids in frame order. Use strictly
  increasing offsets. Point values and validity follow these same rows.

For example, `slot_offsets = [0, 2, 5]` and `point_offsets = [0, 1, 5]`
describe two frames. The second has three slots and four points. Read
its density and validity at indices 1 through 4 of the five packed rows.
CPU `DP_CANDIDATES` and `DP_SELECTED` entries accept only strictly increasing
slot offsets and require null point offsets.
CUDA and single-frame `DP_DOMAIN` entries require both pointers to be null.

Each `DP_OutputView` borrows the result's immutable copies of both supplied
offset arrays. An omitted offset stays null. After production, you can
rewrite the input offsets for the next submission and still read the
original boundaries until `dp_release`. The separate `row_map` is null
for rows in caller order.

## Supply an external neighbor list

Use `DP_CANDIDATES` when the model should select neighbors.
Provide every candidate required by the entry, including periodic
images. Candidate rows cannot contain holes. The example supplies two
neighbors per center with offsets `[0, 2, 4, 6]`, six source indices
and six zero image shifts. This list covers the example geometry for
cutoffs up to 6 Å. A different cell, atom order, position or cutoff
requires checking coverage again.

For `DP_Neighbors`, provide `DP_INT64` arrays. For C slots and E
records, `offsets` has length C + 1, starts at zero and ends at E.
Each occupied `source` is an absolute index into the flattened slot
array and must belong to the center's frame. For two frames of three slots each,
the second frame can reference only indices 3 through 5. The
`image_shifts` array has shape `(E, 3)`. Each row gives integer
multipliers for the three cell vectors, added to the source position.
Open frames use zero shifts. For packed inputs, `slot_offsets` gives
the frame boundaries in the slot array. Keep these arrays alive through
the wait.

For an entry declaring `first_atom_type`, preserve the model type
index at slot zero of the original frame before reordering or domain
partitioning. Use zero for a vacant first slot. Pass `DP_INT64` values
with shape `(F, 1)` and no presence masks to every domain, including
empty domains. For one frame `(1,)` is also valid. An intact frame
in original order may omit the input together with `stable_ids`.

### Preserve selected columns

Choose `DP_SELECTED` only if the host has already assigned every column
for a complete frame using the model's selection rules. Read
`neighbor_slot_count` widths from `DP_EntryInfo.neighbor_slots`. One
width covers all types together. Multiple widths specify consecutive
segments in model type order. For widths `[2, 1]`, only type 0 can occupy
columns 0 and 1 and only type 1 can occupy column 2.

Let W be the sum of the widths. Supply `offsets[i] = i * W` for
i from 0 through C, including rows for vacant centers. Each empty column
takes one record with source `-1` and shift `[0, 0, 0]`. A vacant center
requires an all-empty row. Occupied columns must reference real atoms.
Omit `stable_ids`. On CUDA the producer must ensure these conditions,
frame membership and valid shifts before submission.

The model reconstructs each image from positions and cell and applies
cutoffs and exclusions in place. It never sorts the supplied row or
refills empty columns. Moving a source from `[-1, j]` to `[j, -1]` can
change the result when column statistics differ. For a bounded
hybrid with a shared mixed row, supply the whole parent row. Components
still apply their own prefixes or type quotas to that row.
Use the Python example below to check the same columns against a package.

### Freeze and call selected rows from Python

Use a fresh destination and a single-species SE-A energy
checkpoint `se-a.pt` with no named tasks, `sel = [2]`, a cutoff above
1 Å and open boundary support. This example deliberately leaves column
zero empty to check the handoff. For production, supply the actual
model selection.

```python
import torch
from deepmd import deploy, execution, infer
from deepmd.atomistic.frames import AtomicFrames

target = execution.Target(torch.device("cpu"), layout="selected")
request = execution.Request(outputs=("energy", "force"))
artifact = deploy.freeze("se-a.pt", "slots.pt2", entries=((request, target),))

rows = {
    "offsets": torch.tensor([0, 2, 4]),
    "source": torch.tensor([-1, 1, -1, 0]),
    "image_shifts": torch.zeros((4, 3), dtype=torch.int64),
}
with infer.open_session(artifact.path, device="cpu") as session:
    prepared = session.prepare(outputs=request.outputs, target=target)
    dtype, _ = prepared.geometry_dtypes(False)
    positions = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=dtype)
    frames = AtomicFrames(positions, torch.tensor([0, 0]))
    with deploy.load(artifact.path, request=request, target=target) as evaluate:
        assert evaluate.entry(False).neighbor_slots == (2,)
        direct = evaluate(frames, **rows)
    result = prepared(frames, **rows)
    for name in request.outputs:
        torch.testing.assert_close(result[name], direct[name])
```

This compares two clients of the same entry. For a physical check,
compare against the source model with identical columns and shifts.
A fresh search can place the neighbor in a different column.

Default freezing omits `selected`. Include each additional layout
explicitly in `entries` when clients need multiple layouts in one file.
A selected entry requires a bounded physical row with a declared width.
Full neighborhoods, virtual sites, query grids and domain partitions
cannot use it. Python tensor calls take equal-width complete frames.

## Evaluate a spatial domain

Use `DP_DOMAIN` with `DP_Call.partition` and `DP_Call.neighbors` for one
physical frame. In Python, select `layout="domain"` in
`deepmd.execution.Target` and pass `partition`, `offsets`, `source` and
`image_shifts` to the prepared session or loaded evaluator. The host
coordinates the ranks in both interfaces.

For one complete frame with no padding, a native client can query
`dp_single_domain` or C++ `Program::single_domain` with a `DP_CANDIDATES`
entry ID. If the program offers a matching domain entry for consistent
arithmetic across rank counts, the query returns its description, valid
until the program closes. Bind that ID explicitly and provide a size-one
partition with all rows owned and no copies. A null result on success
means there is no preference. Keep the candidates entry for batches or
vacant slots. The query never changes an existing session.

### Prepare the group and rows

Before any rank submits, confirm that all ranks are ready and agree on
group membership and rank order, program, entry, type map, actual cell
vectors, periodicity along each axis and frame conditions after applying
defaults. Compare both widths and values, including `fparam` and
`charge_spin` (charge and multiplicity) when present. Two different
charges can each pass local validation. The host must reject that frame
across the group before evaluation.

Pack O owned atoms first, then H copies, without padding. Set
`DP_Partition.owned_count` to O. Supply O + 1 offsets for owned centers
only. Sources may index any of the O + H rows. Include all candidates
without holes and apply only the image shift still needed after any
translation of a copy. For ranked neighbors, supply distinct `stable_ids`
for distinct atoms and repeat each owner's ID on all its copies.

Refresh positions, types, spins and atomic parameters by atom identity.
Rebuild the row mapping whenever ownership or routing changes, even if
counts and buffer addresses stay fixed. Advance `generation` for native
calls on each such change. Keep the group and route alive through
production. Every rank joins the same exchange sequence, including relays
and empty domains. With zero owners pass offsets `[0]`. With no local
output requests in C pass `output_count = 0`.

### Implement the transfers

In C, supply these callbacks in `DP_Partition`. In Python, implement
the corresponding methods of `deepmd.execution.exchange.rows.Partition`.
Use contiguous C packets. Preserve the packet dtype and device.

- `read_rows` gathers owner features into copy order, including repeated
  images. For D channels the input is `(O, D)` and the copies are `(H, D)`.
- `add_to_owners` reverses the relay stages and sums all contributions
  for each owner. C adds into the existing owner buffer. Python returns
  fresh increments and the runtime adds them to the local values.
- `frame_sum` sums equally shaped shares and delivers the total to every
  rank. For open long-range interactions, C also uses this operation for
  integer owner counts and floating-point source rows in rank order.
  Python tensor entries requiring remote sources use a `remote` route
  to read all other ranks' owned rows and return their contributions.

Check `evaluate.entry(frames.pbc).requires_native` for a loaded domain
entry. Native Python calls require `NativePartition`, which extends
`Partition` with group-relative `rank`, `size`, `generation` and
`agree(local_status)`. Supply a working agreement method on every rank
before calling. If Python input validation fails during native preparation,
the binding uses this method to join the first vote with an error.

For native calls, `agree` combines local statuses before transfers.
Return the same decision on every rank, giving failures priority over
`DP_INSUFFICIENT_CAPACITY` and then `DP_OK`. In C, write this decision
to `group_status` and return `DP_OK` for successful communication.
In Python, return the group status directly. Coordinate any resize and
retry across the group. A transport failure is terminal.

C callbacks run on the submitting thread and must never throw. Finish
access to borrowed packets before returning or order the last access on
the production stream. C receives a null stream on CPU and the actual
production stream on CUDA. Python native callbacks use the current
PyTorch stream on CUDA. Join work from any auxiliary streams before
the runtime uses the returned values.

### Apply results once

The runtime returns copy contributions to owners and performs the
reductions declared by the entry. In C, check `DP_OutputView.distribution`.
Apply `DP_OWNED_ROWS` in owner order, count a replicated `DP_WHOLE_FRAME`
once and sum `DP_FRAME_SHARE` across ranks once. Stage forces until every
rank accepts the results and all required communication has completed.
On rejection, leave host forces untouched. Stop if a host write may
have completed only in part.

## Reuse buffers

The result manages storage for omitted output buffers. Give each
caller-supplied buffer exclusive writable storage for the duration of
the call and all reads. Shapes and strides count elements, while
`accessible_bytes` counts bytes from the supplied data pointer. A null
stride pointer means contiguous row-major data. A view returned by
`dp_get_output` borrows its storage and introduces no wait or copy.
To retain values after release, copy them first or use your own buffers.

If `dp_submit` rejects an input or buffer, it returns no result and leaves
the supplied buffers unchanged. An invalid output shape, type or storage
overlap takes precedence over a short output buffer. For
`DP_INSUFFICIENT_CAPACITY`, `DP_Error.required_bytes` gives the required
span of the first short array on this rank, or zero if only another rank
reported a shortage. Restore missing input data before resubmitting.
For a short output, resize the buffer or omit it to use SDK storage.
Keep buffers of any result you still need separate from the next call.

For an entry supporting device streams, supply the producer stream
with the call. Serialize submissions on the host. Even when you switch
producer streams within a session, the next production waits on the
device for the preceding production to finish. Call `dp_wait` on each
consumer stream before reading. Join all readers on the last reader stream
before passing that stream to `dp_release`. A host release requires
all readers to have finished.

`dp_destroy_session` waits for production and for readers registered
through `dp_release`. If you release an outstanding result with a reader
stream after destroying the session, `dp_release` waits on the host for
that stream to finish.

## Dipoles and polarizabilities

Inspect the program's output definitions for the supported tensor names,
axes, units and valid sites. A dipole has three Cartesian components.
A polarizability has a 3 × 3 matrix. Verify both the source label units
and the origin convention before comparing tensors. A missing unit
requires an explicit convention from the model or data provider.
For site contributions, compare only corresponding valid sites, in
the input atom order. For a frame total, verify which sites contribute
before summing site predictions.
