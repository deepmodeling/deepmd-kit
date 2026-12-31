# Choose a storage format

Use a NumPy directory to inspect individual fields, an HDF5 group to
keep several systems in one file, or an LMDB database for frame records
of different sizes. In `training.training_data.systems` and
`training.validation_data.systems`, use a path or a list of paths relative
to the directory where you launch `dp train`.

## NumPy

The [VASP conversion](dpdata.md) produces this periodic system.

```text
converted/water/
├── type.raw
├── type_map.raw
└── set.000/
    ├── box.npy
    ├── coord.npy
    ├── energy.npy
    ├── force.npy
    └── virial.npy
```

Point `systems` at `converted/water`. The root contains the shared type
information and boundary marker, if any. Each `set.*` directory contains
a block of frames in [NumPy binary files](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html).
For the six-atom frame above, `coord.npy` and `force.npy` each have shape
`(1, 18)`. Check the [array conventions](system.md) before adding
`set.001` or further fields.

## HDF5

Use the same names as for NumPy. Each system is an HDF5 group, each set
a subgroup, and each file a dataset. Use `#` to join the filename to an
absolute group path. The following training-data entry selects the
`/H2O` group from the [converted file](dpdata.md).

```json
{
  "systems": [
    "converted/water.hdf5#/H2O"
  ],
  "batch_size": 1
}
```

The atom types are in `/H2O/type.raw` and the forces in
`/H2O/set.000/force.npy`. Providing the file path alone lets DeePMD-kit
find the systems in the file. Select groups explicitly when the same file
also contains validation data.

## Raw text

Convert raw text before training. Keep the system files `type.raw`,
`type_map.raw` and, for isolated systems, `nopbc` at the root. Put one
line per frame in each field file, for example `coord.raw`, `box.raw`,
`energy.raw`, `force.raw` and `virial.raw`. Use the same order, frame count
and units in every field. Each line of `force.raw` has three entries per
atom, so two atoms have six entries.

With [dpdata](dpdata.md) installed, run this from the parent of a labeled
`raw_system` directory. Choose an unused output path.

```python
import dpdata

system = dpdata.LabeledSystem("raw_system", fmt="deepmd/raw")
system.to("deepmd/npy", "npy_system", set_size=2000)
```

Use `npy_system` as the system path. Each set holds at most 2,000 frames.

## LMDB

Run the DPA4.5 example from `examples/` in a fresh source checkout.
Its training and validation entries point at separate databases in
`datasets/water/lmdb/`. The validation database contains the first 20
frames of `datasets/water/train/2`. If you trained on that NumPy system,
use `datasets/water/validation` for an independent check.

For the LMDB example, evaluate all 20 validation frames after training.

```{include} ../../examples/training/lmdb/README.md
---
start-after: <!-- lmdb -->
end-before: <!-- /lmdb -->
---
```

### Write frame records

Encode records using MessagePack. Store a metadata mapping at
`b"__metadata__"` with the number of committed frames in `nframes`. Include
`type_map` for the ordered element names. Store `len(atom_types)` for
each frame in `frame_nlocs`, including any `-1` padding. Use zero-based
frame keys encoded as bytes. The default
`frame_idx_fmt` is `"012d"`, so the first key is `b"000000000000"`.

For each frame, store `atom_types` with shape `(N,)`, `coords` with shape
`(N, 3)` and, for periodic systems, `cells` with shape `(3, 3)`. Omit
`cells` for isolated frames. Use separate LMDB directories for periodic
and isolated systems.

The water example includes a scalar `energies` and an `(N, 3)` array of `forces`.
For each numeric array `a`, store `a.dtype.str` as `type` to preserve byte
order, `list(a.shape)` as `shape` and `a.tobytes(order="C")` as `data`.
Use the same [units](system.md#inputs-and-labels) as in NumPy files.

### Record missing labels

An optional label is available when its data are present and its
`find_*` flag, if supplied, is true. Omit an unavailable force label or
set `find_force` to 0, even when the array is named `forces`. A stored
zero without this flag counts as a measured force. Omit `label_availability`
from the metadata to let the reader check each frame.

Set `frame_mask` to `false` to exclude a frame from normalization,
output bias fitting, supervised losses and error metrics. The mask
defaults to `true`. Masked frames still participate in neighbor searches
and require all mandatory inputs and labels.

To index available labels, use distinct lists of canonical field names.
For example, this value of `label_availability` describes three frames
with energy on all three and force only on the first and third.

```python
metadata["label_availability"] = {
    "version": 1,
    "signatures": [["energy", "force"], ["energy"]],
    "frame_ids": bytes([0, 1, 0]),
}
```

Use `force` for `forces` and exclude the flags themselves. Pack the
metadata with `msgpack.packb(metadata, use_bin_type=True)`. Each entry in
`frame_ids` is a zero-based unsigned signature index in little-endian
order. Use the smallest width of 1, 2, 4 or 8 bytes that can represent
`len(signatures) - 1`, even if some signatures are unused. For a single
signature, `frame_ids` is optional. For zero frames, use empty signatures
and an empty byte string.

The index can change how frames are grouped into training batches and
the number of updates per epoch. A read-only filter can keep the original
keys and index.

### Filter or merge records

Merge only sources with matching element names, type order and boundary
conditions. Frames with missing or all-zero cells are nonperiodic.
A partially readable source can skip a missing frame key with a warning.
A malformed frame aborts the merge.

When writing a filtered or merged database, number the frames consecutively
from zero. Rebuild `nframes`, `frame_nlocs` and any `frame_system_ids` in
output order. Give each source system a distinct ID for
[per-system sampling](../train/training-advanced.md#control-how-often-a-system-contributes).
Rebuild or omit `label_availability`.
