# Choose a storage format

Use a DeePMD NumPy (NPY) directory to inspect individual fields or a
DeePMD LMDB database for frame records of different sizes. Both formats
can be used directly. [Convert HDF5 datasets and other LMDB schemas](/skills/deepmd-data/references/conversion.md)
before selecting the data. In `training.training_data.systems` and
`training.validation_data.systems`, give a path or a list of paths relative
to the directory where you launch the command.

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

## Import calculations and raw text

Use [dpdata to import calculations](/skills/deepmd-data/references/arrays.md#import-calculations-with-dpdata) or convert raw arrays. Keep a separate record of the frames accepted from each source.

## LMDB

Run the DPA4.5 example from a fresh copy of `examples/`. It uses
separate databases for training and validation in `datasets/water/lmdb/`.

Follow the [LMDB water example](/examples/training/lmdb/README.md).

### Write frame records

Encode records using MessagePack. Store a metadata mapping at
`b"__metadata__"` with the number of committed frames in `nframes`. Include
`type_map` for the ordered element names. Store `len(atom_types)` for
each frame in `frame_nlocs`, including any `-1` padding. Use zero-based
frame keys encoded as bytes. The default
`frame_idx_fmt` is `"012d"`, so the first key is `b"000000000000"`.

If an existing database omits `type_map`, the [same element order rules](system.md#atom-types-and-boundaries)
apply as for NPY without `type_map.raw`. The number of entries in
`system_info.natoms`, when available, also bounds the stored indices.
Reading atom types requires an element table or this count.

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

For atomic labels with two spellings, store only one value and at most
one flag per frame. For example, a record with both `atom_dipole` and
`atomic_dipole` is ambiguous and the reader rejects it.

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

Use `energy`, `force` and `virial` for the record keys `energies`,
`forces` and `virials`. Omit `find_*` flags from the signatures. Pack the
metadata with `msgpack.packb(metadata, use_bin_type=True)`. Each entry in
`frame_ids` is a zero-based unsigned signature index in little-endian
order. Use the smallest width of 1, 2, 4 or 8 bytes that can represent
`len(signatures) - 1`, even if some signatures are unused. For a single
signature, `frame_ids` is optional. For zero frames, use empty signatures
and an empty byte string.

The index can change how frames are grouped into training batches and
the number of updates per epoch. A read-only filter can keep the original
keys and index.

### Merge training databases for storage

[Merge complete databases](/skills/deepmd-data/references/lmdb.md#merge-training-databases-for-storage) into a fresh destination. Check the frame counts and compare representative records with the original sources.

The merger checks geometry, array encoding and the numeric types of
energy, force and virial labels. Check task-specific label shapes with
the target model. When filtering records yourself, rebuild `nframes`,
`frame_nlocs` and any `frame_system_ids` in output order for
[per-system sampling](../train/sampling.md#control-how-often-a-system-contributes).
Rebuild or omit `label_availability`.
