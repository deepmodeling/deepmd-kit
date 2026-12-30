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
`datasets/water/lmdb/`. Evaluate all 20 validation frames after training.

```sh
dp train training/lmdb/input.json -o lmdb.out.json
dp test -m lmdb/model.ckpt-2.pt -s datasets/water/lmdb/validation.lmdb -n 0
```

### Write frame records

Encode records using MessagePack. Store a metadata mapping at
`b"__metadata__"` with the number of committed frames in `nframes`. Include
`type_map` for the element names and `frame_nlocs` for the atom count of
each frame. Use zero-based frame keys encoded as bytes. The default
`frame_idx_fmt` is `"012d"`, so the first key is `b"000000000000"`.

For each frame, store `atom_types` with shape `(N,)`, `coords` with shape
`(N, 3)` and, for periodic systems, `cells` with shape `(3, 3)`. The water
example includes a scalar `energies` and an `(N, 3)` array of `forces`.
Each array is a mapping with `type` (the NumPy dtype name), `shape`
(the list of dimensions) and `data` (the raw bytes in C order).
Use the same [units](system.md#inputs-and-labels) as in NumPy files.

### Record missing labels

An optional label is available when its data are present and its
`find_*` flag, if supplied, is true. A missing force and a measured zero
force must remain distinguishable. You can omit `label_availability`
from the metadata and let the reader check each frame.

To index available labels, use distinct lists of canonical field names.
For example, this value of `label_availability` describes three frames
with energy on all three and force only on the first and third.

```python
label_availability = {
    "version": 1,
    "signatures": [["energy", "force"], ["energy"]],
    "frame_ids": bytes([0, 1, 0]),
}
```

Use `force` for `forces` and exclude the flags themselves. Pack the
metadata with `msgpack.packb(metadata, use_bin_type=True)`. Each entry in
`frame_ids` is a zero-based unsigned signature index in little-endian
order. Use the smallest width of 1, 2, 4 or 8 bytes that can represent
the largest index. For a single signature, `frame_ids` is optional.
For zero frames, use empty signatures and an empty byte string.

Keep the index consistent with committed records. When filtering, retain
the original frame indices or rebuild the index. When merging databases,
rebuild it or omit it.
