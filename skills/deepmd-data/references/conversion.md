# Convert HDF5 systems and external LMDB records

Training and testing read DeePMD NPY systems and DeePMD LMDB databases
directly. Use this guide for DeePMD arrays stored in HDF5 or records
written with a different LMDB schema. Run each example in the DeePMD-kit
environment beside the source data. Keep the sources unchanged and
choose fresh output paths. Only use the outputs after all checks pass.

For raw calculations and trajectories, use dpdata instead.

```sh
dp skills read deepmd-data references/arrays.md
```

## Copy a system from an HDF5 group

Choose the group that contains `type.raw` and `set.*`. Here the training
system is at the root of `train.h5` and the validation system is under
`/validation/water` in `sets.h5`. Edit the list to match your files,
groups and partitions. List each system separately, even when several
share a file. The example creates `converted/` and writes one NPY
directory per group.

```sh
python - <<'PY'
from pathlib import Path

import h5py
import numpy as np

systems = [
    ("train.h5", "/", "train"),
    ("sets.h5", "/validation/water", "valid"),
]
root = Path("converted")
root.mkdir()
for filename, group, name in systems:
    with h5py.File(filename, "r") as handle:
        system = handle[group]
        out = root / name
        out.mkdir()
        types = np.atleast_1d(system["type.raw"][()])
        np.savetxt(out / "type.raw", types, fmt="%s")
        if "type_map.raw" in system:
            names = np.atleast_1d(system["type_map.raw"].asstr()[()])
            np.savetxt(out / "type_map.raw", names, fmt="%s")
        if "nopbc" in system:
            (out / "nopbc").touch()
        sets = sorted(key for key in system if key.startswith("set."))
        if not sets:
            raise ValueError(f"No sets in {filename}#{group}")
        for key in sets:
            block = system[key]
            target = out / key
            target.mkdir()
            for field in block:
                if Path(field).name != field or not field.endswith(".npy") or field.startswith("find_"):
                    raise ValueError(f"Check the encoding of {block.name}/{field}")
                values = block[field][()]
                np.save(target / field, values, allow_pickle=False)
                np.testing.assert_array_equal(np.load(target / field), values, strict=True)
            print(filename, block.name, target, block["coord.npy"].shape)
PY
```

Each line pairs the original set with its copy and the coordinate shape.
Keep the full element list in its original order, including unused names.
Without a type map, confirm the original numbering against the model.
In mixed systems `type.raw` gives the slot count. Check the actual indices
in every `real_atom_types.npy`, including the positions of `-1` vacancies.
Preserve the same slot order in all atomic arrays.

An absent `force.npy` leaves the entire set without force observations.
A stored zero force counts. If the producer used per-frame flags, split
the frames into consecutive sets with the same available labels and
omit the missing arrays, or write DeePMD LMDB records. NPY readers do
not use `find_force.npy` as a mask.

Replace file and group paths in your training JSON with the new directories.
For this example, put the following entries inside `training`.

```json
{
  "training_data": {
    "systems": [
      "converted/train"
    ],
    "batch_size": 1
  },
  "validation_data": {
    "systems": [
      "converted/valid"
    ],
    "batch_size": 1
  }
}
```

Use the corresponding directory in commands and system lists. Launch
`dp train` and `dp test` from the directory containing `converted/`.
Selecting the parent directory would mix the two partitions. Keep
`training.stat_file` caches and `dp embed` feature files separate.
Both can use HDF5 and neither is a source of training frames.

## Decode an external LMDB database

LMDB specifies how to retrieve bytes. The producer defines the key order,
record encoding, field names and units. Read the producer's specification
before converting. Use a separate output database for each partition and
boundary condition.

For example, consider a read-only snapshot `external.lmdb/` of isolated
molecules with JSON values. Its `index` key stores `type_map` and an ordered
`frames` list of `[key, system_id]` pairs. Each frame stores `types`
(zero-based indices with `-1` for empty slots), `xyz` in Å and optionally
`energy` in eV, `forces` in eV/Å and `charge_spin` as one charge and
multiplicity pair. Missing labels are absent or null. Adapt the decoder
to your actual format. This example writes `converted.lmdb/`.

```sh
python - <<'PY'
import json
from pathlib import Path

import lmdb
import msgpack
import numpy as np

out = Path("converted.lmdb")
out.mkdir()
with (
    lmdb.open("external.lmdb", readonly=True, lock=False) as source,
    source.begin() as src,
    lmdb.open(str(out), map_size=1 << 30) as dest,
    dest.begin(write=True) as dst,
):
    index = json.loads(src.get(b"index"))
    frames = index["frames"]
    meta = {"type_map": index["type_map"], "nframes": len(frames),
            "frame_nlocs": [], "frame_system_ids": []}
    for i, (key, system_id) in enumerate(frames):
        row = json.loads(src.get(key.encode()))
        n = len(row["types"])
        arrays = {"atom_types": np.asarray(row["types"]),
                  "coords": np.asarray(row["xyz"]).reshape(n, 3)}
        if row.get("forces") is not None:
            arrays["forces"] = np.asarray(row["forces"]).reshape(n, 3)
        if row.get("charge_spin") is not None:
            arrays["charge_spin"] = np.asarray(row["charge_spin"]).reshape(2)
        record = {k: {"type": a.dtype.str, "shape": a.shape, "data": a.tobytes()}
                  for k, a in arrays.items()}
        if row.get("energy") is not None:
            record["energies"] = row["energy"]
        dst.put(f"{i:012d}".encode(), msgpack.packb(record, use_bin_type=True))
        meta["frame_nlocs"].append(n)
        meta["frame_system_ids"].append(system_id)
    dst.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
print(out, len(frames), "frames")
PY
```

The new numeric keys follow the original index. Keep that index to look
up the original key of each frame. Increase `map_size` for larger outputs.
For periodic systems, also encode each frame's cell vectors as rows of
`cells` in Å and carry over any virials in eV. If the source has no system
IDs, omit `frame_system_ids`. DeePMD treats that database as one sampling
system. Merging cannot recover missing system assignments.

Point `systems` at `converted.lmdb`. Check the stored `atom_types` against
each frame's real indices, including padding, and verify that `charge_spin`
contains just that frame's pair. For details on the record format, run

```sh
dp skills read deepmd-data references/lmdb.md
```

## Check each partition

Compare the source and destination frame counts, frame and atom order,
boundary conditions, units, input widths and observed labels. Match each
energy, force and other label to its original geometry and state. Include
a frame with a missing label and one with a measured zero when available.

For a converted NPY system with `type_map.raw`, check the geometry
using the complete source table. Omit `-t` to count neighbors in
the order stored in that file.

```sh
dp neighbor-stat -s converted/train -r 3
```

Substitute your system path and cutoff in Å. For a source table
`O Si H Ca` with only O and H present, the second and fourth counts
should be zero. Keep all four names in the file. If the source has
no type map, supply the names after `-t` in the original index order.

Compare the minimum separation and maximum neighbor counts with the
original structures. Geometry alone cannot verify labels. Without
the original records you cannot rule out lost frames or columns.
