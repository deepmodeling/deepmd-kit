# Write and verify an LMDB dataset

Use one LMDB directory per data split and boundary condition. Each record describes a single frame, so records can have different numbers of atoms. Point `systems` at the directory containing `data.mdb`. Keep the type names and units consistent with your NPY systems. For other record formats, see `dp skills read deepmd-data references/conversion.md`.

## Record layout

Store a MessagePack mapping at key `b"__metadata__"`. Include `nframes`, the ordered `type_map` and `frame_nlocs`, the length of each record's `atom_types` array, including any `-1` padding. Use contiguous frame keys starting at `b"000000000000"`. The default `frame_idx_fmt` is `"012d"`. Commit exactly the number of records the metadata advertises.

Each record is a MessagePack mapping. Store arrays as a mapping of `type` (NumPy dtype string), `shape` (dimensions) and `data` (bytes in C order). For `N` atom slots use these fields.

| Field         | Shape    | Quantity                                                                    |
| ------------- | -------- | --------------------------------------------------------------------------- |
| `atom_types`  | `(N,)`   | Zero-based indices into the database type map                               |
| `coords`      | `(N, 3)` | Cartesian positions in Å                                                    |
| `cells`       | `(3, 3)` | Periodic cell vectors in Å, one vector per row. Omit for isolated molecules |
| `charge_spin` | `(2,)`   | Total charge in e and spin multiplicity for a conditioned model             |
| `energies`    | scalar   | Total energy in eV                                                          |
| `forces`      | `(N, 3)` | Forces in eV/Å                                                              |
| `virials`     | `(3, 3)` | Total virial in eV                                                          |

Use the same atom order for all per-atom fields. For isolated molecules the absence of `cells` specifies the boundary. The `nopbc` file belongs to the NPY system. Do not put periodic and isolated frames in one database, since a database has one boundary condition.

## Convert isolated NPY systems

This example converts one set of fixed atom types per split. Start with `molecules/train` and `molecules/test` in the working directory. Each system needs `type.raw`, `type_map.raw`, `nopbc` and one `set.000` containing `coord.npy`, `energy.npy`, `force.npy` and `charge_spin.npy`. The data preparation block in `dp skills read deepmd-data references/molecules.md` creates two such systems under `water/`. Run the conversion there before or after training. It uses the `lmdb` and `msgpack` modules installed with DeePMD-kit.

```sh
python - <<'PY'
from pathlib import Path

import lmdb
import msgpack
import numpy as np

def encode(array: np.ndarray) -> dict:
    return {"type": array.dtype.str, "shape": list(array.shape),
            "data": array.tobytes(order="C")}

for split in ("train", "test"):
    root = Path("molecules") / split
    out = Path(f"{split}.lmdb")
    block = root / "set.000"
    assert list(root.glob("set.*")) == [block]
    assert not (block / "real_atom_types.npy").exists()
    types = np.loadtxt(root / "type.raw", dtype=np.int64, ndmin=1)
    xyz = np.load(block / "coord.npy")
    states = np.load(block / "charge_spin.npy")
    energy = np.load(block / "energy.npy")
    force = np.load(block / "force.npy")
    n = len(xyz)
    assert (root / "nopbc").is_file()
    assert xyz.shape == force.shape == (n, 3 * len(types))
    assert states.shape == (n, 2) and energy.shape in ((n,), (n, 1))
    energy = energy.reshape(n)
    meta = {"nframes": n, "frame_nlocs": [len(types)] * n,
            "type_map": (root / "type_map.raw").read_text().split()}
    out.mkdir()
    with lmdb.open(str(out), map_size=16 << 20) as env:
        with env.begin(write=True) as txn:
            for i in range(n):
                frame = {
                    "atom_types": encode(types),
                    "coords": encode(xyz[i].reshape(-1, 3)),
                    "charge_spin": encode(states[i]),
                    "energies": float(energy[i]),
                    "forces": encode(force[i].reshape(-1, 3)),
                }
                txn.put(f"{i:012d}".encode(), msgpack.packb(frame, use_bin_type=True))
            txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
PY
```

For periodic data, replace the boundary assertion with a check of `box.npy`, include `cells` for each frame and carry through any virial labels. Increase `map_size` for larger datasets. For mixed systems, read the types of each frame from `real_atom_types.npy`. If you remove padding, apply the same selection to every atomic field. Record the resulting width in `frame_nlocs`.

## Compare predictions with NPY (optional)

After the O₂ training and test in the molecule guide, use `molecules/model.ckpt-2.pt` on the converted test set. Compare the reference and prediction columns with `molecules/check.e.out` and `molecules/check.f.out` for four energies and eight force vectors.

```sh
dp test -m molecules/model.ckpt-2.pt -s test.lmdb -d molecules/db &&
python - <<'PY'
from pathlib import Path

import numpy as np


def read(path: Path) -> dict[str, np.ndarray]:
    names = path.read_text().splitlines()[2].removeprefix("#").split()
    values = np.loadtxt(path, ndmin=2)
    return dict(zip(names, values.T, strict=True))


for suffix, rows in [("e", 4), ("f", 8)]:
    npy = read(Path(f"molecules/check.{suffix}.out"))
    lmdb = read(Path(f"molecules/db.{suffix}.out"))
    assert len(npy["frame"]) == len(lmdb["frame"]) == rows
    assert npy.keys() == lmdb.keys()
    for name in npy:
        if name.startswith(("data_", "pred_")):
            np.testing.assert_allclose(npy[name], lmdb[name], rtol=1e-6, atol=1e-6,
                                       equal_nan=False)
        elif name in ("source", "frame", "slot", "observed", "valid", "compared"):
            np.testing.assert_array_equal(npy[name], lmdb[name])
    print(suffix, rows, "matching rows")
PY
```

## Train from LMDB

Use `molecules.json` from the O₂ preparation block in `water/`. Keep the same model and training settings and select the converted training data.

```sh
python - <<'PY' &&
import json
from pathlib import Path

config = json.loads(Path("molecules.json").read_text())
config["training"].update(
    training_data={"systems": ["train.lmdb"], "batch_size": 4},
    disp_file="lmdb.out",
    save_ckpt="lmdb/model.ckpt",
)
with Path("lmdb.json").open("x") as stream:
    json.dump(config, stream, indent=2)
PY
dp train lmdb.json -o lmdb.expanded.json &&
dp test -m lmdb/model.ckpt-2.pt -s test.lmdb
```

Check for `lmdb/model.ckpt-1.pt` and `lmdb/model.ckpt-2.pt` and finite energy and force errors for four test frames.

## Missing labels and variable sizes

Omit unavailable optional labels. A stored zero force counts as an observation. An explicit `find_force` of zero marks a force unavailable. Set `frame_mask` to `false` to exclude a frame from normalization, output bias fitting, supervised losses and error metrics. The mask defaults to `true`. Supply required fields such as `charge_spin` without a model default for every frame.

A positive integer `batch_size` draws that many frames of a common stored width, subject to available records. For different atom counts in one batch, use `"mix:256"` for a budget of 256 atom slots, including any padding needed by the model. An oversized frame forms a batch by itself. Use `"filter:256"` only if you intend to drop larger frames. The NPY rule `"mixed:4"` counts frames and is unavailable for LMDB.

`dp test` evaluates every record once in numeric key order, even if the stored width changes between frames. Match each detail row to its original frame and atom slot. Only real atoms count toward the per-atom energy error.

For custom `auto_prob` blocks, put the database in its own group. Record one system index per frame in `frame_system_ids` in the metadata. If omitted, all frames belong to one system. Choose nonoverlapping ranges of original system indices, then give each nonempty block positive weight after filtering. Each retained frame outside those ranges appears once per pass before distributed padding.

## Merge training databases for storage

Training can use separate databases directly. To archive two converted
training shards in one database, run this beside `first.lmdb` and
`second.lmdb`. The example creates a fresh `archive/` directory. Keep
validation and test records separate.

```sh
python - <<'PY'
from pathlib import Path
from deepmd.data.lmdb import merge_lmdb

Path("archive").mkdir()
merge_lmdb(["first.lmdb", "second.lmdb"], "archive/train.lmdb")
PY
```

Match boundary conditions and the complete ordered type maps. If both
sources omit `type_map`, check that their numbering agrees and supply
the same number of types through `system_info.natoms`. Check any
`atom_names` too. The merger copies records in source order without
remapping atoms. A missing key triggers a warning and is skipped. A
nonempty source with no readable keys stops the merge.

Check the output count against the records actually copied. The merger
renumbers frames from zero, offsets system IDs across sources and retains
a label index only when all inputs provide one. Without system IDs, an
entire source counts as one system. The original assignments cannot be
recovered. Recheck sampling probabilities and statistics budgets before
using a merged database for training.

## Optional label index

For ordinary training you can omit `label_availability`. The index groups frames by available labels, which can change the number of batches per epoch. Keep the index consistent across restarts. If the saved LMDB sampling version is incompatible, set `training.reset_data_progress` to `true` for that restart. This restarts sampling across all tasks.

For example, if all three records have energy and only the first and last have forces, the corresponding metadata entry is

```python
meta["label_availability"] = {
    "version": 1,
    "signatures": [["energy", "force"], ["energy"]],
    "frame_ids": bytes([0, 1, 0]),
}
```

Include every available label in each signature. Use canonical names (`energy`, `force`, `virial`) and omit `find_*` flags. Encode zero-based signature indices in frame order as little-endian unsigned integers of the smallest sufficient width (1, 2, 4 or 8 bytes). A single signature needs no `frame_ids`. Rebuild the index or omit it after filtering or merging records.
