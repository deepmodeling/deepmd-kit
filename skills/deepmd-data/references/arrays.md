# Store, convert and check array data

## NPY systems and labels

Use one system per fixed, ordered atom list and boundary condition. For example, a periodic training system with one block of labeled frames looks like this.

```text
data/train/
├── type_map.raw
├── type.raw
└── set.000/
    ├── box.npy
    ├── coord.npy
    ├── energy.npy
    └── force.npy
```

Set `training.training_data.systems` to `["data/train"]`. Add `set.001` and further sets for more frames in this partition. For **isolated molecules**, create an empty `data/train/nopbc` file and omit all boxes. The marker's presence controls the whole system. A large cell still gives periodic boundaries.

Use whitespace-separated text for `type_map.raw` and `type.raw`. With `O H` in the map and `1 0 1` in the type file, each frame has the atom order H, O, H. The integer for each atom is a zero-based index into that map. If `model.type_map` is `["H", "O"]` the reader remaps the indices to `0 1 0` by name. Without a system map, integers must already index the model map. Include the names, ensure the model covers them and keep coordinates, forces and all atomic inputs in source atom order. When using `DeepPot.eval` directly, supply indices in **model** order.

For `F` frames and `N` atoms in a set, write numeric NumPy arrays with `np.save`. Keep the frame axis even for a single frame. Flatten the remaining axes in C order. Store x, y, z consecutively per atom and matrices in xx, xy, xz, yx, yy, yz, zx, zy, zz order.

| File inside each set | Shape        | Meaning                                                                                    |
| -------------------- | ------------ | ------------------------------------------------------------------------------------------ |
| `coord.npy`          | `(F, 3*N)`   | Cartesian positions in Å                                                                   |
| `box.npy`            | `(F, 9)`     | Three periodic cell vectors in Å, one vector per row                                       |
| `charge_spin.npy`    | `(F, 2)`     | Signed total charge in e, then spin multiplicity                                           |
| `fparam.npy`         | `(F, P)`     | Extra frame parameters, `P = numb_fparam`                                                  |
| `aparam.npy`         | `(F, N*A)`   | Extra atomic parameters, `A = numb_aparam` per atom                                        |
| `numb_copy.npy`      | `(F,)`       | Optional nonnegative integer training multiplicity, default 1                              |
| `energy.npy`         | `(F,)`       | Total energy in eV                                                                         |
| `force.npy`          | `(F, 3*N)`   | Negative coordinate gradient in eV/Å                                                       |
| `virial.npy`         | `(F, 9)`     | Total virial in eV                                                                         |
| `atom_ener.npy`      | `(F, N)`     | Atomic energies in eV                                                                      |
| `atom_pref.npy`      | `(F, N)`     | Atomic weights for the weighted force loss                                                 |
| `drdq.npy`           | `(F, 3*N*G)` | Position derivatives for `G` generalized coordinates, in Å per generalized coordinate unit |
| `hessian.npy`        | `(F, 9*N*N)` | Full energy Hessian in eV/Å², both Cartesian axes in the same atom order                   |

Use consistent energy references and parameter units across partitions. Convert fractional positions with `fractional @ cell` for row-vector cells. Convert tensile-positive stress in eV/Å³ to the total virial with `-abs(det(cell)) * stress`. Check the sign convention and expand six-component tensors using the source code's component order.

Include the inputs the chosen model requires and the targets for its loss. A zero is an observation. For missing optional labels, separate frames into sets with the same available fields and omit the missing arrays. Avoid substituting zeros or NaNs. For availability that varies by record, see `dp skills read deepmd-data references/lmdb.md`.

## Inspect a periodic set

From the `water/` directory created by `dp skills example water`, check the labeled periodic example. For another system change the root and review the first atom, energy and cell against the original records for each set.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("datasets/water/tiny")
names = (root / "type_map.raw").read_text().split()
types = np.loadtxt(root / "type.raw", dtype=int, ndmin=1)
assert not (root / "nopbc").exists()
assert np.all((0 <= types) & (types < len(names)))
sets = sorted(root.glob("set.*"))
assert sets
for block in sets:
    xyz = np.load(block / "coord.npy")
    cell = np.load(block / "box.npy").reshape(-1, 3, 3)
    energy = np.load(block / "energy.npy").reshape(-1)
    force = np.load(block / "force.npy")
    n = len(xyz)
    assert n and xyz.shape == force.shape == (n, 3 * len(types))
    assert len(cell) == len(energy) == n
    assert all(np.isfinite(a).all() for a in (xyz, cell, energy, force))
    assert np.all(np.abs(np.linalg.det(cell)) > 0)
    print(block, n, "frames", len(types), "atoms", energy[0], "eV")
    print(names[types[0]], xyz[0, :3], force[0, :3], cell[0])
PY
```

Expect 2 frames and 192 atoms per frame. For your own data, compare more than one frame, including the first and last frame of each block. A consistent shape cannot reveal shuffled labels.

## Import calculations and use HDF5

To import a labeled calculation, install the optional converter with `python -m pip install dpdata` if needed. Use unused output paths. For example, run this beside your VASP `OUTCAR`. To convert raw DeePMD text, replace the first assignment with `system = dpdata.LabeledSystem("raw_system", fmt="deepmd/raw")`. Raw systems keep `type.raw`, `type_map.raw` and any `nopbc` marker at the root. Each `coord.raw`, `energy.raw`, `force.raw` or `box.raw` line holds one flattened frame in the units above.

```sh
python - <<'PY'
import dpdata
import numpy as np
from pathlib import Path

system = dpdata.LabeledSystem("OUTCAR", fmt="vasp/outcar")
Path("converted").mkdir()
for fmt, path in [("deepmd/npy", "converted/train"),
                  ("deepmd/hdf5", "converted/systems.hdf5#/train")]:
    system.to(fmt, path, set_size=2000, comp_prec=np.float64)
    saved = dpdata.LabeledSystem(path, fmt=fmt)
    for key in ("atom_names", "atom_types", "coords", "cells", "energies", "forces"):
        np.testing.assert_array_equal(system[key], saved[key])
    if "virials" in system.data:
        np.testing.assert_array_equal(system["virials"], saved["virials"])
    print(path, saved.get_nframes(), "frames", saved.get_natoms(), "atoms")
PY
```

`set_size` limits the frames per storage block. For HDF5 each system is a group, each `set.*` a subgroup and each array a dataset with the NPY filename. Use `"systems": ["converted/systems.hdf5#/train"]` to select that group. Quote the complete path in shell commands. Check both outputs below with your element names after `-t`.

```sh
dp neighbor-stat -s converted/train -r 3 -t O H
dp neighbor-stat -s 'converted/systems.hdf5#/train' -r 3 -t O H
```

The two minimum distances and neighbor counts should agree. Check extra labels and conditions separately. A converter may omit fields from the source or reorder atoms. If the calculation includes electronic states, match them to the converted frame order and write `charge_spin.npy` in each set.

## Vary the composition or the number of atoms

For a mixed-type model such as DPA4.5, choose one of the following arrangements.

- Keep ordinary NPY systems separate and use `"batch_size": "mixed:4"` to sample four frames across systems. Use one boundary condition within the mixed batch. This option counts frames.
- Within one NPY system use a common number `N` of atom slots, `N` zeros in `type.raw` and all element names in `type_map.raw`. In **every** set store the actual zero-based types as `real_atom_types.npy` with shape `(F, N)`. Mark unused slots with `-1` and fill their positions and atomic labels with zeros. Choose this format consistently across the NPY systems in a training split.
- For records of different lengths in LMDB, use `"batch_size": "mix:256"` for an atom budget.

Store water and H₂ in three slots in a fresh `mixed/` directory. The padded position duplicates the first H position. The neighbor search must exclude it.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("mixed")
root.mkdir()
(root / "type_map.raw").write_text("O H\n")
(root / "type.raw").write_text("0 0 0\n")
(root / "nopbc").touch()
block = root / "set.000"
block.mkdir()
types = np.array([[0, 1, 1], [1, 1, -1]], dtype=np.int32)
xyz = np.array([[0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0],
                [0, 0, 0, 0.74, 0, 0, 0, 0, 0]])
np.save(block / "real_atom_types.npy", types)
np.save(block / "coord.npy", xyz)
PY

dp neighbor-stat -s mixed -r 3 -t O H --mixed-type
```

Expect a minimum distance of 0.74 Å and at most two neighbors. Before training, add your labels. For the H₂ row, place the two H force vectors first, then one zero vector. A force loss averaged over real components counts nine components for the water and six for H₂. To check padding, compare the two predictions with separate unpadded evaluations on the same real atoms, states and cells.

```sh
dp skills read deepmd-data references/molecules.md
dp skills read deepmd-interactions
dp skills read deepmd-properties
```
