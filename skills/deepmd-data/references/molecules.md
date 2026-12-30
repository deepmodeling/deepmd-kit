# Train and test DPA4.5 on isolated molecules in several electronic states

For every split, put the empty file `nopbc` at the **system root**. Put `charge_spin.npy` **inside each set** next to its coordinates. Omit `box.npy`. Pass `None` as the cell to Python prediction.

```text
molecules/train/
├── type_map.raw
├── type.raw
├── nopbc
└── set.000/
    ├── coord.npy
    ├── charge_spin.npy
    ├── energy.npy
    └── force.npy
```

For `F` frames, store a numeric array of shape `(F, 2)` in exactly the same order as the other fields. Column 0 is the signed total molecular charge `Q` in elementary charges, positive for a cation. Column 1 is the spin multiplicity `M = 2S + 1`, where `S` is the total spin quantum number. Use finite integers. The embedding accepts charges from −100 through 99 and multiplicity indices from 0 through 99. Physical multiplicities start at 1. A neutral singlet is `[0, 1]`, a neutral triplet `[0, 3]` and a singly charged anion in a doublet `[-1, 2]`.

Keep these frame conditions separate from `fparam.npy`, per-atom charges and magnetic moment vectors in `spin.npy`. Do not merge equal geometries with different states. For a fixed chemical composition, the states can share one system.

## Make a two-step check

From a fresh directory, obtain the DPA4.5 input. Run the following commands inside `water/` after extraction.

```sh
export DEVICE=cpu
dp skills example water
cd water
```

The CPU example uses synthetic O₂ energies and their analytic forces. At each bond length all four frames share coordinates, so a change in predicted energy between frames can only come from the state. For your data, replace the generated arrays with the original calculation results. Keep the atom order identical in `type.raw`, positions and forces. Use the element names of your system in both type maps.

```sh
python - <<'PY'
import json
from pathlib import Path

import numpy as np

states = np.array([[0, 1], [0, 3], [-1, 2], [1, 2]])
for split, r in [("train", 1.20), ("test", 1.25)]:
    root = Path("molecules") / split
    block = root / "set.000"
    block.mkdir(parents=True)
    (root / "type_map.raw").write_text("O\n")
    (root / "type.raw").write_text("0 0\n")
    (root / "nopbc").touch()
    xyz = np.tile([0, 0, 0, r, 0, 0], (len(states), 1))
    q, m = states.T
    dr = r - (1.21 - 0.04 * q)
    energy = -5 + 0.5 * q + 0.12 * m + 10 * dr**2
    force = np.zeros_like(xyz)
    force[:, 0] = 20 * dr
    force[:, 3] = -20 * dr
    np.save(block / "coord.npy", xyz)
    np.save(block / "charge_spin.npy", states)
    np.save(block / "energy.npy", energy)
    np.save(block / "force.npy", force)

config = json.loads(Path("quickstart/dpa4.5.json").read_text())
config["model"]["type_map"] = ["O"]
config["model"]["descriptor"]["default_chg_spin"] = None
config["training"].update(
    training_data={"systems": ["molecules/train"], "batch_size": 4},
    save_ckpt="molecules/model.ckpt",
    disp_file="molecules/lcurve.out",
)
Path("molecules.json").write_text(json.dumps(config, indent=2))
PY
```

The preset `dpa4.5-nano-v20261111` enables `model.descriptor.add_chg_spin_ebd` and supplies `default_chg_spin: [0, 1]`. With that default, both training and evaluation can succeed even when a condition file is missing. The script sets `model.descriptor.default_chg_spin` to JSON `null` so a missing condition causes an error. Leave the embedding enabled. This also requires explicit conditions when calling the checkpoint later.

For your own data, match each stored pair to the source record by frame ID before shuffling. Form the array with `np.column_stack((total_charges, multiplicities))` and check the values before converting to integers. Repeat for every set of every split. A range check cannot detect a valid pair attached to the wrong frame. If you use isolated-atom reference energies, supply the state of each reference as described in `dp skills read deepmd-model references/reference-energies.md`.

```sh
dp train molecules.json -o molecules/expanded.json
dp test -m molecules/model.ckpt-2.pt -s molecules/test -n 0 -d molecules/check
```

Expect `pbc` to be `F` in the training summary, two saved checkpoints and four test frames with energy and force errors. A missing `box.npy` error usually means the system lacks `nopbc`. For a missing `charge_spin.npy`, check the failing set and its filename. Restore the physical state from the source calculation.

## Verify the state actually reached training and testing

This run has one complete four-frame batch per update. Step 2 computes its training error with the parameters saved after step 1. Compare the logged energy RMSE per atom with that checkpoint on the entire training set. Then compare the step 2 checkpoint with the test detail columns in unshuffled order. For both splits use the same geometry with all rows replaced by `[0, 1]` as a control.

```sh
python - <<'PY'
import json
from pathlib import Path

import numpy as np
from deepmd.infer import DeepPot

desc = json.loads(Path("molecules/expanded.json").read_text())["model"]["descriptor"]
assert desc["add_chg_spin_ebd"] and desc["default_chg_spin"] is None
for step, split in [(1, "train"), (2, "test")]:
    root = Path("molecules") / split
    block = root / "set.000"
    assert (root / "nopbc").is_file()
    xyz = np.load(block / "coord.npy")
    ref = np.load(block / "energy.npy").reshape(-1)
    states = np.load(block / "charge_spin.npy")
    np.testing.assert_array_equal(states, [[0, 1], [0, 3], [-1, 2], [1, 2]])
    with DeepPot(f"molecules/model.ckpt-{step}.pt") as dp:
        assert dp.has_chg_spin_ebd() and not dp.has_default_chg_spin()
        names = (root / "type_map.raw").read_text().split()
        ids = np.loadtxt(root / "type.raw", dtype=int, ndmin=1)
        types = [dp.get_type_map().index(names[i]) for i in ids]
        e, f, _ = dp.eval(xyz, None, types, charge_spin=states)
        control = np.tile([0, 1], (len(xyz), 1))
        neutral = dp.eval(xyz, None, types, charge_spin=control)[0]
    print(split, "Q, M, predicted eV, neutral singlet eV")
    print(np.column_stack((states, e, neutral)))
    assert np.isfinite(e).all() and np.isfinite(f).all()
    np.testing.assert_allclose(neutral, np.full_like(neutral, e[0, 0]), atol=1e-6)
    assert not np.isclose(e[0, 0], e[1, 0], rtol=1e-6, atol=1e-6)
    assert not np.isclose(e[2, 0], e[3, 0], rtol=1e-6, atol=1e-6)
    if split == "train":
        logged = np.loadtxt("molecules/lcurve.out")[1, 2]
        errors = [np.sqrt(np.mean((p.ravel() - ref)**2)) / len(types)
                  for p in (e, neutral)]
        print("logged, explicit, neutral", logged, *errors)
        np.testing.assert_allclose(logged, errors[0], rtol=0.005)
        assert not np.isclose(logged, errors[1], rtol=0.005)
    else:
        energies = np.loadtxt("molecules/check.e.out", ndmin=2)
        forces = np.loadtxt("molecules/check.f.out", ndmin=2)
        np.testing.assert_allclose(energies[:, 0], ref)
        np.testing.assert_allclose(energies[:, 1], e.ravel(), rtol=1e-6, atol=1e-6)
        force_ref = np.load(block / "force.npy").reshape(-1, 3)
        np.testing.assert_allclose(forces[:, :3], force_ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(forces[:, 3:], f.reshape(-1, 3), rtol=1e-6, atol=1e-6)
PY
```

The first two rows change only multiplicity. The last two change only charge. All neutral control rows should coincide. The training comparison allows for a three-significant-digit log. It applies to this full-batch example without validation columns. With sampled batches, a whole-dataset RMSE generally differs from a step's training error. Use a small, fully labeled subset for this check and retain `null` when training on all frames.

For the test, the first energy column must reproduce the references and the second must match the explicit predictions. If either pair gives identical energies, the check cannot establish sensitivity to that input. Inspect the selected checkpoint, resolved descriptor, frame order and input pairs. Use frames with distinct known states at fixed geometry. The two-step check establishes data handling only. Model accuracy needs independent structures and a converged training run.

## Apply the check to your molecules

For one system with a common atom order, use one type index per symbol, for example `[1, 0, 1]` for H, O, H with the map `["O", "H"]`. Flatten the last two axes of the positions and forces to `(F, 3*N)` with `reshape(F, -1)` for `F` frames and `N` atoms. Save total energies in eV as `(F,)`. Use positions in Å and forces in eV/Å. Repeat for each split. See `dp skills read deepmd-data references/arrays.md` for variable compositions.

Replace the four expected pairs in the check with the pairs read independently from your source. Set the batch size to your small training subset's frame count for the two-step comparison. For different geometries, compare each ion or nonsinglet frame with its own neutral control at the same coordinates. Use the fixed-geometry assertions only within matching groups. The order of the unshuffled test rows should match your source for one complete set with all labels.
