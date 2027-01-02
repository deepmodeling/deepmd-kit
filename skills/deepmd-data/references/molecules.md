# Train and test DPA4.5 or DPA4C on isolated molecules in several electronic states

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

Keep these frame conditions separate from `fparam.npy`, per-atom charges and magnetic moment vectors in `spin.npy`. Do not merge equal geometries with different states. States with the same ordered atom list can share one system.

## Make a two-step check

Choose one Nano preset in a fresh directory. For DPA4C, set `template` below to `dpa4c`. Use a separate directory for each model.

```sh
export DEVICE=cpu
dp skills example water &&
cd water
```

The CPU example uses synthetic O₂ energies and their analytic forces. The four test frames have identical coordinates. Their predictions can differ only through the electronic state. DPA4C uses two training bond lengths to calibrate its descriptor. For your data, replace the generated arrays with the original calculation results. Keep the atom order identical in `type.raw`, positions and forces. Use the element names of your system in both type maps.

```sh
python - <<'PY'
import json
from pathlib import Path

import numpy as np

template = "dpa4.5"
states = np.array([[0, 1], [0, 3], [-1, 2], [1, 2]])
for split, r in [("train", 1.20), ("test", 1.24)]:
    root = Path("molecules") / split
    block = root / "set.000"
    block.mkdir(parents=True)
    (root / "type_map.raw").write_text("O\n")
    (root / "type.raw").write_text("0 0\n")
    (root / "nopbc").touch()
    if split == "train" and template == "dpa4c":
        r = np.array([1.20, 1.20, 1.22, 1.22])
    xyz = np.zeros((len(states), 6))
    xyz[:, 3] = r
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

config = json.loads(Path(f"quickstart/{template}.json").read_text())
config["model"]["type_map"] = ["O"]
config["model"]["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=None)
config["training"].update(
    training_data={"systems": ["molecules/train"], "batch_size": 4},
    save_ckpt="molecules/model.ckpt",
    disp_file="molecules/lcurve.out",
)
Path("molecules.json").write_text(json.dumps(config, indent=2))
PY
```

The preset `dpa4.5-nano-v20261111` enables `model.descriptor.add_chg_spin_ebd` and supplies `default_chg_spin: [0, 1]`. With that default, both training and evaluation can succeed even when a condition file is missing. The script sets `model.descriptor.default_chg_spin` to JSON `null` so a missing condition causes an error. The DPA4C preset needs the explicit `add_chg_spin_ebd` setting to enable conditioning. Both checkpoints require explicit states at prediction.

For your own data, match each stored pair to the source record by frame ID before shuffling. Form the array with `np.column_stack((total_charges, multiplicities))` and check the values before converting to integers. Repeat for every set of every split. A range check cannot detect a valid pair attached to the wrong frame. If you use isolated-atom reference energies, supply the state of each reference as described in `dp skills read deepmd-model references/reference-energies.md`.

```sh
dp train molecules.json -o molecules/expanded.json &&
dp test -m molecules/model.ckpt-2.pt -s molecules/test -d molecules/check
```

Expect `pbc` to be `F` in the training summary, two saved checkpoints and four test frames with energy and force errors. A missing `box.npy` error usually means the system lacks `nopbc`. For a missing `charge_spin.npy`, check the failing set and its filename. Restore the physical state from the source calculation.

## Verify the state actually reached training and testing

This run has one complete four-frame batch per update. Step 2 computes its training error with the parameters saved after step 1. Compare the logged energy RMSE per atom with that checkpoint on the entire training set. Then compare the step 2 checkpoint with the test detail columns in storage order. The first two rows differ only in multiplicity, the last two only in charge. Check the predicted responses at fixed test geometry. For a separate control, use `[0, 1]` at each frame's own geometry.

```sh
python - <<'PY'
import json
from pathlib import Path

import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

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
    if split == "train" and desc["type"] == "dpa4c":
        np.testing.assert_array_equal(xyz[::2], xyz[1::2])
        assert xyz[0, 3] != xyz[2, 3]
    else:
        np.testing.assert_array_equal(xyz, np.broadcast_to(xyz[:1], xyz.shape))
    names = tuple((root / "type_map.raw").read_text().split())
    types = np.loadtxt(root / "type.raw", dtype=int, ndmin=1)
    xyz = xyz.reshape(len(states), len(types), 3)
    with infer.open_session(f"molecules/model.ckpt-{step}.pt") as session:
        frames = AtomicFrames(xyz, types, names, conditions={"charge_spin": states})
        result = session.predict(frames, outputs=("energy", "force"))
        e, f = result["energy"], result["force"]
        control = np.tile([0, 1], (len(xyz), 1))
        fixed = AtomicFrames(xyz, types, names, conditions={"charge_spin": control})
        neutral = session.predict(fixed, outputs=("energy",))["energy"]
    print(split, "Q, M, predicted eV, neutral singlet eV")
    print(np.column_stack((states, e, neutral)))
    assert all(np.isfinite(x).all() for x in (e, f, neutral, ref))
    np.testing.assert_allclose(neutral[::2], neutral[1::2], atol=1e-6)
    if split == "train":
        curve = np.genfromtxt("molecules/lcurve.out", names=True)
        logged = curve["rmse_e_trn"][curve["step"] == 2].item()
        errors = [np.sqrt(np.mean((p.ravel() - ref)**2)) / len(types)
                  for p in (e, neutral)]
        print("logged, explicit, neutral", logged, *errors)
        np.testing.assert_allclose(logged, errors[0], rtol=0.005)
        if desc["type"] == "dpa4":
            assert not np.isclose(logged, errors[1], rtol=0.005)
        elif np.isclose(logged, errors[1], rtol=0.005):
            print("The log cannot distinguish the neutral control.")
    else:
        np.testing.assert_allclose(neutral, np.full_like(neutral, e[0]), atol=1e-6)
        assert not np.isclose(e[0], e[1], rtol=1e-6, atol=1e-6)
        assert not np.allclose(f[2], f[3], rtol=1e-6, atol=1e-6)
        energies = np.loadtxt("molecules/check.e.out", ndmin=2)
        forces = np.loadtxt("molecules/check.f.out", ndmin=2)
        np.testing.assert_allclose(energies[:, -2], ref)
        np.testing.assert_allclose(energies[:, -1], e.ravel(), rtol=1e-6, atol=1e-6)
        force_ref = np.load(block / "force.npy").reshape(-1, 3)
        assert np.isfinite(force_ref).all()
        np.testing.assert_allclose(forces[:, -6:-3], force_ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(forces[:, -3:], f.reshape(-1, 3), rtol=1e-6, atol=1e-6)
PY
```

The training check needs one complete batch for step 2. Expect the DPA4.5 log to match the explicit states and exclude the neutral control. When both errors agree with the three-significant-digit log, as can happen for DPA4C, training sensitivity remains unconfirmed. To distinguish them, repeat the fit in a separate directory with all training states set to `[0, 1]`. Keep the labels, seeds and settings unchanged. Compare the two checkpoints on the same original test frames with explicit states. A difference larger than the variation between identical runs shows the training inputs affected the fitted model.

With sampled batches, a whole-dataset RMSE generally differs from a step's training error. Use a small, fully labeled subset for this check and retain `null` when training on all frames.

For the test, `data_e` must reproduce the references and `pred_e` must match the explicit predictions. The two neutral states should give different energies and the ions should give different forces. If either pair agrees within tolerance, the comparison cannot establish sensitivity to that input. Inspect the selected checkpoint, resolved descriptor, frame order and input pairs. Use frames with distinct known states at fixed geometry. The two-step check establishes data handling only. Model accuracy needs independent structures and a converged training run.

## Apply the check to your molecules

For one system with a common atom order, use one type index per symbol, for example `[1, 0, 1]` for H, O, H with the map `["O", "H"]`. Flatten the last two axes of the positions and forces to `(F, 3*N)` with `reshape(F, -1)` for `F` frames and `N` atoms. Save total energies in eV as `(F,)`. Use positions in Å and forces in eV/Å. Repeat for each split. See `dp skills read deepmd-data references/arrays.md` for variable compositions.

Replace the four expected pairs in the check with the pairs read independently from your source. Set the batch size to your small training subset's frame count for the two-step comparison. For different geometries, compare each ion or nonsinglet frame with its own neutral control at the same coordinates. Use the fixed-geometry assertions only within matching groups. The order of the unshuffled test rows should match your source for one complete set with all labels.
