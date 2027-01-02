# Fit a potential for atomic magnetic moments

Choose this workflow when two configurations at identical coordinates
can have different local moments. If all you have is a total charge
and spin multiplicity for each frame, use the molecular input guide
instead.

```sh
dp skills read deepmd-data references/molecules.md
```

## Choose the representation from the reference calculation

Put `spin` alongside `descriptor` and `fitting_net` under `model`.
The atomic spin model and `model.long_range` cannot be combined.

| Model and labels                               | `model.spin.scheme`  | Meaning                                                                                 |
| ---------------------------------------------- | -------------------- | --------------------------------------------------------------------------------------- |
| DPA4, DPA4.5 or DPA4C with spin–orbit coupling | `native:soc`         | Rotate positions and spins together.                                                    |
| The same families without spin–orbit coupling  | `native:nonsoc`      | A common rotation of all spins leaves the energy invariant even at fixed positions.     |
| Virtual sites with SE-A, DPA-1, DPA-2 or DPA-3 | `deepspin` (default) | A displacement proportional to the moment represents the spin. Specify `virtual_scale`. |

Choose a native scheme explicitly. Keep `descriptor.use_env_seed`
enabled on DPA4 and DPA4.5; native spin also enables `descriptor.parity`
on those descriptors. Use the standard degree profile on
DPA4C, omitting custom `degree_channels`. If the descriptor also uses
`charge_spin`, supply the frame state independently of the moments.

For `type_map: ["Ni", "O"]`, any of `use_spin: ["Ni"]`, `use_spin: [0]`
or `use_spin: [true, false]` selects only Ni. The selection is by type,
so a zero moment on a magnetic site still counts as a magnetic site.

## Prepare moments and labels

Add the following arrays to each `set.*` alongside `coord.npy`. Use
`F` frames and `N` real atoms in the same order as the coordinates,
with Cartesian components x, y and z. For LMDB use `spin` and
`force_mag` with shape `(N, 3)` in each frame.

| File            | Shape       | Role and units                                                                   |
| --------------- | ----------- | -------------------------------------------------------------------------------- |
| `spin.npy`      | `(F, N, 3)` | Input moment `S` in Bohr magnetons (μB). Include the magnitude in the vector.    |
| `force_mag.npy` | `(F, N, 3)` | Magnetic force label `−∂E/∂S` in eV/μB. Supply when supervising magnetic forces. |
| `force.npy`     | `(F, 3*N)`  | Ordinary force label `−∂E/∂r` in eV/Å when supervising positions.                |

NumPy sets can also store the spin vectors as `(F, 3*N)`. Reshape to
`(F, N, 3)` before indexing by atom.
Keep rows for nonmagnetic types and use zero vectors for their moments
and magnetic labels. A torque constrains rotations and lacks the radial
derivative needed for a three-component magnetic force. Check the sign,
normalization and units of the reference data before fitting.

A missing label differs from a measured zero. Omit missing optional
labels and group equally labeled frames in the same NumPy set.
`model.spin.allow_missing_label: true` permits native training without
a spin input by supplying zero moments. Use this only when those
moments are physically zero. It supplies no magnetic force labels.
Always pass the actual moments at prediction.

Use `loss.type: "ener_spin"`. Set both `start_pref_*` and
`limit_pref_*` for each term. The suffixes are `e` for total energy,
`fr` for ordinary forces, `fm` for magnetic forces and `v` for virial.
Set both endpoints to zero for an unused term. The magnetic loss
averages Cartesian components over labeled magnetic sites only.
For symmetric virial labels use `loss.symm_virial: true` and
`dp test --symm-virial` for a consistent comparison.

## Train a native model and check the magnetic force

Start in a fresh directory. This example uses the two-step training
settings from the water input and generates an isolated Ni–O pair.
The synthetic energy is `E = k |S_Ni|² / 2` with `k = 1 eV/μB²`, so
the magnetic force is `−k S_Ni` in eV/μB. Two distances provide
distinct environments for DPA4C calibration. Each distance occurs with two different magnetic states.
Preserve all four records.

```sh
dp skills example water &&
cd water &&
python - <<'PY' &&
import json
from pathlib import Path

import numpy as np

for name, moments in [("fit", [1.0, 1.5, 1.0, 1.5]), ("check", [1.25])]:
    root = Path(name)
    data = root / "set.000"
    data.mkdir(parents=True)
    (root / "type_map.raw").write_text("Ni O\n")
    (root / "type.raw").write_text("0 1\n")
    (root / "nopbc").touch()
    coord = np.tile([[0., 0., 0.], [1.9, 0., 0.]], (len(moments), 1, 1))
    if name == "fit":
        coord[2:, 1, 0] = 2.1
    spin = np.zeros_like(coord)
    spin[:, 0, 2] = moments
    np.save(data / "coord.npy", coord.reshape(len(spin), -1))
    np.save(data / "spin.npy", spin)
    np.save(data / "energy.npy", 0.5 * spin[:, 0, 2] ** 2)
    np.save(data / "force_mag.npy", -spin)

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
cfg["model"].update(type_map=["Ni", "O"],
                    spin={"use_spin": ["Ni"], "scheme": "native:nonsoc"})
cfg["model"]["descriptor"]["precision"] = "float64"
cfg["model"]["fitting_net"]["precision"] = "float64"
cfg["loss"] = {
    "type": "ener_spin",
    "start_pref_e": 1, "limit_pref_e": 1,
    "start_pref_fr": 0, "limit_pref_fr": 0,
    "start_pref_fm": 1, "limit_pref_fm": 1,
}
cfg["training"]["training_data"]["systems"] = ["fit"]
Path("spin.json").write_text(json.dumps(cfg, indent=2))
PY
dp train spin.json &&
dp test -m model.ckpt-2.pt -s check -d result
```

Look for a finite `rmse_fm_trn` in `lcurve.out`. For this one-frame
test `result.fm.out` has two rows, one per atom slot. Only the Ni row
has `compared=1`. The reference z component
is −1.25 eV/μB. The ordinary force file `result.fr.out` has rows for
both atoms. Its reference columns contain `nan` because this example
omits `force.npy`. Two updates exercise the input and loss. Expect
substantial prediction errors at this stage.

Use the predicted energy to check the magnetic derivative at fixed
positions. The Python result keeps both atoms. Select the active
rows with `result.valid("force_mag")` before comparing to the detail file.

```sh
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

x = np.load("check/set.000/coord.npy").reshape(1, 2, 3)
s = np.load("check/set.000/spin.npy")
with infer.open_session("model.ckpt-2.pt") as session:
    assert session.type_map == ("Ni", "O")
    frame = AtomicFrames(x, [0, 1], conditions={"spin": s})
    result = session.predict(frame, outputs=("force_mag",))
    active = result.valid("force_mag")
    np.testing.assert_array_equal(active, [[True, False]])
    fm = result["force_mag"]
    print(fm[active])
    ds = np.zeros_like(s)
    ds[0, 0, 2] = 1e-4
    plus = AtomicFrames(x, [0, 1], conditions={"spin": s + ds})
    minus = AtomicFrames(x, [0, 1], conditions={"spin": s - ds})
    ep = session.predict(plus, outputs=("energy",))["energy"]
    em = session.predict(minus, outputs=("energy",))["energy"]
    print(fm[0, 0, 2], ((em - ep) / (2 * ds[0, 0, 2])).item())
PY
```

`force_mag` has shape `(F, N, 3)` in eV/μB and its validity array
has shape `(F, N)`. Compare the selected row with the three prediction
columns of `result.fm.out`. For periodic data, set `pbc=True` and
supply `cell` in Å. Keep the same type order for all atom-indexed arrays.

The last two values compare the predicted Ni z magnetic force to
`[E(S − δ) − E(S + δ)] / (2δ)`. Check that they agree at the
calculation's precision. Vary the step if roundoff dominates.
An opposite sign suggests a gradient in place of a force. For a
non-SOC model also try a common rotation of all moments at fixed
coordinates. Energy should stay fixed and the magnetic forces should
rotate with the moments.

## Try virtual sites

Use the same real atoms, moment vectors and loss. Supply an SE-A
model in place of the DPA4C preset, and save its outputs separately.

```sh
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("spin.json").read_text())
cfg["model"] = {
    "type_map": ["Ni", "O"],
    "spin": {"scheme": "deepspin", "use_spin": ["Ni"], "virtual_scale": 0.314},
    "descriptor": {
        "type": "se_e2_a", "rcut": 4.0, "rcut_smth": 3.5, "sel": [4, 4],
        "neuron": [8, 16], "axis_neuron": 4, "env_protection": 1e-6, "seed": 1
    },
    "fitting_net": {"type": "ener", "neuron": [16, 16], "seed": 2}
}
cfg["training"].update(save_ckpt="virtual/model.ckpt", disp_file="virtual.out")
Path("virtual.json").write_text(json.dumps(cfg, indent=2))
PY
dp train virtual.json -o virtual.out.json &&
dp test -m virtual/model.ckpt-2.pt -s check -d virtual/check
```

Check the same single comparable Ni row in `virtual/check.fm.out`.
Repeat the energy difference with `virtual/model.ckpt-2.pt` to check
the virtual-site derivative.

The model places a virtual site at `r + virtual_scale × S`. The scale
in Å/μB may be a scalar, one value per type, or one per magnetic type
in type-map order. Supply only physical atoms. New DeepSpin models default
to `env_protection` of 1e-6 Å. A positive offset avoids division by zero
when a zero moment places a virtual site on its parent.

When initializing or fine-tuning with your own descriptor settings, an
omitted offset follows the matching DeepSpin descriptor in the source
checkpoint. This includes zero in some v3 checkpoints. Set a positive
offset explicitly if your data include coincident sites. Changing the
offset can change the predictions. In a hybrid, a child value (including
zero) takes precedence over the parent value, and both take precedence
over the checkpoint.

SE-A duplicates its per-type neighbor limits for virtual types.
For mixed-type descriptors allow for the extra neighbors in `sel`.
Choose capacities from representative structures and moment magnitudes,
including periodic images. The small quotas above serve the dimer only.

## Compare with LAMMPS

Use a LAMMPS build with the SPIN package and `atom_style spin`.
Native `dpa4spin` requires `units metal`. On one MPI rank, enable an atom
map with `atom_modify map yes` before `read_data`. For virtual sites, use
`deepspin`. To compare a single point in metal units, multiply the
Python magnetic force by `|S|/ℏ` to obtain the LAMMPS spin field
in ps⁻¹. At zero moment the field is zero for a finite magnetic force.

```sh
dp skills read deepmd-model references/reference-energies.md
dp skills read deepmd-freeze
dp skills read deepmd-lammps references/commands-and-workflow.md
```
