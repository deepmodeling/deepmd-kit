# Fit dipoles and polarizabilities

Use a descriptor with directional features, such as `se_e2_a`, to make
the prediction rotate with the molecule. The model sums the site
contributions to form a frame tensor. Use one unit system and origin
convention across all labels. Common choices are e·Å for dipole and
Å³ for polarizability expressed as a volume.

| Fitting type | Frame label          | Site label                  | Component order            |
| ------------ | -------------------- | --------------------------- | -------------------------- |
| `dipole`     | `dipole.npy`         | `atomic_dipole.npy`         | x y z                      |
| `polar`      | `polarizability.npy` | `atomic_polarizability.npy` | xx xy xz yx yy yz zx zy zz |

Training, validation and `dp test` look for `atom_dipole.npy` or
`atom_polarizability.npy` first in each set. If absent, they read
the corresponding `atomic_` file in the table. Use only one spelling
per label in an LMDB record.

For C components, store frame labels with shape `(F, C)` and site labels
with shape `(F, N*C)`. Include both triangles of the symmetric matrix.
The polar head's `fit_diag` option restricts the internal coefficients.
The Cartesian output still has nine entries, including off-diagonal terms.

## Choose sites and supervision

Run the preparation block in `dp skills read deepmd-properties`. Choose
`kind = "dipole"` or `kind = "polar"` in the block below. Repeat in a
fresh directory to try the other model.

```bash
python - <<'PY' &&
import json
from pathlib import Path
import numpy as np

kind = "dipole"
if kind == "dipole":
    field = "dipole"
    frame = np.array([[0.5, 0.7, 0.], [0.6, 0.7, 0.]])
else:
    field = "polarizability"
    frame = np.array([
        [1.4, 0.1, 0., 0.1, 1.5, 0., 0., 0., 1.2],
        [1.5, 0.12, 0., 0.12, 1.5, 0., 0., 0., 1.2],
    ])
sites = np.zeros((2, 3, frame.shape[1]))
sites[:, 0] = frame
data = Path("molecule/set.000")
np.save(data / f"{field}.npy", frame)
np.save(data / f"atomic_{field}.npy", sites.reshape(len(frame), -1))
config = json.loads(Path("base.json").read_text())
config["model"] = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "se_e2_a", "rcut": 4.0, "rcut_smth": 3.5,
        "sel": [2, 2], "neuron": [8, 16], "axis_neuron": 4, "seed": 1,
    },
    "atom_exclude_types": [1],
    "fitting_net": {"type": kind, "neuron": [16, 16], "seed": 2},
}
config["loss"] = {"type": "tensor", "pref": 1, "pref_atomic": 1}
Path("tensor.json").write_text(json.dumps(config, indent=2))
PY
dp train tensor.json &&
dp test -m model.ckpt-2.pt -s molecule -d frame &&
dp test -m model.ckpt-2.pt -s molecule -a -d sites
```

With `type_map` set to `["O", "H"]`, `atom_exclude_types: [1]` assigns
the entire tensor to oxygen. Hydrogen still influences the environment.
Keep all three sites in the atomic labels and fill the excluded rows
with zeros. For contributions on every type omit `atom_exclude_types`.

Supply both `pref` (frame) and `pref_atomic` (site) under `loss`. Set
each unused term to zero and keep at least one positive. A run can mix
systems with frame labels and systems with site labels. The loss uses
available labels. A missing term can show `nan` for its diagnostic on
that batch. To weight sites set `loss.enable_atomic_weight` to true and
supply `atom_weight.npy` or `atomic_weight.npy` with one value per atom
per frame. The first file takes precedence. The weight
multiplies the residual before squaring. Missing weights default to one.

The frame term fits totals. Its training RMSE diagnostic divides each
frame's residual by its included site count. The two tests request
different references. Run each test for which you have labels.
Inspect both rows in `frame.dipole.out` or `frame.polar.out`. With
`-a`, `sites.dipole.out` or `sites.polar.out` has one row per input
slot. Check that only the oxygen in each frame is marked `compared`.

If your test labels contain only selected atoms, use `--train-data`
or `--valid-data` with the original training JSON. The data task
identifies the elements in the compact rows. Without this selection,
supply all real atoms or the full slot array.

## Check the full atom axis and frame sum

```bash
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

xyz = np.load("molecule/set.000/coord.npy").reshape(2, 3, 3)
frames = AtomicFrames(xyz, [0, 1, 1], type_map=("O", "H"))
with infer.open_session("model.ckpt-2.pt") as session:
    name = session.output_kind
    total = "global_" + name
    result = session.predict(frames, outputs=(name, total))
    print(result[name].shape, result[total].shape)
    np.testing.assert_array_equal(result.valid(name), [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(result[name][:, 0], result[total], atol=1e-7)
PY
```

Expect `(2, 3, 3)` for `dipole` and `(2, 3)` for `global_dipole`.
For `polar` and `global_polar` the last axis becomes a `(3, 3)` matrix.
Check symmetry. For a rotation matrix Q, rotating coordinates and any
cell vectors should rotate a dipole to Qμ and a polarizability to QαQᵀ.

Where supported, request `dipole_force` and `dipole_virial` for the
negative coordinate and strain derivatives of the frame dipole. Their
shapes are `(F, 3, N, 3)` and `(F, 3, 3, 3)`. The first axis after the
frame indexes the dipole component. For dipoles in e·Å these derivatives
have units of e and e·Å respectively.
