---
name: deepmd-simulation
description: Check energy, forces and stress, label trajectories or run dynamics with ASE, dpdata, NVALCHEMI, i-PI, the C and C++ SDK or Node.js.
---

# Check a potential in a simulation client

Choose a client for the water example. All six use the same CPU
`model.pt2`. Only the first three need the reference predictions below.

| Client and task                         | Additional files in `water/`                     | Guide                     |
| --------------------------------------- | ------------------------------------------------ | ------------------------- |
| ASE single points, relaxation, dynamics | `deployment/lammps/water.lmp`, `water-check.npz` | `references/ase.md`       |
| dpdata trajectory labeling              | `datasets/water/tiny/`, `water-check.npz`        | `references/dpdata.md`    |
| NVALCHEMI batched simulations           | `water-check.npz`                                | `references/nvalchemi.md` |
| i-PI socket-based dynamics              | `deployment/ipi/`                                | `references/ipi.md`       |
| C and C++ applications                  | `deployment/native/`                             | `references/sdk.md`       |
| Node.js applications                    | `deployment/native/predict.cjs`                  | `references/nodejs.md`    |

To open a guide, pass its path to `dp skills read`. For ASE run

```sh
dp skills read deepmd-simulation references/ase.md
```

For LAMMPS, MPI and Kokkos, use `dp skills read lammps-deepmd`.
For installation and target-specific export, use `dp skills read deepmd-install`
and `dp skills read deepmd-freeze`.

## Start with a known structure

Start in `water/` with the matching CPU export `model.pt2`. If you have
only the checkpoint, follow “Predict one frame in Python” and “Export
and check the first frame” in `quickstart/README.md` with `DEVICE=cpu`.
From scratch, use a fresh directory and follow “Train the potential”,
“Check the checkpoint”, “Predict one frame in Python” and “Export and
check the first frame” in the printed guide.

```sh
dp skills example water &&
cd water &&
cat quickstart/README.md
```

The C, C++ and Node.js examples use one water molecule. The other
clients use the 192-atom periodic cell.

## Prepare water-check.npz for ASE, dpdata and NVALCHEMI

Run in `water/` with `model.ckpt-2.pt` and `datasets/water/tiny/` from
the same training run. Save both frames and the checkpoint predictions
in a fresh file. Reuse it across these three clients.

```sh
export DEVICE=cpu
python - <<'PY'
from pathlib import Path

import numpy as np
from deepmd.infer import DeepPot

data = Path("datasets/water/tiny")
xyz = np.load(data / "set.000/coord.npy").reshape(2, -1, 3)
cell = np.load(data / "set.000/box.npy").astype(float).reshape(2, 3, 3)
types = np.loadtxt(data / "type.raw", dtype=int)
with DeepPot("model.ckpt-2.pt") as model:
    assert model.get_type_map() == (data / "type_map.raw").read_text().split()
    symbols = np.asarray(model.get_type_map())[types]
    energy, forces, virial = model.eval(xyz, cell, types)
w = virial.reshape(-1, 3, 3)
volume = np.abs(np.linalg.det(cell))[:, None, None]
stress = -(w + w.transpose(0, 2, 1)) / (2 * volume)
with open("water-check.npz", "xb") as out:
    np.savez(out, xyz=xyz, cell=cell, symbols=symbols, energy=energy.ravel(),
             forces=forces, virial=w, stress=stress)
print(energy.ravel(), forces[0, 0], w[0])
PY
```

The first total energy is about −29888.07 eV. Compare all force components
in eV/Å in the same atom order and the full virial in eV. ASE and NVALCHEMI
report tensile-positive stress in eV/Å³, computed above from the symmetric
part of the virial and the cell volume. The absolute tolerances in these
checks apply to this small single-precision example.

For your own model, check the selected task, device, boundary conditions,
element order and any extra inputs on the same structure before dynamics.
Validate accuracy on independent data with `dp skills read deepmd-python-inference`.
Two training steps only exercise the interfaces.
