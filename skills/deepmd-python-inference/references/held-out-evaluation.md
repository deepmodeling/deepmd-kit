# Measure error on independent data

Select checkpoints on validation data. Reserve complete trajectories,
source families or independent systems for the final test. Neighboring
frames from one trajectory can be highly correlated. Define the required
observables and acceptable errors for the intended application before
opening the test set.

## Run every system

Start in a directory containing the chosen checkpoint `selected.pt` and
a labeled system `held_out/system_000/`. Substitute your own names. Check
the model task, units, reference method, energy zero, element names and
boundary conditions against the labels. For the file layout and required
conditions, read `dp skills read deepmd-data`.

```bash
mkdir -p details
mkdir details/selected || exit 1
dp test -m selected.pt -s held_out/system_000 -n 0 -d details/selected/system_000
```

The command uses a fresh directory to protect existing results. For each
additional system repeat the `dp test` line with a distinct prefix, such
as `details/selected/system_001`. Suffixes are replaced, so `run.0` and
`run.1` would both produce `run.e.out`. Record the model checksum, task,
system list, command, exit status and log. Give each model and task
a separate output directory.

Use one data source per command. The default `-n 0` evaluates all frames.
A positive `-n` limits each system, or each atom-count group in a mixed-size
LMDB. For a reproducible sample add `--shuffle-test --rand-seed 7`.
Omit shuffling when matching details to input frames.

| Option                    | Data source                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `-s held_out`             | Recursively discover DeePMD systems, including LMDB. Check for unintended training data under the same root. |
| `-f systems.txt`          | Read one system path per line in the given order. Avoid duplicates.                                          |
| `--train-data input.json` | Use the training systems from the input.                                                                     |
| `--valid-data input.json` | Use the configured validation systems. Run from the original training directory for relative paths.          |

For a multi-task checkpoint, use `dp show selected.pt model-branch` and
pass `--task NAME` to `dp test`. With a multi-task input, this selects
both the model and the data. To compare different tasks, specify
`--task MODEL_NAME --data-task DATA_NAME` and verify the quantities and
units match. With a single-task export and a multi-task input, use only
`--data-task DATA_NAME`.

## Reproduce the report on the water example

After `dp skills read deepmd-train` through the restart, run in `water/`.
These two training frames check file layout and arithmetic.

```bash
mkdir check && dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 0 -d check/tiny
```

Compare the logged frame count with the sum of the lengths of all
`set.*/coord.npy` arrays. The following check assumes fixed types, no
padding, no magnetic moments, and energy and force labels for every frame.
To check the independent example above, change `system` and `prefix` to
`held_out/system_000` and `details/selected/system_000`.

```python
from pathlib import Path

import numpy as np

system = Path("datasets/water/tiny")
prefix = "check/tiny"
n = len((system / "type.raw").read_text().split())
b = sum(len(np.load(p, mmap_mode="r")) for p in system.glob("set.*/coord.npy"))
e = np.loadtxt(prefix + ".e.out", ndmin=2)
ea = np.loadtxt(prefix + ".e_peratom.out", ndmin=2)
f = np.loadtxt(prefix + ".f.out", ndmin=2)
assert b > 0 and e.shape == ea.shape == (b, 2) and f.shape == (b * n, 6)
assert np.isfinite(e).all() and np.isfinite(ea).all() and np.isfinite(f).all()
np.testing.assert_allclose(ea, e / n)

force_error = (f[:, 3:] - f[:, :3]).reshape(b, n, 3)
print("Energy RMSE (eV/atom)", np.sqrt(np.mean((ea[:, 1] - ea[:, 0]) ** 2)))
print("Force RMSE (eV/Å)", np.sqrt(np.mean(force_error**2)))
idx = np.unravel_index(np.abs(force_error).argmax(), force_error.shape)
print("Worst frame, atom, axis, signed error (eV/Å)", *idx, force_error[idx])
```

Expect two energy rows, 384 force rows and 1152 force components. The
RMSE is about 0.286 eV/atom and 0.859 eV/Å. The largest force component
error is about +3.52 eV/Å at frame 1, atom 37, axis 1 (`y`), counting
from zero. Keep the unrounded values for comparisons.

## Interpret the detail files

Each row starts with the reference columns followed by the predictions.
Energy-model files combine systems in processing order. For mixed-size
LMDB, groups appear in increasing order of atom count.

| Suffix                     | Quantity                                            | Rows and columns                                          |
| -------------------------- | --------------------------------------------------- | --------------------------------------------------------- |
| `.e.out`, `.e_peratom.out` | Total energy in eV, energy per real atom in eV/atom | One row per frame, two columns                            |
| `.f.out`                   | Force in eV/Å                                       | One row per atom slot, two `x y z` triples in input order |
| `.v.out`, `.v_peratom.out` | Virial in eV, virial per real atom in eV/atom       | One row per frame, two nine-component tensors             |
| `.s.out`                   | Stress in eV/Å³ for periodic frames                 | Same axes as the virial                                   |

Use `xx xy xz yx yy yz zx zy zz` for each tensor. Tensile-positive stress
equals the negative virial divided by absolute cell volume. A singular
cell has undefined stress. Stress and virial errors require periodic
frames with virial labels. For symmetric labels use `--symm-virial`
to compare half the sum of each matrix and its transpose. This affects
details and errors and is off by default.

A missing reference appears as `NaN`. Water has no virial labels, so the
first nine columns of `.v.out` are `NaN` even though the prediction is
finite. Check which labels the data actually contain before excluding
rows. Keep measured zeros. Reject unexpected non-finite labels and
predictions. In mixed systems, remove type `-1` slots from force details
using the original per-frame types. Use `.e_peratom.out` directly for
variable atom counts. The `--atomic` option requires `atom_ener` labels
and checks individual model contributions. For spin models use `.fr.out`
and `.fm.out` as described in `dp skills read deepmd-interactions references/spin.md`.

## Diagnose and report

- For each observable, pool absolute errors for MAE and squared errors
  for RMSE. Divide each sum by its own valid component count, then take
  the square root for RMSE. Normalize extensive quantities per frame
  before pooling per-atom errors. The final summary pools observations
  across systems. Report unavailable labels separately.
- Report each system and the pooled data with units, counts, MAE, RMSE,
  worst components and reference spread (`std(ddof=0)`). On parity plots
  put reference on the horizontal axis and prediction on the vertical,
  with equal scales and a diagonal line. Investigate offsets and outliers
  against the original frames before accepting the model.
- Large errors on training data call for checks of element order, force
  sign, label convergence, charge states and energy references. For errors
  concentrated at high density, compare `dp neighbor-stat` at the model
  cutoff with the quotas of a bounded descriptor. Full-neighborhood
  models such as DPA4C retain all eligible neighbors inside the cutoff.
- If only held-out errors are high, compare composition, temperature,
  density and close contacts with the training set. To prioritize more
  reference calculations, read
  `dp skills read deepmd-python-inference references/model-deviation.md`.
