# Train and export a water potential

Train DPA4C Nano for two steps on the CPU, repeat the second step from a
checkpoint and compare predictions before and after export. This example
checks the workflow. Use a larger training set and independent validation
before running molecular dynamics.

## Get the example

With DeePMD-kit installed, start in a writable directory without a `water/`
subdirectory. The example runs offline.

<!-- water-get -->

```bash
dp skills example water &&
cd water
```

<!-- /water-get -->

Alternatively, use a writable copy of `examples/` from a source checkout.
Keep the directory containing `quickstart/`, `datasets/` and `deployment/`
as your working directory. If you have already trained the model there,
skip to [Check the checkpoint](#check-the-checkpoint).

## Train the potential

The `dpa4c-nano-v20261111` preset uses single-precision weights and includes
all neighbors within the cutoff. Training computes model statistics
without a preliminary neighbor survey.

`datasets/water/tiny/` contains the first two periodic frames from
`examples/datasets/water/train/0/set.000` with coordinates wrapped into
the cell. Each frame has 64 oxygen atoms (type 0), 128 hydrogen atoms
(type 1), positions and cell vectors in Å, a total energy in eV and
forces in eV/Å. There are no virial labels.

<!-- water-train -->

```bash
export DEVICE=cpu
dp train quickstart/dpa4c.json
```

<!-- /water-train -->

Each step uses one frame. Check for steps 1 and 2 in `lcurve.out` and
the two checkpoints `model.ckpt-1.pt` and `model.ckpt-2.pt`. The resolved
input is in `out.json`.

## Resume from step 1

Repeat the second update in a separate copy. The subshell leaves the
uninterrupted run and its curve intact.

<!-- water-restart -->

```bash
(
    first="$PWD/model.ckpt-1.pt" &&
    mkdir ../replay &&
    cd ../replay &&
    dp skills example water &&
    cd water &&
    DEVICE=cpu dp train quickstart/dpa4c.json --restart "$first"
)
```

<!-- /water-restart -->

The two-step budget includes the completed step. Compare the losses at
step 2 in `lcurve.out` and `../replay/water/lcurve.out`.

## Check the checkpoint

<!-- water-test -->

```bash
dp show model.ckpt-2.pt type-map
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

<!-- /water-test -->

Check that the type map is `['O', 'H']` and the test reports one frame.
The learning curve measures the batch before each update. The test uses
the saved weights after step 2. For the first training frame on the CPU,
expect the following approximate root mean square errors (RMSE).

<!-- water-rmse -->

| Quantity        | RMSE      |
| --------------- | --------- |
| Energy per atom | 0.29 eV   |
| Force component | 0.89 eV/Å |

<!-- /water-rmse -->

## Predict one frame in Python

Evaluate `model.ckpt-2.pt` directly in Python without freezing it first.
The slice `[:1]` selects the first frame of `datasets/water/tiny` while
retaining the frame axis.

<!-- water-predict -->

```python
from pathlib import Path

import numpy as np

from deepmd.infer import DeepPot

system = Path("datasets/water/tiny")
coord = np.load(system / "set.000/coord.npy")[:1].reshape(1, -1, 3)
cell = np.load(system / "set.000/box.npy")[:1]
atype = np.loadtxt(system / "type.raw", dtype=int)
type_map = (system / "type_map.raw").read_text().split()

with DeepPot("model.ckpt-2.pt") as model:
    assert model.get_type_map() == type_map == ["O", "H"]
    energy, force, virial = model.eval(coord, cell, atype)

print(energy.shape, force.shape, virial.shape)
print(energy[0, 0], force[0, 0], virial[0, 0])
```

<!-- /water-predict -->

The first line gives the shapes `(1, 1) (1, 192, 3) (1, 9)`.

<!-- water-prediction -->

For the CPU example, expect a total energy near −29888.07 eV, a force on
the first oxygen near `[0.097875, -0.072738, -0.014458]` eV/Å and a virial
xx component near −71.12 eV.

<!-- /water-prediction -->

To request energy alone on a checkpoint without differentiating for forces
or virial, call `model.predict(coord, cell, atype, output="energy")`.

## Export and check the first frame

Keep `model.ckpt-2.pt` for further training. Freezing a CPU package
requires a C++ compiler and can take several minutes. If you already
exported this checkpoint to `model.pt2`, skip `dp freeze`.

<!-- water-freeze -->

```bash
dp freeze -c model.ckpt-2.pt -o model.pt2 &&
dp test -m model.pt2 -s datasets/water/tiny -n 1
```

<!-- /water-freeze -->

Compare the first frame's energy and force errors with the CPU table.
The water data have no virial labels. Run the Python block in
[Predict one frame in Python](#predict-one-frame-in-python) and the block
below in one session to compare total energy, all 576 force components and
all nine virial components between `model.pt2` and `model.ckpt-2.pt`.
The absolute tolerances for this single-precision model are in eV for
energy and virial and in eV/Å for forces. Each line reports the largest
absolute difference for one quantity.

<!-- water-check -->

```python
with DeepPot("model.pt2") as model:
    assert model.get_type_map() == type_map
    exported = model.eval(coord, cell, atype)

tolerances = {"energy": 1e-4, "force": 1e-5, "virial": 1e-4}
for name, actual, expected in zip(
    tolerances, exported, (energy, force, virial), strict=True
):
    assert np.isfinite(actual).all() and np.isfinite(expected).all(), name
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=tolerances[name], err_msg=name
    )
    print(name, np.max(np.abs(actual - expected)))
```

<!-- /water-check -->

## Check the same frame in LAMMPS

With the DeePMD pair style available in LAMMPS, run a zero-velocity static
evaluation that writes a matching log and ID-sorted force dump.

```bash
lmp -var tag cpu -log cpu.log -in deployment/lammps/in.lammps
```

`deployment/lammps/water.lmp` stores the first frame in the same atom order.
The line `pair_coeff * * O H` maps LAMMPS types 1 and 2 to oxygen and
hydrogen. With `units metal`, check that step 0 in `cpu.log` reports 192
atoms and `PotEng` agrees with the Python total energy in eV.

To check the cell, atom IDs, types, coordinates, total energy, all 576
force components and the six global pressure-derived virial components
against `DeepPot("model.pt2")`, run the packaged comparison script.

```bash
dp skills read lammps-deepmd assets/check_water.py > check_water.py
python check_water.py model.pt2 cpu
```

The six global pressure components cannot verify the off-diagonal transpose
of an asymmetric nine-component per-atom virial; see
`dp skills read lammps-deepmd references/commands-and-workflow.md` for
per-atom centroid stress checks.

For other clients, see the [C and C++ examples](../deployment/native/README.md),
[i-PI simulation](../deployment/ipi/README.md) and
`dp skills read deepmd-simulation` for ASE, dpdata, NVALCHEMI and Node.js.

## Compare model inputs

Run each alternative once in the same directory. Each writes a separate
resolved input, learning curve and checkpoint directory. Save previous
results before repeating any run.

<!-- water-compare -->

```bash
dp train quickstart/dpa4c_explicit.json -o dpa4c_explicit.out.json
dp train quickstart/dpa4.5.json -o dpa4.5.out.json
```

<!-- /water-compare -->

The explicit DPA4C input defines the descriptor and fitting network
without a preset. Compare `model.type_map`, `model.descriptor` and
`model.fitting_net` in `dpa4c_explicit.out.json` and `out.json`. They
should agree. Compare losses in `dpa4c_explicit.out` and `lcurve.out`
by step number, since the restart repeats step 2. The explicit run saves
`dpa4c_explicit/model.ckpt-2.pt`.

The `dpa4.5-nano-v20261111` preset uses the same frames and type order.
Check for two steps in `dpa4.5.out` and the checkpoint
`dpa4.5/model.ckpt-2.pt`.
