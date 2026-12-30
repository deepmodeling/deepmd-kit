# Train and export a water potential

Train DPA4C Nano for two steps on the CPU, repeat the second step from a
checkpoint and check the same water configuration in Python and LAMMPS.
This example checks the workflow. Use a larger training set and independent
validation before running molecular dynamics.

## Get the example

With DeePMD-kit installed, start in a writable directory without a `water/`
subdirectory. The example runs offline.

```sh
dp skills example water
cd water
```

For a source checkout, use a fresh copy of `examples/` as the working
directory instead. Run all commands from the directory that contains
`quickstart/`, `datasets/` and `deployment/`.

## Train and resume

The Nano presets use complete neighborhoods. They need no preliminary
neighbor survey or special flag. Training still computes the input and
output statistics needed by the model.

`datasets/water/tiny/` contains the first two periodic frames of the
repository's `examples/datasets/water/train/0/set.000` with coordinates
wrapped into the cell. Each frame has 64 oxygen atoms (type 0) and 128
hydrogen atoms (type 1), positions in Å, a total energy in eV and forces
in eV/Å. There are no virial labels.

```sh
export DEVICE=cpu
dp train quickstart/dpa4c.json
dp train quickstart/dpa4c.json --restart model.ckpt-1.pt
```

The first training run writes `model.ckpt-1.pt` and `model.ckpt-2.pt`.
The restart restores step 1 and repeats step 2, replacing `model.ckpt-2.pt`.
Check that the last two rows of `lcurve.out` report step 2 with matching losses.

## Export and check the first frame

Freezing a `.pt2` model requires a C++ compiler and can take several minutes.

```sh
dp freeze -c model.ckpt-2.pt -o model.pt2
dp test -m model.pt2 -s datasets/water/tiny -n 1
```

Expect an energy RMSE of about 0.29 eV per atom and a force RMSE of about
0.89 eV/Å on this training frame.

Compare the total energy, all force components and the nine virial components
from the checkpoint and the exported model. The absolute tolerances below
apply to this example with single-precision weights.

```python
from pathlib import Path

import numpy as np
from deepmd.infer import DeepPot

data = Path("datasets/water/tiny")
coord = np.load(data / "set.000/coord.npy")[:1]
box = np.load(data / "set.000/box.npy")[:1]
types = np.loadtxt(data / "type.raw", dtype=int)
with DeepPot("model.ckpt-2.pt") as checkpoint, DeepPot("model.pt2") as archive:
    reference = checkpoint.eval(coord, box, types)
    prediction = archive.eval(coord, box, types)

tolerances = (1e-4, 1e-5, 1e-4)
for actual, expected, atol in zip(prediction, reference, tolerances, strict=True):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)

energy, force, virial = prediction
print(energy.item(), force[0, 0], virial[0, 0])
```

Expect a total energy near −29888.07 eV, a force on the first oxygen near
`[0.09787, -0.07274, -0.01446]` eV/Å and a virial xx component near −71.12 eV.

## Check the same frame in LAMMPS

With the DeePMD pair style available in LAMMPS, run a single energy and
force evaluation without advancing the atoms.

```sh
lmp -in deployment/lammps/in.lammps
```

`deployment/lammps/water.lmp` stores the first frame in the same atom order.
The line `pair_coeff * * O H` maps LAMMPS types 1 and 2 to oxygen and
hydrogen. With `units metal`, check that step 0 reports 192 atoms and
`PotEng` agrees with the Python total energy in eV.

## Compare model definitions

Use a fresh copy of the example for each run. Keep the same water data and
type order. Choose one of the following inputs.

- `dp train quickstart/dpa4.5.json -o dpa4.5.out.json` selects DPA4.5 Nano.
  Check for two steps in `dpa4.5.out` and the checkpoint
  `dpa4.5/model.ckpt-2.pt`.
- `dp train quickstart/dpa4c_explicit.json -o dpa4c_explicit.out.json` specifies
  the DPA4C descriptor and energy fitting network without a preset.
  Check that `dpa4c_explicit.out` reproduces the DPA4C Nano training losses.
  The second checkpoint is `dpa4c_explicit/model.ckpt-2.pt`.
