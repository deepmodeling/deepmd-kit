# Electron density on a grid

Predict the electron density at specified Cartesian coordinates. Use the
[QM9 example](../../examples/density/README.md) to train a model and evaluate
it on a separate validation set.

```bash
cd examples/density/dpa2
dp train input.json
dp test -m model.ckpt.pt -s ../dataset/qm9/C7H15NO_val -d validation
```

The test reports MAE and RMSE over grid points. Each frame has a detail
file, starting with `validation.density.out.0`. The two columns give the
reference and predicted density at each point.

## Data format

Store two additional arrays in each `set.*` directory alongside the [atomic configuration](../data/system.md).

| File          | Shape                 | Contents                                      |
| ------------- | --------------------- | --------------------------------------------- |
| `grid.npy`    | `(nframes, ngrid, 3)` | Cartesian grid coordinates in Å               |
| `density.npy` | `(nframes, ngrid, 1)` | Reference electron density at each grid point |

All frames in a system share a positive `ngrid`, independent of the number
of atoms. Supply only atoms in `coord.npy` and `type.raw`. Reserve the last
entry of the model's `type_map` for a non-element grid type, for example `X`.

Use a descriptor with a bounded neighborhood, such as in the [DPA-2
input](../../examples/density/dpa2/input.json). A grid point queries nearby
atoms and never appears as a neighbor. For a per-type `sel` list, set the
last entry to zero. A positive `env_protection`, for example `0.1`, regularizes
inverse distances when a grid point coincides with an atom.

## Fitting network and loss

Set `fitting_net.type` to `density` and omit `numb_aparam`. The network
can use frame parameters. The `grid_density` loss averages the squared
error over valid grid points in each frame, then over frames.

```json
{
  "model": {
    "fitting_net": {
      "type": "density",
      "neuron": [
        120,
        120,
        120
      ],
      "resnet_dt": true,
      "seed": 1
    }
  },
  "loss": {
    "type": "grid_density",
    "start_pref_d": 1.0,
    "limit_pref_d": 1.0
  }
}
```

The initial and limiting weights are `start_pref_d` and `limit_pref_d`. Whenever either is nonzero, every training and validation system needs `density.npy`. With both weights zero, the loss omits the term and the file is optional. The squared error has no quadrature weights, integrated-charge constraint or positivity constraint.

## Predict on a grid

Use the [Python input conventions](../inference/python.md) for coordinates,
cells and atom types. Pass `grid` with shape `(nframes, ngrid, 3)`, or
`(ngrid, 3)` for one frame. The model builds the neighborhoods for these
points. Use the default neighbor search and omit `neighbor_list`.

```python
from pathlib import Path

import numpy as np

from deepmd.infer.deep_density import DeepDensity

system = Path("../dataset/qm9/C7H15NO_val")
data = system / "set.000"
atype = np.loadtxt(system / "type.raw", dtype=int)
coord = np.load(data / "coord.npy")
cell = np.load(data / "box.npy")
grid = np.load(data / "grid.npy")
with DeepDensity("model.ckpt.pt") as model:
    density = model.eval(coord, cell, atype, grid, grid_batch_size=4096)
```

The result has shape `(nframes, ngrid)` in the input grid order,
`(5, 125)` in this example. The default chunk size is 4096 points per
frame. Use `grid_batch_size=None` to process the whole grid at once.
