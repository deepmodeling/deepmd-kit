# Predict electron density at grid points

Use `density` to predict one scalar $\rho(\mathbf r)$ at each supplied
Cartesian point $\mathbf r$. The points may follow a regular mesh or an
arbitrary list. To predict electron counts on individual atoms instead,
see [atomic populations](population.md).

## Keep the grid separate from the atoms

Add two arrays to each `set.*` directory of the [atomic system](../../data/system.md).

| File          | Shape                 | Contents                            |
| ------------- | --------------------- | ----------------------------------- |
| `grid.npy`    | `(nframes, ngrid, 3)` | Cartesian query points in Å         |
| `density.npy` | `(nframes, ngrid, 1)` | Density at the corresponding points |

Use a positive `ngrid` that is constant within a system. Keep frames with
different grid sizes in separate training batches. Use consistent density
units throughout the dataset, for example electrons per Å³. Predictions
use the label units.

Use a descriptor with a bounded neighborhood, such as DPA-2. Reserve the
last entry of `model.type_map` for a grid type such as `X`. Keep only atoms
in `type.raw` and `coord.npy`. Each grid point gathers neighboring atoms
without acting as a neighbor itself. For a per-type `sel` list, set the last
entry to zero. A positive `env_protection` keeps inverse distances finite
when a query coincides with an atom.

## Fit point values

Set `model.fitting_net.type` to `density` and `loss.type` to `grid_density`.
The fitting network accepts frame parameters. Omit `numb_aparam` because
a query point has no corresponding atom.

The loss averages squared errors over the included points in each frame,
then averages the frame means. A point with no neighbors still counts.
Excluded points and frames with no included points do not.

Provide `density.npy` in every training and validation system. Set at
least one of `start_pref_d` and `limit_pref_d` to a positive value.

The loss imposes no positivity or integrated electron count constraint.
To check the total electron count, integrate the predicted values using
the quadrature weights for your grid.

## Check the QM9 example

From a fresh copy of the source `examples/` directory, run the [density fit and validation](/examples/properties/density/README.md).

The test reports MAE and RMSE over included grid points in the units of
`density.npy`. The example has 24 atoms and 125 points per frame. The file
`density/check.density.out` has 625 rows, one per frame and query point.

## Predict on a grid

From the same directory, evaluate all five validation frames. The atom types
in this system already follow the model's element order.

```python
from pathlib import Path

import numpy as np

from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

system = Path("datasets/qm9/density/validation")
data = system / "set.000"
types = np.loadtxt(system / "type.raw", dtype=int)
coord = np.load(data / "coord.npy")
cell = np.load(data / "box.npy")
grid = np.load(data / "grid.npy")
frames = AtomicFrames(
    coord.reshape(-1, len(types), 3),
    types,
    pbc=True,
    cell=cell.reshape(-1, 3, 3),
    conditions={"grid": grid},
)
with infer.open_session("density/model.ckpt-2.pt") as session:
    result = session.predict(frames, outputs=("density",))
print(result["density"].shape)
```

The result has shape `(nframes, ngrid)`, here `(5, 125)`, in the supplied
point order. Select valid points with `result.valid("density")`.
