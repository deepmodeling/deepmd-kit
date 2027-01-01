# Predict electron density at Cartesian grid points

Provide atoms and query points separately. Use a bounded local descriptor
such as `se_e2_a` or DPA-2. Reserve the final entry in `model.type_map`
for a non-element such as `X`. Keep only real atoms in `type.raw` and
`coord.npy`. A query point gathers neighboring atoms and never supplies
neighbors to other queries. For per-type neighbor capacities, give the
grid type zero slots. Use a positive `env_protection` to keep inverse
distances finite even when a query coincides with an atom.

| File in each `set.*` | Shape       | Meaning                                                       |
| -------------------- | ----------- | ------------------------------------------------------------- |
| `grid.npy`           | `(F, G, 3)` | Cartesian query positions in Å                                |
| `density.npy`        | `(F, G, 1)` | Density in the same point order, for example electrons per Å³ |

G is the positive number of query points per frame. Keep G fixed within
a system and a batch. Separate systems by grid size. For periodic data,
use the same Cartesian convention for cell vectors, atoms and points.
Keep the density units consistent. The model accepts frame parameters.
Omit atomic parameters and external neighbor lists for grid queries.

## Train and check the point order

Run the preparation block in `dp skills read deepmd-properties` first.
This example has three atoms and four points. The first point coincides
with oxygen. The last lies beyond the cutoff of every atom.

```bash
python - <<'PY' &&
import json
from pathlib import Path
import numpy as np

data = Path("molecule/set.000")
points = np.array([[0., 0., 0.], [0.3, 0., 0.], [0., 0.5, 0.], [10., 10., 10.]])
rho = np.array([[2., 1., 0.3, 0.], [2., 1.1, 0.3, 0.]])
np.save(data / "grid.npy", np.stack([points, points]))
np.save(data / "density.npy", rho[..., None])
config = json.loads(Path("base.json").read_text())
config["model"] = {
    "type_map": ["O", "H", "X"],
    "descriptor": {
        "type": "se_e2_a", "rcut": 4.0, "rcut_smth": 3.5,
        "sel": [2, 2, 0], "neuron": [8, 16], "axis_neuron": 4,
        "env_protection": 0.1, "seed": 1,
    },
    "fitting_net": {"type": "density", "neuron": [16, 16], "seed": 2},
}
config["loss"] = {"type": "grid_density"}
Path("density.json").write_text(json.dumps(config, indent=2))
PY
dp train density.json &&
dp test -m model.ckpt-2.pt -s molecule -n 1 -d check
```

The four data rows in `check.density.out.0` should pair the reference
values 2, 1, 0.3 and 0 with predictions. A point with no neighbors is
still valid, even if its label is zero.

```bash
python - <<'PY'
import numpy as np
from deepmd.infer import DeepDensity

xyz = np.load("molecule/set.000/coord.npy").reshape(2, 3, 3)
grid = np.load("molecule/set.000/grid.npy")
types = [0, 1, 1]
with DeepDensity("model.ckpt-2.pt") as model:
    full = model.eval(xyz, None, types, grid, grid_batch_size=None)
    order = np.array([2, 0, 3, 1])
    queries = grid.copy()
    queries[1] = grid[1, order]
    result = model.predict(xyz, None, types, grid=queries, atomic=True, grid_batch_size=2)
    rho, mask = result["density"], result["mask"]
    assert rho.shape == mask.shape == (2, 4)
    inverse = np.argsort(order)
    rho = np.stack([rho[0], rho[1, inverse]])
    mask = np.stack([mask[0], mask[1, inverse]])
    assert mask.all() and np.isfinite(rho).all()
    np.testing.assert_allclose(rho, full, rtol=1e-6, atol=1e-7)
PY
```

The chunked call permutes only the second frame's queries. Restore the
input order, check that every point is valid and compare the densities.

`eval` returns one array with shape `(F, G)`. For a single frame you can
pass grid coordinates with shape `(G, 3)`. For multiple frames supply the
full frame axis, even for identical grids. Lower `grid_batch_size` from
the default 4096 to limit points per frame in one call. The result keeps
the input order. Use `rho[mask.astype(bool)]` to select
included points. Apply the same mask to the references. An excluded
query type removes its points from comparison.

## Interpret the errors

Set `start_pref_d` and `limit_pref_d` in `loss` to weight density
supervision. Both default to 1. When either is active, every training
and validation system needs `density.npy`. The loss averages squared
errors over valid points within each frame, then over populated frames.
`dp test` pools valid points, so larger grids contribute more to its
reported errors.

Check the sign and total electron count independently. For a complete
uniform periodic mesh, multiply the sum of predicted values by the cell
volume divided by G. For nonuniform points use the appropriate integration
weights. The four arbitrary points in this example have no integration
weights and cannot establish the total electron count.
