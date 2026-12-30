# Electron density on a grid

This page describes the [grid-density inputs and data](../../examples/density/README.md). Training and prediction for this task are unavailable in the command-line and Python inference interfaces.

## Data format

Store two additional arrays in each `set.*` directory alongside the [atomic configuration](../data/system.md).

| File          | Shape                 | Contents                                      |
| ------------- | --------------------- | --------------------------------------------- |
| `grid.npy`    | `(nframes, ngrid, 3)` | Cartesian grid coordinates in Å               |
| `density.npy` | `(nframes, ngrid, 1)` | Reference electron density at each grid point |

All frames of one system share a positive `ngrid`, independent of the number of atoms. Reserve the last entry of `type_map` for grid points. A grid point queries nearby real atoms and never appears as a neighbor. For a per-type `sel` list, set the last entry to zero. A positive `env_protection`, for example `0.1`, regularizes inverse distances when a grid point coincides with an atom.

## Fitting network and loss

The `density` fitting network consumes features centered on grid points, which have no atomic parameters. Leave `numb_aparam` at zero. The `grid_density` loss compares predicted and reference densities with equal weight per grid point.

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

## Output format

The `DeepDensity.eval` result is an array with shape `(nframes, ngrid)` in the input grid order. The `grid_batch_size` parameter specifies the number of grid points per chunk (default 4096). `None` denotes a single chunk containing the whole grid.
