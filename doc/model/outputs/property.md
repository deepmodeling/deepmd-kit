# Fit invariant frame properties

Use `property` for one or more scalar quantities per configuration. Each
component must be unchanged by rotating the system. A list of orbital energies
fits this definition. Use a [tensor model](tensor.md)
for the three Cartesian components of a dipole.

## Choose the reduction and labels

Set `model.fitting_net.type` and `loss.type` to `property`. Choose one
reduction for all `task_dim` components. For atomic contributions $p_i$ and
$N$ included atoms, the frame prediction is

| `model.fitting_net.intensive` | Prediction     | Example                   |
| ----------------------------- | -------------- | ------------------------- |
| `true`                        | $\sum_i p_i/N$ | Band gap                  |
| `false` (default)             | $\sum_i p_i$   | Total number of electrons |

Provide the **frame value** in both cases. Set `property_name` to the file
stem and store `set.*/{property_name}.npy` with shape `(nframes, task_dim)`.
Keep the same units and column order across all systems. A single scalar
still needs one value per frame.

The DPA4.5 Nano example in `examples/properties/bands` uses the QM9 data
with `property_name` set to `band_prop`, `task_dim` set to 3 and `intensive`
set to `true`. Each row contains the highest occupied orbital energy, the
lowest unoccupied orbital energy and the gap, in that order. The gap is
the second energy minus the first, up to rounding. The model fits these
three labels independently, so check this relation on predictions too.

When using a [DPA4 or DPA4.5](../representations/dpa4.md#presets) or [DPA4C](../representations/dpa4c.md#presets)
preset, put `fitting_net` alongside `preset` in `model`. The property head
replaces the preset's energy fitting settings.

## Interpret the objective

The model scales and shifts the atomic outputs using statistics estimated
from the training data. By default `distinguish_types` is `true`, with
separate output statistics for each type. Set it to `false` to share them.

Use `loss.loss_func` to choose the objective and `loss.metric` to select
diagnostics in `bands.out`. For extensive quantities the training loss
and diagnostics first divide each prediction and label by the frame's atom
count. Intensive properties already describe one frame and require no
additional atom-count normalization.

The `mae` and `mse` objectives sum absolute and squared residuals,
respectively. `rmse` takes the square root of the mean squared residual.
The default `smooth_mae` sums a smooth absolute error. For a positive
`beta` the penalty is $e^2/(2\beta)$ for $|e|<\beta$ and
$|e|-\beta/2$ otherwise. A zero `beta` gives the absolute error.
The `mape` option averages $|(y-\hat y)/(y+10^{-3})|$ for labels $y$
and predictions $\hat y$. The offset is in label units, so check the scale
of small or negative targets before using this option.

## Check a prediction

Run from a fresh copy of `examples/` in the source tree.

```bash
dp train properties/bands/input.json -o bands.out.json
dp test -m bands/model.ckpt-2.pt -s datasets/qm9/bands/validation -n 1 -d bands/check
```

`bands/check.property.out.0` contains one row per component, with the label
followed by the prediction. The three rows follow the column order of
`band_prop.npy`. The test compares the frame values in the original label
units, including for extensive properties.
