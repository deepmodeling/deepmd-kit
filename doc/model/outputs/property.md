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
lowest unoccupied orbital energy and the gap, in that order. The three
outputs share a fitting network. Check the predicted gap against the
difference between the second and first predicted energies. The loss
does not enforce this identity. The bundled `band_prop.npy` has no
documented unit. Verify the unit before comparing with [QM9 gaps in eV](../../dpa_adapt/overview.md).

When using a {ref}`model preset <model-presets>`, put `fitting_net`
alongside `preset` in `model`. Setting `fitting_net.type` to `property`
replaces the preset's energy fitting settings.

## Interpret the objective

With frame labels the model fits an offset for each atom type by default.
Set `distinguish_types` to `false` for a common offset. In both cases the
residual scale of each output component is shared across types.

Use `loss.loss_func` to choose the objective and `loss.metric` to select
diagnostics in `bands.out`. For extensive properties the training loss
and diagnostics divide each prediction and label by the number of included
atoms in that frame. Intensive properties require no further normalization
by atom count. A frame without contributing atoms has no defined
mean. Its label contributes neither a loss nor a diagnostic count for
an averaged property.

The `mae`, `mse` and `smooth_mae` objectives sum penalties over the batch
and all components. Their diagnostics report means.
The `mae` penalty is the absolute residual and `mse` uses its
square. The `rmse` objective takes the square root of the mean squared
residual.

For the default `smooth_mae` and positive `beta`, a residual $e$ incurs
$e^2/(2\beta)$ for $|e|<\beta$ and $|e|-\beta/2$ otherwise. A zero `beta`
gives the absolute error.

The `mape` option averages $|(y-\hat y)/(y+10^{-3})|$ for labels $y$
and predictions $\hat y$. The denominator is zero at $y=-0.001$ after
any atom-count normalization. Use `mae` if labels can reach or approach
this value.

## Check a prediction

From a fresh copy of the source `examples/` directory, run the [molecular property example](/examples/properties/bands/README.md).

Check the 80 rows in `bands/check.property.out`. Each pairs three labels
with predictions in the column order of `band_prop.npy`. The test
compares frame values in the original label units, including for extensive
properties.
