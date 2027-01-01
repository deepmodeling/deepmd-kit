# Predict electron density on a grid

Run the [DPA-2 input](input.json) from `examples/`. The 20 training frames
and five validation frames use the same molecule, geometry and cell.
The training set contains 2,500 grid points and the validation set contains
625 other points on that molecule. Train for two single-frame updates,
then check all five validation frames.

```bash
dp train properties/density/input.json -o density.out.json &&
dp test -m density/model.ckpt-2.pt -s datasets/qm9/density/validation -d density/check
```

Each frame has 24 atoms and 125 query points. The data use indices 4–7
for O, C, H and N, respectively. Keep all names from `type_map.raw` in
the model type map, including unused elements. Reserve the last model
entry `X` for query points. Only atoms contribute as neighbors.

In `set.000`, `grid.npy` has shape `(nframes, 125, 3)` in Å and
`density.npy` has shape `(nframes, 125, 1)` in the same point order.
Keep the cell when predicting. Points near a boundary can have neighbors
in periodic images. The labels include small negative values in both
splits. Preserve them when comparing against the reference.

Check `density/check.density.out` for 125 rows per frame, giving 625
comparisons in total. The dataset does not specify
a physical unit for density. Predictions, MAE and RMSE use the same units
as the labels in `density.npy`, without conversion.
