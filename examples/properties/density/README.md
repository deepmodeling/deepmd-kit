# Predict electron density on a grid

Run the [DPA-2 input](input.json) from `examples/`. It fits densities
on 20 QM9 frames. Check one of the five validation frames.

```bash
dp train properties/density/input.json -o density.out.json
dp test -m density/model.ckpt-2.pt -s datasets/qm9/density/validation -n 1 -d density/check
```

Each frame has 24 atoms and 125 query points. The last model type, `X`,
marks the query points. Only atoms contribute as neighbors. In `set.000`,
`grid.npy` has shape `(nframes, 125, 3)` in Å and `density.npy` has shape
`(nframes, 125, 1)` in the same point order.

Check that `density/check.density.out.0` contains 125 data rows, each
with a reference density and a prediction. The test reports errors in
the density label units.
