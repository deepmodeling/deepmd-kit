# Fit electron populations on titanium dioxide

Run the [DPA4C Nano input](input.json) from `examples/`. Evaluate one of
the 50 training frames.

```bash
dp train properties/population/input.json -o population.out.json
dp test -m population/model.ckpt-2.pt -s datasets/tio2 -n 1 -d population/check
```

`aparam.npy` supplies one input per atom. Each frame of
`atomic_population.npy` has shape `(288, 2)` and contains the α and β
populations in electrons. Their difference gives the local spin population.

Check that `population/check.population.out` has 288 data rows. Each row
gives the reference α and β populations followed by the two predictions.
