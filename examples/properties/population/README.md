# Fit electron populations on titanium dioxide

Run the [DPA4C Nano input](input.json) from `examples/`. Evaluate one of
the 50 training frames.

<!-- population -->

```bash
dp train properties/population/input.json -o population.out.json &&
dp test -m population/model.ckpt-2.pt -s datasets/tio2 -n 1 -d population/check
```

<!-- /population -->

The only training label is `atomic_population.npy`. Each frame has shape
`(288, 2)` and contains the α and β populations in electrons. Their
difference α − β gives the local spin population.

In all 50 frames, `aparam.npy` assigns 1 to Ti atom 75 (zero-based) and
0 to every other atom. This Ti atom has the largest reference spin
population in every frame. The model predicts populations given this
site, so you must supply the site marker independently at prediction time.

Check that `population/check.population.out` has 288 data rows. Each row
gives the reference α and β populations followed by the two predictions.
Inspect row 76 for the marked Ti atom. The two-step model can predict
negative populations, so use this run only to check the inputs and outputs.
