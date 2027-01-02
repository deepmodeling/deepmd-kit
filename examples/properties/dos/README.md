# Fit atomic and total densities of states

Run the [DPA4C Nano input](input.json) from `examples/`. Fit a silicon
spectrum and check the atomic sum on all 11 training frames.
After two training steps, spectral values can still be negative.

```bash
dp train properties/dos/input.json -o dos.out.json &&
dp test -m dos/model.ckpt-2.pt -s datasets/silicon -a -d dos/check
```

Errors use the units of the stored spectra. The spectral units and energy
grid are undocumented, so compare bins by index.

The model sums the 32 atomic spectra at each of 250 energy bins. The
reference spectra do not satisfy this sum exactly. For example, in the
first frame at bin 75 (counting from 1), the atomic labels sum to 10.0187
and the total label is 7.660. This input gives both losses unit weight,
so the fit must trade off the two errors.

Check `dos/check.dos.out` for 11 frame rows with 250 reference and
prediction pairs per row. The `-a` option adds `dos/check.ados.out` with
352 rows, one for each atom in each frame. For the first frame, sum
the predictions for bin 75 over the 32 atoms. Compare the result with
the prediction for the same bin in the total spectrum.
