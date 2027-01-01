# Fit atomic and total densities of states

Run the [DPA4C Nano input](input.json) from `examples/`. Fit a silicon
spectrum and check the atomic sum on one of the 11 training frames.
After two training steps, spectral values can still be negative.

<!-- dos -->

```bash
dp train properties/dos/input.json -o dos.out.json &&
dp test -m dos/model.ckpt-2.pt -s datasets/silicon -n 1 -a -d dos/check
```

<!-- /dos -->

Errors use the units of the stored spectra. The spectral units and energy
grid are undocumented, so compare bins by index.

The model sums the 32 atomic spectra at each of 250 energy bins. The
reference spectra do not satisfy this sum exactly. For example, in the
first frame at bin 75 (counting from 1), the atomic labels sum to 10.0187
and the total label is 7.660. This input gives both losses unit weight,
so the fit must trade off the two errors.

| Reference      | Test output            | Data rows |
| -------------- | ---------------------- | --------- |
| `dos.npy`      | `dos/check.dos.out.0`  | 250       |
| `atom_dos.npy` | `dos/check.ados.out.0` | 8,000     |

Each row pairs the reference with its prediction. The `-a` option adds
the atomic comparison. Each block of 250 atomic rows follows the bin
order for one atom. Sum the predicted values in row 75 of each block
and compare the result with the prediction in row 75 of the total spectrum.
