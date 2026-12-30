# Fit atomic and total densities of states

Run the [DPA4C Nano input](input.json) from `examples/`. Fit a silicon
spectrum and check one of the 11 training frames.

```bash
dp train properties/dos/input.json -o dos.out.json
dp test -m dos/model.ckpt-2.pt -s datasets/silicon -n 1 -a -d dos/check
```

Each of the 32 atoms contributes 250 values in a common energy-bin order.
The model sums these contributions at each bin. The `ados` and `dos` weights
enable both sets of labels.

| Reference      | Test output            | Data rows |
| -------------- | ---------------------- | --------- |
| `dos.npy`      | `dos/check.dos.out.0`  | 250       |
| `atom_dos.npy` | `dos/check.ados.out.0` | 8,000     |

Each row pairs the reference with its prediction. The `-a` option adds
the atomic comparison.
