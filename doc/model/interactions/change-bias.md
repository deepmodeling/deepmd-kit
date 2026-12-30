# Calibrate the energy reference

Use `dp change-bias` when the energy offset between a checkpoint and a reference dataset depends on composition.
A constant per-type offset shifts the total energy by the number of atoms of each type times its offset.
At fixed composition this shift has zero coordinate and strain derivatives. It cannot correct errors in forces or virials.

## Fit a residual

After training, run these commands from the `water/` directory created by the {ref}`quickstart <water-example>`.

```bash
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 2
dp change-bias model.ckpt-2.pt -s datasets/water/tiny --mode change -o calibrated.pt
dp test -m calibrated.pt -s datasets/water/tiny -n 2
```

The command reports the original and fitted biases in type order and writes a separate checkpoint.
Compare the energy RMSE per atom over both frames before and after fitting.
In the CPU example with `quickstart/dpa4c.json`, it falls from about 0.286 eV to 0.00524 eV. The force RMSE stays at about 0.859 eV/Å.
This example reuses training frames to demonstrate the operation. Use separate calibration and validation sets to estimate transfer accuracy.

The input must be a training checkpoint (`.pt`). For a multi-task checkpoint, supply `--task` with a [stored name or alias](../selection/inspect.md).
By default the fit uses all frames. Use `-n` to limit the number per system.
[Freeze](../../freeze/freeze.md) the calibrated checkpoint again for deployment.

## Choose what to fit

For total-energy labels, let $C_{ft}$ count atoms of type $t$ in frame $f$, $b_t$ be the current bias in eV and $E_f$ the complete prediction, including the bias.
The least-squares targets differ.

| Operation                 | Fitted quantity                                                                                                                                          |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--mode change` (default) | Fit $C\,\Delta b$ to $E^{\rm ref}-E$ and add $\Delta b$ to $b$. Use this for a trained potential, including analytical or [tabulated](pairtab.md) terms. |
| `--mode set`              | Fit $C\,b$ to the labels $E^{\rm ref}$ directly. The learned and analytical contributions remain in the resulting prediction.                            |
| `-b`                      | Assign one absolute energy in eV per type, in `type_map` order. No dataset is required.                                                                  |

With only water stoichiometries, a fit determines $b_{\rm O}+2b_{\rm H}$ per molecule. Independent elemental references require independent compositions or known offsets.
For a model with `vacuum_ref`, changing the bias also changes the isolated-atom energy. Verify any prescribed references after calibration.
