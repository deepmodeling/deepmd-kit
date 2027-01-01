# Calibrate the energy reference

Use `dp change-bias` when the energy offset between a checkpoint and a reference dataset depends on composition.
A constant per-type offset shifts the total energy by the number of atoms of each type times its offset.
At fixed composition this shift has zero coordinate and strain derivatives. It cannot correct errors in forces or virials.

## Fit a residual

After training, run these commands from the `water/` directory created by the {ref}`quickstart <water-example>`.

```bash
dp test -m model.ckpt-2.pt -s datasets/water/tiny &&
dp change-bias model.ckpt-2.pt -s datasets/water/tiny --mode change -o calibrated.pt &&
dp test -m calibrated.pt -s datasets/water/tiny
```

`dp change-bias` reports the residual fit and writes `calibrated.pt`. Compare the energy RMSE per atom over the same two frames.
In the CPU example with `quickstart/dpa4c.json`, it falls from about 0.286 eV to 0.00524 eV. The force RMSE stays at about 0.859 eV/Å.
This example reuses training frames to demonstrate the operation. Use separate calibration and validation sets to estimate transfer accuracy.

Use a source checkpoint (`.pt`). For a multi-task checkpoint, supply `--task` with a [stored name or alias](../selection/inspect.md).
Pass a directory containing labeled NPY systems or LMDB datasets with `-s`, or list their paths one per line with `-f`.
The default fit uses all selected frames, including [NPY frame copies](../../data/system.md#inputs-and-labels).
For `dp change-bias`, `-n` limits the frames per NPY system or per LMDB group of compatible atom counts and indexed labels.
The adjusted `.pt` contains model weights without optimizer or sampling progress.
[Freeze](../../freeze/freeze.md) the calibrated checkpoint again for deployment.

## Choose what to fit

For total-energy labels alone, let $C_{ft}$ count atoms of type $t$ in frame $f$, $b_t$ be the current bias in eV and $E_f$ the complete prediction, including the bias.
The least-squares targets differ.

| Operation                 | Fitted quantity                                                                                                                                          |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--mode change` (default) | Fit $C\,\Delta b$ to $E^{\rm ref}-E$ and add $\Delta b$ to $b$. Use this for a trained potential, including analytical or [tabulated](pairtab.md) terms. |
| `--mode set`              | Fit $C\,b$ to the labels $E^{\rm ref}$ directly. The learned and analytical contributions remain in the resulting prediction.                            |
| `-b`, `--bias-value`      | Replace the stored biases with the given values in eV, one per type in `type_map` order. No dataset is required.                                         |

Atomic labels in `atom_ener.npy` take precedence for each observed type, even if training omitted the atomic energy loss.
For those types, `change` adds the mean atomic residual to the existing bias and `set` replaces the bias with the mean atomic label.
To fit composition offsets alone, use a separate calibration dataset with only frame energies.

With `--bias-value`, supply the final biases even when the mode is `change`. For example, to raise a stored bias of −8 eV by 0.1 eV, supply −7.9 eV for that type.

Only a data fit with `--mode set` recalculates the normalization of fitting inputs such as `fparam` and `aparam`. A selected task keeps the input statistics it shares with other tasks. For a [fixed reciprocal grid](long-range.md), this mode also sets missing bounds from the sampled cells. It leaves existing bounds unchanged. Recheck forces and virials as well as energies after calibration.

For water with only frame energies, the fit determines $b_{\rm O}+2b_{\rm H}$ per molecule. Independent elemental references require independent compositions or known offsets.
Both data fits can change biases fixed during training by `preset_out_bias`. With `vacuum_ref`, changing the bias also changes the isolated-atom energy. Verify any prescribed references after calibration.
