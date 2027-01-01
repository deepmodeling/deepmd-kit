# Test a model against reference data

Use `dp test` with a training checkpoint (`.pt`) or a [frozen model](../freeze/freeze.md) (`.pte` or `.pt2`). To assess generalization, use [systems](../data/system.md) excluded from training with consistent units, element names and energy references.

## Check one frame

From the `water` directory of the {ref}`water example <water-example>`, test the checkpoint and the compiled package on the same first frame.

```sh
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1 -d checkpoint
dp test -m model.pt2 -s datasets/water/tiny -n 1 -d frozen
```

Check for one frame in each report and compare the results with the {ref}`CPU reference errors <water-rmse>`. The two-step model uses these frames for training, so the numbers only check the workflow. The example has no virial labels. To compare all predicted components, including the virial, run the checkpoint prediction and [export check](../inference/python.md#check-the-export) from `water/` in order in the same Python session.

Portable NumPy models can evaluate energy labels and write energy details. Use a checkpoint or an exported program for datasets with force or virial labels.

## Select systems, frames and tasks

Use one data source per command. Supply the [input fields](../inference/python.md#supply-model-conditions) required by the model.

| Option                                          | Data source                                               |
| ----------------------------------------------- | --------------------------------------------------------- |
| `-s datasets/water/tiny`                        | One system or a directory to search recursively           |
| `-f systems.txt`                                | A text file with one system path per line                 |
| `--train-data quickstart/dpa4c.json`            | Training systems from a configuration                     |
| `--valid-data` followed by a configuration path | Validation systems from a configuration that defines them |

A directory search finds NumPy and LMDB systems. For [HDF5](../data/data-conv.md#hdf5), pass the file or group explicitly, for example `-s 'converted/water.hdf5#/H2O'`. List individual paths in `systems.txt` to combine formats. Check the reported paths and frame counts against your selection.

Run configuration-based tests from the same working directory as `dp train`. The configuration supplies paths. Batch filters such as `"filter:128"` and sampling probabilities do not apply. When comparing with [full validation](../train/tensorboard.md#select-a-checkpoint-using-the-full-validation-set), check the frame selection and energy definition. Even with `--valid-data`, `dp test` uses the ordinary model energy and ignores the loss's [atomic coefficients](../model/outputs/energy.md#weighted-sums-of-atomic-energies).

Omit `-n` or use `-n 0` to test all frames. A positive limit applies per system. In LMDB it applies separately to each [stored frame width](../data/data-conv.md#write-frame-records), including padding.

For example, two LMDB frames with energy and force labels and types `[0, 1, -1]` and `[0, 1, 1]` both have three slots. In that order, `-n 1 -d sample` writes one energy row and three force rows for the first frame. Only the first two atoms count toward the force error. The energy error per atom uses a divisor of two.

Use `--shuffle-test --rand-seed 7` to sample frames reproducibly. For NumPy and HDF5, shuffling also applies the [frame copy counts](../data/system.md#inputs-and-labels). Keep periodic and nonperiodic data in separate systems.

For a [multi-task model](../train/multi-task-training.md), use `--task` with the checkpoint task name or alias. With a multi-task training or validation configuration, use `--data-task` to select a different data task. If omitted, the data selection follows `--task`. A single-head export already fixes the model task, so only the data need selection.

## Interpret energy and force errors

Mean absolute error (MAE) averages absolute residuals. Root mean square error (RMSE) takes the square root of the mean of squared residuals. Each quantity uses its own labeled samples. The summary pools labeled samples across systems except for atomic energy errors, which appear only in individual system reports.

- Energy errors use frame totals in eV. For `Energy RMSE/Natoms`, each residual is divided by the frame's real atom count before squaring. The same rule applies to the virial per atom.
- Force errors pool the three Cartesian components of all real atoms in eV/Å. A padded slot with type `-1` contributes no components. For [spin models](../model/outputs/spin.md), magnetic force errors use the model's magnetic-site mask.
- For non-spin models with `atom_pref` labels, the additional weighted force errors divide by the sum of the component weights. Each atom's weight applies to all three components. The [weighted force loss](../model/outputs/energy.md#relative-and-weighted-forces) uses a different normalization.
- Use `--atomic` for an energy model only when atomic energy labels (`atom_ener`) are available.
- Atomic energy, DOS and property errors include only real atoms with valid model outputs. Per-atom errors for the frame DOS divide by the number of all real atoms.

## Read the detail files

With `-d frozen`, the reference columns come first, followed by the predictions. Use distinct prefixes without filename extensions. For example, `run.A` and `run.B` both produce `run.e.out`.

| File                   | One row per | Columns                                               |
| ---------------------- | ----------- | ----------------------------------------------------- |
| `frozen.e.out`         | Frame       | Reference and predicted total energy                  |
| `frozen.e_peratom.out` | Frame       | The same two totals divided by the real atom count    |
| `frozen.f.out`         | Atom slot   | Reference $x,y,z$ force, then predicted $x,y,z$ force |
| `frozen.v.out`         | Frame       | Nine reference and nine predicted virial components   |
| `frozen.v_peratom.out` | Frame       | The same components divided by the real atom count    |

The water example gives one energy row and 192 force rows per command. Check column 2 of each energy file and columns 4–6 of each force file to compare predictions. Restrict error plots to labeled rows and real atoms. Missing reference labels are reported as `NaN`. A measured zero remains a valid label. Frames with no real atoms have undefined per-atom values.

Energy-model detail files combine systems in processing order. For mixed-size LMDB data, groups appear in increasing order of stored frame width. Within a group, unshuffled frames follow input order. For spin models, `.fr.out` contains spatial forces and `.fm.out` contains magnetic forces on sites selected by the model, including predictions without reference labels.

## Evaluate stress

Only periodic frames with virial labels contribute to virial errors in eV and stress errors in eV/Å³. For isolated frames, the virial reference columns contain `NaN` even if labels are present.

Supply a nonsingular cell for every periodic frame. A singular cell can stop neighbor construction before evaluation. For stress, `dp test` uses $\sigma=-\Xi/V$, where $\Xi$ is the virial and $V$ is the absolute cell volume. Positive stress denotes tension.

For periodic systems, `-d frozen` writes stress to `frozen.s.out`. The water example has nine `NaN` reference entries followed by nine predicted components. The virial and stress files use `xx xy xz yx yy yz zx zy zz` for each tensor. All nine components count in the errors.

For symmetric virial labels, pass `--symm-virial` to compare $(\Xi+\Xi^\mathsf{T})/2$ and the corresponding stress. The option applies to energy and spin-energy models. It affects both metrics and detail files. The log reports that the symmetric parts are being compared. The detail file headers include `symm_v=1`. The option is off by default, independently of training settings.

## Test other outputs

The selected model determines the labels and units used by `dp test`. Supply the corresponding [tensor](../model/outputs/tensor.md), [density of states](../model/outputs/dos.md), [property](../model/outputs/property.md), [electron density](../model/outputs/density.md) or [population](../model/outputs/population.md) data. For electron density, each reference value corresponds to a grid point. For populations, the two channels correspond to a selected atom.

## Evaluate descriptors

To [extract features](../inference/embedding.md) without labels, use `dp eval-desc` for descriptors alone or `dp embed` for descriptors and fitting features.

See the [command reference](../cli.rst) for all evaluation options.
