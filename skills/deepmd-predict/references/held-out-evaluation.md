# Test a model against reference data

Run `dp test` from a directory containing the selected `.pt` checkpoint
and the systems to evaluate. A compatible `.pt2` package can also be
tested for the outputs it provides. Use an independent test set to
assess accuracy. Keep entire trajectories or related structures together
when splitting data so neighboring frames do not cross the split.

## Select systems, frames and tasks

Check the model task, units, reference method, energy zero, element
mapping and required input conditions. Use `dp skills read deepmd-data`
for the NPY and DeePMD LMDB formats. To test all systems under `held_out/`
and write a report to the terminal, run

```bash
dp test -m selected.pt -s held_out
```

Choose one of the following sources. Relative paths, including those
inside a training JSON file, start at the directory where you run the
command. With no source option, the search starts in that directory.

| Option                    | Data source                                                       |
| ------------------------- | ----------------------------------------------------------------- |
| `-s held_out`             | One NPY system, an LMDB directory or a tree to search recursively |
| `-f systems.txt`          | One recursive search root per nonempty line, in order             |
| `--train-data input.json` | The training systems in a JSON input                              |
| `--valid-data input.json` | The validation systems in a JSON input                            |

Check the paths and frame counts in the report. Each occurrence of a
source contributes every original frame once, in storage order. If `systems.txt` lists
`held_out` and then `held_out/water`, the latter system contributes twice.
The same search rules apply to `dp embed -f` and `dp change-bias -f`. NPY frames continue across
`set.*` directories. LMDB frames follow numeric keys, even when the
number of atom slots changes between frames.

The JSON options select systems only. Training probabilities, batch
sizes, distance filters, copy counts and validation limits do not affect
the test. For example, `numb_copy` values of `[2, 0]` give the first
frame two copies in full validation. The independent test evaluates
both original frames. A frame excluded from scoring by `frame_mask`
still counts toward the number of frames read. The reported number of frames can therefore
exceed the number of comparable energies.

For a named checkpoint, inspect `dp show selected.pt --json` and choose a
name or alias with `--task`. Omitting the name requires a unique `Default`,
even for a single named task. When both checkpoint and JSON have named
tasks, the same selection must resolve to the same task in both. A
deployment package already fixes its task. To evaluate one model task
on another task's data, add `--data-task`. This changes only the selected
data. See `dp skills read deepmd-train references/multitask.md` for a
worked example.

## Read the detail files

Use `-d` with a prefix in a fresh output directory. From the directory
containing `selected.pt` and `held_out/system_000/`, run

```bash
mkdir -p details && mkdir details/selected &&
dp test -m selected.pt -s held_out/system_000 -d details/selected/system_000
```

The command appends the quantity suffix to the complete prefix. For
example, `run.A` and `run.B` give `run.A.e.out` and `run.B.e.out`.
Record the model, task, system list, command and exit status. Give each
model and task a separate directory.

For an energy model, use the headers to identify the reference
(`data_`) and prediction (`pred_`) components. Match rows by source,
original frame and, for forces, the original atom slot. Keep measured
zeros. Exclude missing references and invalid positions from the error
calculation. A prediction can exist without a reference. In the detail files,
`observed` marks a recorded label, `valid` marks a defined prediction
and `compared` identifies the rows included in the comparison.

| Suffix                     | Quantity                                            | Rows                   |
| -------------------------- | --------------------------------------------------- | ---------------------- |
| `.e.out`, `.e_peratom.out` | Total energy in eV, energy per real atom in eV/atom | One per frame          |
| `.f.out`                   | Force in eV/Å, in x, y, z order                     | One per atom slot      |
| `.v.out`, `.v_peratom.out` | Virial in eV, virial per real atom in eV/atom       | One per frame          |
| `.s.out`                   | Stress in eV/Å³                                     | One per periodic frame |

For example, two labeled frames with types `[0, 1, -1]` and `[0, 1]`
give two energy rows and five force rows. The slot with type `-1` has
no atom. The force error covers 12 components and both energy errors
per atom use a divisor of two.

## Read the report in Python

Use `infer.evaluate_dataset` to inspect each source and the pooled
metrics before rounding. For example, run this from the `water/` directory
after training the CPU model.

```python
from deepmd import infer

report = infer.evaluate_dataset("model.ckpt-2.pt", "datasets/water/tiny", device="cpu")
print(report.task, report.data_task)
for source in report.sources:
    print(source.occurrence, source.source, source.frames)
for name, metric in report.metrics.items():
    print(name, metric.value, metric.unit, metric.weight)
```

Check for one source with two frames. Each metric's `weight` is its
effective denominator. For `rmse_f` this example has 1,152 components.
For a validation split, replace the system path with
`infer.DatasetSplit("input.json", "validation")` in a directory containing
the input and its data. Use `task=` and `data_task=` for named selections.

## Interpret energy and force errors

For each quantity, use positions with a measured reference, a valid
model result and permission to score the frame. Sum the absolute
residuals for mean absolute error (MAE) and squared residuals for root
mean square error (RMSE). Divide each sum by its own valid component
count, then take the square root for RMSE. Pool sums and counts across
sources before this calculation. An empty comparison has no error value.

- The energy residual is predicted minus reference total energy. For
  the per-atom error, divide each frame's residual by its number of real
  atoms before pooling. Skip that normalization for empty frames. The
  independent test uses the ordinary model energy even if the training
  loss applies atomic coefficients.
- Force errors count three components per real atom. With `atom_pref`,
  a nonmagnetic model also reports a weighted error. Apply each atom's
  weight to its three absolute or squared residuals and divide by three
  times the sum of the weights. All-zero weights leave this error
  undefined. Magnetic forces use only magnetic sites and have units
  of eV/μB.
- Use `--atomic` with `atom_ener` labels to compare individual atomic
  energy contributions. The option also adds atomic comparisons for
  properties and spectra. For dipoles and polarizabilities it selects
  site tensors in place of total tensors.
- A full energy Hessian for N real atoms contributes `(3N)²` ordered
  entries. Electron density counts valid grid points, and populations
  count two channels per valid site. Check the units and channel order
  against the data with `dp skills read deepmd-properties`.

## Evaluate stress

Only periodic frames with virial labels contribute to virial and
stress errors. Stress is the negative total virial divided by absolute
cell volume, with tension positive. Supply a nonsingular periodic cell.
Virial and stress use nine components in `xx xy xz yx yy yz zx zy zz`
order. With `--symm-virial`, both reference and prediction are averaged
with their transposes before comparison. All nine components still
count. This choice is independent of the training settings.

## Reproduce the water report

Start in `water/` after the two CPU updates in `quickstart/README.md`.
If `details.e.out` and `details.f.out` already come from this checkpoint,
run only the second command.

```bash
dp test -m model.ckpt-2.pt -s datasets/water/tiny -d details &&
python quickstart/check_predictions.py
```

Expect two energy rows and 384 force rows in the original frame and atom
order. For energy RMSE per atom, divide each of the two total energy
residuals by 192, then take the root mean square in eV/atom. For forces,
sum the squared residuals of all 1,152 components, divide by 1,152 and
take the square root in eV/Å. Compare the recomputed errors with the
report to its printed precision.

These two frames were used for training. They have no virial labels.
To check a matching CPU export, run
`python quickstart/check_predictions.py --deployed model.pt2`. Compare
the energy, all forces and all nine predicted virial components on each
frame directly. Matching errors against labels alone can hide different
predictions.

## Diagnose unexpected errors

Check the largest discrepancies against the original frame, atom and
component. Consistent offsets in total energy can indicate a different
reference zero. For large force errors, check the element order, sign,
electronic state and reference convergence. At high density, compare
`dp neighbor-stat` at the model cutoff with the neighbor limits of a
bounded descriptor.

If only held-out errors are high, compare composition, temperature,
density and close contacts with the training set. To prioritize more
reference calculations, read
`dp skills read deepmd-predict references/model-deviation.md`.
