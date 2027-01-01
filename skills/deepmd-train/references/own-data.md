# Fit your own systems and select a checkpoint

## Prepare the split

Choose the observables and tolerances that matter for the target calculation.
Hold out entire trajectories or structure families for validation. Reserve
a separate test set for the final comparison. Adjacent frames often have
nearly identical environments and can make a random split look too easy.

Use `dp skills read deepmd-data` to prepare systems. This example assumes
a training system and a validation system with total energy in eV and
forces in eV/Å. Confirm their element names, Cartesian coordinates in Å,
periodicity, label shapes and frame order. Retain real zero values and
omit missing labels. A periodic frame needs its own cell. When joining
calculations, check the electronic state and energy reference of each
collection. Inconsistent references can require separate tasks.

## Generate a short input

Start in an empty directory and use the installed template.

```bash
dp skills example water &&
cd water
```

Run the following block from `water`. Replace `data/train` and `data/valid`
with paths to your systems, absolute or relative to `water`, and set
`type_map` to your ordered element names. Cover the elements in the
selected frames. For NPY, keep each `type_map.raw` in source order.
Check `type.raw` for fixed systems and `real_atom_types.npy` for per-frame
types. For LMDB, check the `atom_types` in each record.
For DPA4.5 use `quickstart/dpa4.5.json` as the template. For charged
or open-shell molecules, follow `dp skills read deepmd-data references/molecules.md`
before training.

```bash
python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
cfg["model"]["type_map"] = ["O", "H"]
train = cfg["training"]
train["training_data"] = {"systems": ["data/train"], "batch_size": 1}
train["validation_data"] = {
    "systems": ["data/valid"], "batch_size": 1, "numb_btch": 1
}
train.update(numb_steps=4, disp_freq=1, save_freq=2,
             disp_file="lcurve.out", save_ckpt="model.ckpt")
cfg["validating"] = {
    "full_validation": True, "full_val_start": 0, "validation_freq": 2,
    "validation_metric": "F:RMSE", "save_best": True, "max_best_ckpt": 1
}
with Path("trial.json").open("x") as stream:
    json.dump(cfg, stream, indent=2)
PY
```

Both templates include all eligible neighbors within the cutoff.
Omit `sel`. Training skips the preliminary neighbor scan and still
uses training data for normalization and energy reference fitting.
To check distances independently, read `dp skills read deepmd-data`.

The template keeps constant unit weights for energies and forces.
For energy labels alone, set both `loss.start_pref_f` and
`loss.limit_pref_f` to zero and choose `E:RMSE` for `validation_metric`.
For forces alone, set both energy weights to zero. Forces constrain energy
differences through derivatives and leave the constant energy offset
undetermined. For virial labels or other loss choices, read
`dp skills read deepmd-train references/optimization.md`.

Full validation scans the entire validation set twice in this trial.
For large data, use a representative validation subset for the trial
or omit `validating` to use sampled validation alone. Without validation
systems, omit both `training.validation_data` and `validating` and
defer checkpoint selection until you have held-out data.

## Inspect the trial

```bash
DEVICE=cpu dp train trial.json -o trial.out.json &&
cat lcurve.out
```

Check the training summary for system paths, atom counts, batches,
sampling probabilities and `pbc` flags. Inspect `trial.out.json` for
the model, active losses, optimizer and schedule. Keep the input with
the resolved settings. For a local field reference, run
`dp doc-train-input --out-type json_schema`.

Check steps 1–4 in `lcurve.out`. The `_trn` columns report errors on
the training batch before each update. Confirm that `model.ckpt-2.pt`
and `model.ckpt-4.pt` exist and `model.ckpt.pt` points to step 4.

### With validation data

If you set `training.validation_data`, check the validation summary
and `_val` columns. This trial samples one validation batch per display.
`numb_btch` controls the number of validation batches per display.
Setting `training.disp_training` to `false` also disables sampled
validation. Full validation has its own schedule. A single improvement can reflect an easier frame. Test the
last checkpoint on the entire validation split.

For a one-pass comparison omit `filter:N` and `numb_copy` from the
validation split. `--valid-data` selects the configured paths. The default
test reads each stored frame once. Full validation uses the retained
frames and applies NPY copy counts. For weighted samples check
frame identities and multiplicities, even if the total counts agree.

```bash
DEVICE=cpu dp test -m model.ckpt-4.pt --valid-data trial.json
```

### With full validation

If you also enabled full validation, inspect `val.log` for steps 2 and 4.
For this trial, compare step 4 with `dp test` using the same frames and precision.
Multiply energy RMSE per atom in eV/atom by 1,000 for `E_RMSE` in
meV/atom or force RMSE in eV/Å by 1,000 for `F_RMSE` in meV/Å.
Each reported error uses its own labeled samples. Missing labels do
not count. A measured zero does. For example, stress errors use periodic
frames with virial labels and nonzero volume. With none, the `S` columns
can show `nan`. Full validation pools squared residuals over valid
components before taking the square root.

Check the energy definition before comparing other runs. Full validation
divides each energy residual by the contributing atom count. With
`loss.enable_atom_ener_coeff` enabled, it compares the weighted sum of
atomic energies against the label even if the energy loss has zero weight.
`dp test --valid-data` evaluates the ordinary total and uses all real
atoms for its per-atom error. Nonunit coefficients or excluded centers
can therefore give different errors on identical frames.

## Select by the intended observable

The top-level `validating` settings `amp_infer`, `tf32_infer` and
`compiled_infer` apply to sampled validation, including named tasks.
Full validation (`full_validation` or `ema_full_validation`) requires an
energy or spin-energy model without `model_dict`. Even a single named
task uses the multi-task input format and cannot use full validation.

For ranking, choose a metric with labels and positive starting and
limiting loss weights. Use `E:RMSE` for energy per atom or `F:RMSE` for ordinary
force components. Spin models use `FR:RMSE` for real forces and
`FM:RMSE` for magnetic forces. `V:MAE` selects the mean absolute error
in virial per atom. `S` uses stress, the negative virial divided by cell
volume.
The default metric is `E:MAE`. A symmetric virial loss also needs
`--symm-virial` when comparing with `dp test`.

Set `full_val_start` to 0 for the first scheduled evaluation. A value
between 0 and 1 delays evaluation by a fraction of the run, 1 disables
it and a value above 1 specifies a step. `validation_freq` controls the
interval independently of `disp_freq`.

With `save_best` enabled, training retains up to `max_best_ckpt` files
per ranking. In `best.ckpt.<id>-<step>.t-<rank>.pt`, rank 1 has the
lowest error in the current ranking. A protected restart source can
retain an older rank suffix. Check the scoring conditions, file identifier,
step and score before selecting a checkpoint. On restart, keep the selected files available in
`validating.save_best_dir`. A change of metric starts
a separate ranking when it first saves a file. If you switch back
before then, for example after logging with `save_best` disabled,
the original ranking continues. Check the paths in `val.log` against
the files still present. Later improvements can rename or remove a file
within the same ranking.

## Start the full run

The example below assumes full validation remains enabled. Use a fresh
run directory. Copy `trial.json` there as `input.json` and
adjust relative paths. Restore the intended training and validation
sets. Replace the trial budget, learning-rate schedule, reporting,
validation and saving intervals together. For example, these settings
report at step 1 and every 100 steps, with 10 full validations over 10,000 steps.

```bash
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("input.json").read_text())
cfg["training"].update(numb_steps=10000, disp_freq=100, save_freq=1000)
cfg["learning_rate"] = {
    "type": "cosine", "start_lr": 0.001, "stop_lr_ratio": 0.001,
    "warmup_ratio": 0.05, "warmup_start_factor": 0.1
}
cfg["validating"]["validation_freq"] = 1000
with Path("run.json").open("x") as stream:
    json.dump(cfg, stream, indent=2)
PY
dp train run.json -o run.out.json
```

If launching the same run from Python, use the following call from the
run directory in place of the final command.

```python
from deepmd import train

result = train.run("run.json", output="run.out.json")
print(result.batches_consumed, result.updates_applied)
```

Adjust the budget to the data, compute cost and observed error trends.
Confirm the device in the startup summary. A shell with `DEVICE=cpu` still selects the CPU.
Use `dp skills read deepmd-train references/distributed.md` for GPU
launches. If interrupted, read `dp skills read deepmd-train references/restart.md`.
Evaluate the selected model once on the independent test systems using
`dp skills read deepmd-predict references/held-out-evaluation.md`.
