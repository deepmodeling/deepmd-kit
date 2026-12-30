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
dp skills example water
cd water
```

Run the following block from `water`. Replace `data/train` and `data/valid`
with paths to your systems, absolute or relative to `water`, and set
`type_map` to your ordered element names. Check `type.raw` against each
system's `type_map.raw`. Include all elements that occur in either split.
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

The default DPA4 (including DPA4.5) and DPA4C inputs include all eligible
neighbors inside the cutoff. Training skips the preliminary neighbor-count
and minimum-distance scan automatically. No `--skip-neighbor-stat` flag
is needed. The mean cutoff-weighted neighborhood mass and the energy
reference fit still use training data.

Omit `sel` on DPA4 and DPA4.5. Even `"auto"` and `"auto:1.2"` have no
effect on their full neighborhoods or the training survey. DPA4C has
no `sel` setting. Bounded models still check their limits and resolve
automatic counts as needed. In a mixed run only tasks requiring
measurements trigger a scan. Each term uses the order of its own
`type_map`. When restarting a bounded model, `"auto"` reuses the saved
capacities. Keep explicit counts consistent with the checkpoint.
To inspect distances independently, read `dp skills read deepmd-data`.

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
DEVICE=cpu dp train trial.json -o trial.out.json
cat lcurve.out
cat val.log
```

Compare the training and validation summaries with the intended paths,
numbers of atoms, batches, sampling probabilities and `pbc` flags.
Inspect `trial.out.json` for the model, labels enabled by the loss,
optimizer and schedule. Keep the input alongside the resolved settings.
For a local field reference, run `dp doc-train-input --out-type json_schema`.

- `lcurve.out` should cover steps 1–4. With this input, `_trn` uses the
  training batch before the update and `_val` uses one sampled validation
  batch afterward. `numb_btch` controls the number of validation batches
  per display. A single sampled improvement can reflect an easier frame.
- `model.ckpt-2.pt` and `model.ckpt-4.pt` preserve the training state.
  The latest link is `model.ckpt.pt`.
- `val.log` should cover steps 2 and 4. Read the header for units.
  For `F:RMSE` the log uses meV/Å, while `rmse_f_val` in the curve uses
  eV/Å. A missing stress reference can give `nan` in `S` columns even
  when force validation succeeds.

Check the entire validation set with the last saved model.

```bash
DEVICE=cpu dp test -m model.ckpt-4.pt --valid-data trial.json -n 0
```

For the same frames and precision, multiply the force RMSE in eV/Å by
1,000 to compare with the step 4 `F_RMSE` in `val.log`. The full-set
RMSE pools squared residuals over valid components before taking the
square root. Averaging batch RMSEs can change the answer.

## Select by the intended observable

Use `validating` at the top level for single-task energy or spin-energy
training with `training.zero_stage` below 2. Choose a metric whose
labels are present and whose start and limit loss weights are both
positive. `E` and `V` use per-atom energy and virial, `F` uses force
components, and `S` uses stress, the negative virial divided by cell
volume. For example, `V:MAE` selects per-atom virial mean absolute error.
The default metric is `E:MAE`. A symmetric virial loss also needs
`--symm-virial` when comparing with `dp test`.

Set `full_val_start` to 0 for the first scheduled evaluation. A value
between 0 and 1 delays evaluation by a fraction of the run, 1 disables
it and a value above 1 specifies a step. `validation_freq` controls the
interval independently of `disp_freq`. With `save_best` enabled, retain
the lowest `max_best_ckpt` results. Check which `best.ckpt` files still
exist before using a path from `val.log`. Later improvements can remove
a file named on an earlier line.

## Start the full run

The example below assumes full validation remains enabled. Use a fresh
run directory. Copy `trial.json` there as `input.json` and
adjust relative paths. Restore the intended training and validation
sets. Replace the trial budget, learning-rate schedule, reporting,
validation and saving intervals together. For example, these settings
report at step 1 and every 100 steps, with 10 full validations over 10,000 steps.

```bash
python - <<'PY'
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
from deepmd.train.workflow import train

train("run.json", output="run.out.json")
```

Adjust the budget to the data, compute cost and observed error trends.
Confirm the device in the startup summary. A shell with `DEVICE=cpu` still selects the CPU.
Use `dp skills read deepmd-train references/distributed.md` for GPU
launches. If interrupted, read `dp skills read deepmd-train references/restart.md`.
Evaluate the selected model once on the independent test systems using
`dp skills read deepmd-python-inference references/held-out-evaluation.md`.
