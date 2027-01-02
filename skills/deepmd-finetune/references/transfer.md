# Choose the target and verify what carried over

## Prepare the target input

Use the target's training directory for all relative data paths. Check
the source with `dp show source.pt --json`. If it contains several tasks,
choose a head whose labels and reference method match the intended
transfer. Use source weights from a `.pt` file. A frozen `.pt2` package
is for deployment only.

| Command choice                                 | How to set up `model` in the target                                                                                                                                                                |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--finetune source.pt --use-pretrain-script`   | For an ordinary potential, supply `type_map` and use empty `descriptor` and `fitting_net` objects to inherit those networks. A transferred fitting also brings its recorded `long_range` settings. |
| `--finetune source.pt`                         | Supply the complete compatible architecture. Check cutoffs, feature widths, layer counts, activations and conditioning. Equal weight shapes alone do not ensure equal physics.                     |
| `--init-model source.pt --use-pretrain-script` | Take the complete recorded model definition. Use matching tasks, labels and element order.                                                                                                         |

For fine-tuning, specify model-level choices in the target, including the
model type, atomic exclusions, spin, bridging and reference energies. Use
`--use-pretrain-script` for models with the networks at the top level of
the selected task. For an explicit composition, supply its compatible
components and keep corresponding learned parts in the same positions.
Use the target's pair table and element order for a tabulated potential.
To change `default_fparam`, the polarizability fitting's `scale` or the
fixed reciprocal grid limits `long_range.k_grid_bounds`, supply the
full target architecture and omit `--use-pretrain-script`. A fixed grid
with no explicit limits can inherit those of the source. Check for
truncation on large cells.

- Set `model.descriptor.trainable` to `false` to update only the fitting
  of a simple potential. Otherwise inherited networks normally train.
  Set trainability explicitly for any long-range charge network and kernel.
- Inherited network exclusions follow element names. Explicit `exclude_types`
  uses target indices, and `[]` clears inherited exclusions. Check any
  `fitting_net.atom_ener` entries in target order. If a subset removes
  every prescribed value, supply the intended list explicitly or choose
  `[]` to disable subtraction at the zero descriptor.
- Keep data, loss, optimizer and schedule in the target input. Replace
  `training.training_data.systems` and add `training.validation_data` with
  its own `systems` and `batch_size`. Use nonzero loss weights for the
  intended labels. Start with a short run. For example, try `start_lr`
  of `1e-4` for a transferred network trained originally at `1e-3`.
  Choose the rate and duration from validation curves. Persistent growth
  in validation error while training error falls favors an earlier checkpoint.
  For a complete input, see `dp skills read deepmd-train references/own-data.md`.

## Select the source head and energy bias

For a multi-task source, list names and aliases with
`dp show source.pt model-branch --json`.
For one target, `--task NAME` takes precedence over `model.finetune_head`.
For a target with `model.model_dict`, omit `--task` and select the
source separately in each branch with `finetune_head`. An explicit
selection accepts a source task name or alias. A single-task source
provides `Default` and can also be selected by its recorded `model.task`.

The table describes each target before sharing. For an independent
random head give the task its own `fitting_net` object. If it shares a
fitting network or descriptor with an inherited task, the inherited task
can supply those weights. Check the task code and bias separately.
When using one-hot task codes, allocate enough `fitting_net.dim_case_embd`
columns for both inherited and new codes. Check each group sharing an
energy fitting or a charge network, since membership can differ.

| Target     | Selection                                               | Ordinary energy head and bias                                                                  |
| ---------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Single     | Name or alias, or no selection for a single-task source | Reuse the selected head and fit a bias correction to the target residuals.                     |
| Single     | No selection for a multi-task source                    | Use the first descriptor and a fresh fitting, even if there is a `Default` task.               |
| Multi-task | Omit `finetune_head` for a matching source task name    | Transfer the matching head and retain its bias. An alias alone does not count as a name match. |
| Multi-task | Specify a name or alias, even for a matching task       | Transfer the selected head and fit a bias correction.                                          |
| Multi-task | Omit `finetune_head` for an unmatched task              | Initialize a fresh fitting.                                                                    |
| Either     | Select `RANDOM`                                         | Initialize a fresh fitting.                                                                    |

A fresh fitting uses the first source descriptor unless its entire
descriptor is shared with a target task that inherits one. In that case,
use the descriptor inherited by that group.

For a fresh fitting, supply the fitting settings and loss. Training
estimates its biases directly from target labels. With
`--use-pretrain-script` only the descriptor settings carry over for a
fresh ordinary fitting. To request this explicitly, use `--task RANDOM`
for one target or `"finetune_head": "RANDOM"` in a target branch.
Reserve `RANDOM` for this selection policy.
Expert fittings retain shared weights even with `RANDOM`. Converting
a spin-free model to native spin recalibrates the bias even for a
matching task. See `dp skills read deepmd-finetune references/dpa4.md`.

Check the selected branch in the log and the resolved networks in
`out.json`. With only frame energy labels, H₂O constrains the sum of
one O and two H offsets. It cannot establish two independent atomic
energies. For fixed reference energies, see
`dp skills read deepmd-model references/reference-energies.md`.

## Correct an energy offset without training

For an ordinary energy potential with a consistent force field and an
energy offset that scales with composition, first check label units and
reference conventions. Write a separate checkpoint. For a multi-task
checkpoint select `--task NAME`.

If you know the final biases, pass `--bias-value` with one value in
eV per element in `type_map` order. These values replace the stored
biases even in the default mode. For example, to increase a stored
−8 eV bias by 0.1 eV, use −7.9 eV for that element. This operation
requires no data and preserves input normalization.

Fit offsets from labeled NPY or LMDB data. Use `-s` for a directory
or `-f` for a list of dataset paths. The output is a model-only `.pt`
and cannot resume the training run. Run this example in `water/finetune`.

```bash
dp test -m ../model.ckpt-2.pt -s datasets/water/tiny &&
dp change-bias ../model.ckpt-2.pt -s datasets/water/tiny -o calibrated.pt &&
dp test -m calibrated.pt -s datasets/water/tiny
```

Compare both water frames before and after calibration. The energy RMSE
per atom should fall while the force RMSE stays nearly constant.

Both data fits can change biases fixed during training by `preset_out_bias`.
Recheck any required isolated-atom energies. For frame energies alone,
choose how to fit the biases.

- The default `--mode change` fits constant offsets to residuals and
  preserves input normalization and forces.
- `--mode set` fits absolute biases to labels.
  It recalculates fitting input statistics specific to the selected
  task and preserves those shared with other tasks. Recalibration can
  change energies and forces for models using frame or atomic parameters.

If both total and atomic energies are present, `atom_ener.npy` replaces
the frame fit only when every contributing atom in every eligible frame
has a label. A partial set leaves the entire frame fit in place.
With no total energy labels, atomic references can be used alone.
For each calibrated type, `change` adds the mean atomic residual to the
stored bias and `set` replaces the bias with the mean atomic label.
Check energies and forces on independent compositions after calibration.
For long-range models see `dp skills read deepmd-model references/long-range.md`.

## Verify a frozen descriptor after an element permutation

Run the following checks in `water/finetune` from
`dp skills read deepmd-finetune`. This separate fit keeps the source
descriptor fixed, reverses the model type order and leaves the dataset
unchanged. The data reader can map the local indices using `type_map.raw`.

```bash
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
cfg["model"] = {
    "type_map": ["H", "O"],
    "descriptor": {"trainable": False},
    "fitting_net": {},
}
cfg["training"].update(disp_file="head.out", save_ckpt="head/model.ckpt")
with open("head.json", "x") as stream:
    json.dump(cfg, stream, indent=2)
PY
dp train head.json --finetune ../model.ckpt-2.pt --use-pretrain-script -o head.out.json
```

Confirm that the target lists H before O. Supply the original source
names to map the type IDs without rearranging atoms. Repeat without
names as a control. The same integers then select different elements
in the target.

```bash
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames
from quickstart.check_predictions import read_frame

frame = read_frame(0)
wrong = AtomicFrames(frame.positions, frame.atom_types, pbc=True, cell=frame.cell)
with (
    infer.open_session("../model.ckpt-2.pt") as src,
    infer.open_session("head/model.ckpt-2.pt") as dst,
):
    assert src.type_map == frame.type_map == ("O", "H")
    assert dst.type_map == ("H", "O")
    ref = src.predict(frame, features=("descriptor",))["descriptor"]
    assert np.isfinite(ref).all()
    for case in (frame, wrong):
        features = dst.predict(case, features=("descriptor",))["descriptor"]
        assert features.shape == ref.shape and np.isfinite(features).all()
        print(np.max(np.abs(features - ref)))
PY
```

The first maximum should be small at the model's precision. In the CPU
water example the discrepancy is a few millionths, while swapping the
species changes features by order one. Comparable discrepancies suggest a
mapping error, an unfrozen descriptor or a different source task. A
trainable descriptor can legitimately change after an update.

## Recover the fine-tuned run

Use a numbered **target** checkpoint. Choose the matching restart
input as described in `dp skills read deepmd-train references/restart.md`.

From `water/finetune`, follow **Replay a water update** in that guide
to repeat step 2 of the first transfer. Use the target `out.json` and
`model.ckpt-1.pt` with element order O, H. The fixed-descriptor run
with order H, O has separate files (`head.out.json` and
`head/model.ckpt-1.pt`).

Compare the two O, H potentials from `water/finetune` on the same
frames, device and precision.

```bash
python - <<'PY'
import numpy as np
from deepmd import infer
from quickstart.check_predictions import read_frame

names = ("energy", "force", "virial")
with (
    infer.open_session("model.ckpt-2.pt") as full,
    infer.open_session("replay/model.ckpt-2.pt") as resumed,
):
    assert full.type_map == resumed.type_map == ("O", "H")
    for index in (0, 1):
        frame = read_frame(index)
        ref = full.predict(frame, outputs=names)
        actual = resumed.predict(frame, outputs=names)
        for key in names:
            assert np.isfinite(ref[key]).all() and np.isfinite(actual[key]).all()
            print(index, key, np.max(np.abs(actual[key] - ref[key])))
PY
```

For this deterministic CPU example expect agreement to numerical precision
in eV, eV/Å and eV respectively. See the restart guide for data progress
and checkpoint retention.
