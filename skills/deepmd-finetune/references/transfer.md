# Choose the target and verify what carried over

## Prepare the target input

Use the target's training directory for all relative data paths. Check
the source with `dp show source.pt --json`. If it contains several tasks,
choose a head whose labels and reference method match the intended
transfer. A frozen archive already represents a single task. If its
training definition or network weights are missing, obtain the original
checkpoint.

| Command choice                                 | How to set up `model` in the target                                                                                                                                                                               |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--finetune source.pt --use-pretrain-script`   | For an ordinary potential, supply `type_map` and use empty `descriptor` and `fitting_net` objects to inherit those networks. A transferred fitting also brings its recorded `long_range` settings.                |
| `--finetune source.pt`                         | Supply the complete compatible architecture. Check cutoffs, feature widths, layer counts, activations and conditioning. Equal weight shapes alone do not ensure equal physics.                                    |
| Add `--task RANDOM`                            | Supply the new fitting and corresponding loss. A conventional fitting starts fresh. With script inheritance only the descriptor comes from the source. For a multi-task source this selects the first descriptor. |
| `--init-model source.pt --use-pretrain-script` | Take the complete recorded model definition. Use matching tasks, labels and element order.                                                                                                                        |

For fine-tuning, specify model-level choices in the target, including the
model type, atomic exclusions, spin, bridging and reference energies. Use
`--use-pretrain-script` for models with the networks at the top level of
the selected task. For an explicit composition, supply its compatible
components and keep corresponding learned parts in the same positions.

- Set `model.descriptor.trainable` to `false` to update only the fitting
  of a simple potential. Otherwise inherited networks normally train.
  Set trainability explicitly for any long-range charge network and kernel.
- Inherited network exclusions follow element names. Explicit `exclude_types`
  uses target indices, and `[]` clears inherited exclusions. Check any
  `fitting_net.atom_ener` entries in target order. If a subset removes
  every prescribed value, supply the intended list explicitly or choose
  `[]` to disable subtraction at the zero descriptor.
- A transferred energy head normally fits per-element bias corrections
  to the difference between target labels and predictions. A fresh
  fitting estimates biases directly from target labels. Fixed reference
  energies require separate treatment. A dataset with only H₂O can
  constrain the combination of one O and two H offsets, so it cannot
  establish two independent atomic energies.
- Keep data, loss, optimizer and schedule in the target input. Replace
  `training.training_data.systems` and add `training.validation_data` with
  its own `systems` and `batch_size`. Use nonzero loss weights for the
  intended labels. Start with a short run. For example, try `start_lr`
  of `1e-4` for a transferred network trained originally at `1e-3`.
  Choose the rate and duration from validation curves. Persistent growth
  in validation error while training error falls favors an earlier checkpoint.
  For a complete input, see `dp skills read deepmd-train references/own-data.md`.

## Correct an energy offset without training

For an ordinary energy potential with a consistent force field and an
energy offset that scales with composition, first check label units and
reference conventions. To calibrate the offset from training systems,
write a separate checkpoint. Run this small example in `water/finetune`.

```bash
dp change-bias ../model.ckpt-2.pt -s datasets/water/tiny -o calibrated.pt
dp test -m calibrated.pt -s datasets/water/tiny -n 0
```

The default `--mode change` fits residuals. `--mode set` estimates biases
from labels directly. With `--bias-value`, supply a value in eV for
every type in model order. Select `--task NAME` for a multi-task
checkpoint. Verify the offsets on independent compositions and check
that a constant per-element correction leaves forces unchanged. If the
error depends on geometry, recalibrating constants alone cannot fix it.

## Verify a frozen descriptor after an element permutation

Run the following checks in `water/finetune` from
`dp skills read deepmd-finetune`. This separate fit keeps the source
descriptor fixed, reverses the model type order and leaves the dataset
unchanged. The data reader can map the local indices using `type_map.raw`.

```bash
python - <<'PY'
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

Check for fewer trainable parameters and a bias report in H, O order.
For direct Python calls, map each atom to the index in each model.
Compare every atom's descriptor and deliberately repeat the comparison
with the wrong indices as a control.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from deepmd.infer import DeepPot

system = Path("datasets/water/tiny")
xyz = np.load(system / "set.000/coord.npy")
cell = np.load(system / "set.000/box.npy")
types = np.loadtxt(system / "type.raw", dtype=int)
symbols = (system / "type_map.raw").read_text().split()
with DeepPot("../model.ckpt-2.pt") as src, DeepPot("head/model.ckpt-2.pt") as dst:
    assert src.get_type_map() == symbols == ["O", "H"]
    assert dst.get_type_map() == ["H", "O"]
    mapping = np.array([dst.get_type_map().index(s) for s in symbols])
    ref = src.eval_descriptor(xyz, cell, types)
    assert np.isfinite(ref).all()
    actual = dst.eval_descriptor(xyz, cell, mapping[types])
    wrong = dst.eval_descriptor(xyz, cell, types)
    for features in (actual, wrong):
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

Restart from a numbered **target** checkpoint with its own training input.
Use the same schedule, task order, sharing, trainability, type maps,
exclusions, data and sampling setup. `numb_steps` is the total step limit.
For an inherited single-task setup with empty network objects, restart
with the resolved target input from `out.json`. Use a different output
name such as `-o resumed.json` to preserve it. Multi-task inputs must
also retain the original sharing references.
The water quickstart input already reconstructs the first transfer.

```bash
mkdir replay
cp -R quickstart datasets replay/
cd replay
dp train quickstart/dpa4c.json --restart ../model.ckpt-1.pt
cat lcurve.out
```

The first update should be batch 2. Compare its learning rate and errors
with step 2 in `../lcurve.out`. Check the two resulting potentials on the
same frames, on the same device and at the same precision.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from deepmd.infer import DeepPot

system = Path("datasets/water/tiny")
xyz = np.load(system / "set.000/coord.npy")
cell = np.load(system / "set.000/box.npy")
types = np.loadtxt(system / "type.raw", dtype=int)
with DeepPot("../model.ckpt-2.pt") as full, DeepPot("model.ckpt-2.pt") as resumed:
    assert full.get_type_map() == resumed.get_type_map() == ["O", "H"]
    ref = full.eval(xyz, cell, types)
    actual = resumed.eval(xyz, cell, types)
    for key, a, b in zip(("energy", "force", "virial"), ref, actual, strict=True):
        assert np.isfinite(a).all() and np.isfinite(b).all()
        print(key, np.max(np.abs(a - b)))
PY
```

For this deterministic CPU example expect agreement to numerical precision
in eV, eV/Å and eV respectively. If an older checkpoint lacks random or
sampling state, the next batch can differ. Weights alone, including a
weights-only exponential moving average, cannot restore the optimizer.
Use `--init-model` for a fresh run or obtain a full checkpoint to continue.
See `dp skills read deepmd-train references/restart.md` for data progress
and checkpoint retention.
