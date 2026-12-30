---
name: deepmd-train
description: Choose a DeePMD-kit energy model, prepare labeled systems and a training input, train or resume a checkpoint, inspect learning curves, freeze and test the model.
compatibility: Requires DeePMD-kit with PyTorch for training and export.
license: LGPL-3.0-or-later
metadata:
  author: iProzd
  version: '1.2'
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Train a DeePMD-kit potential

Check whether the task is training from scratch, continuing an interrupted run or adapting a trained model to new data. For adaptation, inspect the checkpoint and use the matching fine-tuning guide.

```bash
dp --version
dp train --help
dp doc-train-input --out-type json_schema > schema.json
```

## Choose the model

Use the requested family if specified. Otherwise consider the data diversity, neighbor counts, memory budget, target accuracy and intended deployment. Read the relevant model reference before writing `input.json`.

| Family                            | When to consider it                                                    |
| --------------------------------- | ---------------------------------------------------------------------- |
| [DeepPot-SE](models/se-e2-a.md)   | Establish a local, type-resolved baseline with finite neighbor counts. |
| [DPA3](models/dpa3.md)            | Model node, edge and angle features with message passing.              |
| [DPA4 and DPA4.5](models/dpa4.md) | Use an equivariant model and a full cutoff neighborhood.               |
| [DPA4C](models/dpa4c.md)          | Use a compact equivariant model with optional compression.             |

For example, `dp skills read deepmd-train models/se-e2-a.md` reads the corresponding reference offline.

## Prepare a run

Use a fresh output directory. Resolve training, validation and held-out paths from the intended working directory. Keep correlated frames from one trajectory together when splitting data.

For a fixed-composition DeePMD NumPy system, check `type.raw` against `type_map.raw`, coordinate and force widths against three times the atom count, and periodic cell widths against nine. Confirm that labels are finite, in the intended units and aligned with the correct frames. Missing labels and measured zeros differ. If no virial supervision is wanted, set both `start_pref_v` and `limit_pref_v` to zero.

The following small input uses two example water systems named `train` and `valid`. Replace the system paths and type map with the dataset's values. The short run checks training and checkpoint creation. Set a suitable schedule and validation plan for the actual training run.

```json
{
  "model": {
    "type_map": [
      "O",
      "H"
    ],
    "descriptor": {
      "type": "se_e2_a",
      "sel": "auto",
      "rcut": 6.0,
      "rcut_smth": 0.5,
      "neuron": [
        8,
        16
      ],
      "axis_neuron": 4,
      "seed": 1
    },
    "fitting_net": {
      "neuron": [
        16,
        16
      ],
      "seed": 2
    }
  },
  "learning_rate": {
    "type": "exp",
    "start_lr": 0.001,
    "stop_lr": 0.0001,
    "decay_steps": 1
  },
  "loss": {
    "type": "ener",
    "start_pref_e": 1,
    "limit_pref_e": 1,
    "start_pref_f": 1,
    "limit_pref_f": 1,
    "start_pref_v": 0,
    "limit_pref_v": 0
  },
  "training": {
    "training_data": {
      "systems": [
        "train"
      ],
      "batch_size": 1
    },
    "validation_data": {
      "systems": [
        "valid"
      ],
      "batch_size": 1,
      "numb_batch": 1
    },
    "numb_steps": 2,
    "disp_freq": 1,
    "save_freq": 1,
    "seed": 3
  }
}
```

## Train and resume

```bash
dp train input.json
```

Inspect `out.json` for the resolved descriptor, type map and schedule. Check `lcurve.out` for finite training and validation metrics, correct learning rates and signs of overfitting. Record the actual checkpoint path. The default latest checkpoint is `model.ckpt.pt`.

To continue an interrupted run, use a full checkpoint containing training state. Keep the model, data and schedule consistent with that run. Check the restored step and first new update.

```bash
dp train input.json --restart model.ckpt.pt
```

## Evaluate and deploy

Choose the checkpoint by validation results. The following commands compare a single-head energy model and its compiled export on a small labeled sample.

```bash
dp show model.ckpt.pt descriptor fitting-net type-map --json
dp test -m model.ckpt.pt -s test_system -n 30 -d checkpoint_sample
dp freeze -c model.ckpt.pt -o model.pt2
dp test -m model.pt2 -s test_system -n 30 -d exported_sample
```

For a multi-task checkpoint, inspect `dp show model.ckpt.pt model-branch` and specify `--task NAME` when testing the checkpoint and freezing. The export contains one head. Use the [artifact guide](../deepmd-python-inference/references/model-artifacts.md) for export options. Check [all held-out data](../deepmd-python-inference/references/held-out-evaluation.md) before reporting generalization errors.
