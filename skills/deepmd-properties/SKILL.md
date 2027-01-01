---
name: deepmd-properties
description: Train and check invariant properties, dipoles, polarizabilities, densities of states (DOS), spin-resolved electron populations and grid densities. Pretrain Uni-Mol on molecular coordinates or adapt a model with DPA-ADAPT.
---

# Fit molecular, tensor and electronic observables

Choose the fitted quantity, then read its recipe.

| Quantity                   | `model.fitting_net.type` | `loss.type`    | Prediction                                  | Read offline                                                        |
| -------------------------- | ------------------------ | -------------- | ------------------------------------------- | ------------------------------------------------------------------- |
| Rotation-invariant scalars | `property`               | `property`     | Sum or mean over included atoms             | `dp skills read deepmd-properties references/properties-and-dos.md` |
| Density of states          | `dos`                    | `dos`          | One value per energy bin, summed over sites | `dp skills read deepmd-properties references/properties-and-dos.md` |
| Dipole                     | `dipole`                 | `tensor`       | Three components per site or frame          | `dp skills read deepmd-properties references/tensors.md`            |
| Polarizability             | `polar`                  | `tensor`       | Nine components per site or frame           | `dp skills read deepmd-properties references/tensors.md`            |
| Electron populations       | `population`             | `population`   | Two spin channels per atom                  | `dp skills read deepmd-properties references/population.md`         |
| Electron density           | `density`                | `grid_density` | One value per query point                   | `dp skills read deepmd-properties references/density.md`            |
| Uni-Mol pretraining        | `unimol_pretrain`        | `unimol`       | Masked elements, coordinates and distances  | `dp skills read deepmd-properties references/unimol.md`             |

For DPA-ADAPT, read `dp skills read deepmd-properties references/dpa-adapt.md`
to compare a fixed-descriptor regressor with a trained property head.
That workflow uses its own labeled data.

## Prepare two isolated frames

Run this block once in a fresh directory for each task. It writes the
element order, coordinates and a partial input, `base.json`. Complete
the input with the chosen recipe before training.

The scalar, DOS and population examples use DPA4C Nano. The tensor
and grid examples use SE-A. Each supervised example adds synthetic
labels, a fitting network and a loss. Check the saved model against
those labels and the expected output shapes. Assess accuracy on
independent systems.
Uni-Mol pretraining uses only elements and coordinates. Convert them
to LMDB and evaluate validation losses as shown in `unimol.md`.

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

data = Path("molecule/set.000")
data.mkdir(parents=True)
(data.parent / "type_map.raw").write_text("O H\n")
(data.parent / "type.raw").write_text("0 1 1\n")
(data.parent / "nopbc").touch()
np.save(data / "coord.npy", [
    [0., 0., 0., 0.96, 0., 0., -0.24, 0.93, 0.],
    [0., 0., 0., 1.02, 0., 0., -0.24, 0.93, 0.],
])
config = {
    "model": {
        "type_map": ["O", "H"],
        "preset": "dpa4c-nano-v20261111",
        "descriptor": {"seed": 1},
    },
    "learning_rate": {
        "type": "exp", "start_lr": 0.001, "stop_lr": 0.0001, "decay_steps": 1,
    },
    "training": {
        "training_data": {"systems": ["molecule"], "batch_size": 1},
        "numb_steps": 2, "disp_freq": 1, "save_freq": 2, "seed": 3,
    },
}
Path("base.json").write_text(json.dumps(config, indent=2))
PY
```

## Adapt the example to your data

Set `training.training_data.systems` to your systems and match the model
type map to their elements. For SE-A, recalculate the neighbor capacities
for your training set. Store the labels in each `set.*` directory in
coordinate order. An observed zero is a training target. Omit
unavailable optional label files.

For predictions, let F count frames and N count atom slots. Pass coordinates
in Å with shape `(F, N, 3)`, type indices in model order with shape `(N,)`
or `(F, N)`. In `AtomicFrames`, use `pbc=False` for isolated systems
or `pbc=True` and cell vectors in Å with shape `(F, 3, 3)`. Predictions
use the label units. Check `session.type_map` before using raw indices.

Open a named task with `infer.open_session(path, task="task_name")`.
Use `result.valid(name)` to select valid positions for each requested
quantity. For site values this gives a boolean mask with shape `(F, N)`.
For G query points per frame the shape is `(F, G)`. A missing reference
can exclude a valid prediction from a comparison.

```bash
dp skills read deepmd-data
dp skills read deepmd-model
dp skills read deepmd-train
dp skills read deepmd-predict
```
