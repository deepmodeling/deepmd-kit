---
name: deepmd-properties
description: Train and check invariant properties, dipoles, polarizabilities, densities of states (DOS), spin-resolved electron populations and grid densities. Pretrain Uni-Mol on molecular coordinates.
---

# Fit molecular, tensor and electronic observables

Choose the fitted quantity before preparing labels. Each recipe gives a
complete two-step example, the label axes and a check on the result.

| Quantity                               | `model.fitting_net.type` | `loss.type`    | Prediction                                  |
| -------------------------------------- | ------------------------ | -------------- | ------------------------------------------- |
| One or more rotation-invariant scalars | `property`               | `property`     | Sum or mean over included atoms             |
| Dipole                                 | `dipole`                 | `tensor`       | Three components per site or frame          |
| Polarizability                         | `polar`                  | `tensor`       | Nine components per site or frame           |
| Density of states                      | `dos`                    | `dos`          | One value per energy bin, summed over sites |
| Electron populations                   | `population`             | `population`   | Two spin channels per atom                  |
| Electron density                       | `density`                | `grid_density` | One value per query point                   |
| Uni-Mol pretraining                    | `unimol_pretrain`        | `unimol`       | Masked elements, coordinates and distances  |

Read the relevant recipe and run the preparation block below once in a
fresh directory for each task. Run only the training commands for the
chosen task. The labels are synthetic. These checks exercise data loading,
training and prediction. Assess accuracy on independent labeled systems.

```bash
dp skills read deepmd-properties references/properties-and-dos.md
dp skills read deepmd-properties references/tensors.md
dp skills read deepmd-properties references/population.md
dp skills read deepmd-properties references/density.md
dp skills read deepmd-properties references/unimol.md
```

## Prepare two nonperiodic frames and a training input

Run this block from an empty directory. It writes a three-atom system
and a complete scalar property input. The recipes use the same geometry
and training settings, replacing the labels and model fields they need.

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
np.save(data / "gap.npy", [[4.5], [4.3]])
config = {
    "model": {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a", "rcut": 4.0, "rcut_smth": 3.5,
            "sel": [2, 2], "neuron": [8, 16], "axis_neuron": 4, "seed": 1,
        },
        "fitting_net": {
            "type": "property", "property_name": "gap", "task_dim": 1,
            "intensive": True, "neuron": [16, 16], "seed": 2,
        },
    },
    "learning_rate": {
        "type": "exp", "start_lr": 0.001, "stop_lr": 0.0001, "decay_steps": 1,
    },
    "loss": {"type": "property"},
    "training": {
        "training_data": {"systems": ["molecule"], "batch_size": 1},
        "numb_steps": 2, "disp_freq": 1, "save_freq": 2, "seed": 3,
    },
}
Path("property.json").write_text(json.dumps(config, indent=2))
PY
```

## Adapt the example to your data

Set `training.training_data.systems` to your systems and match the model
type map to their elements. The example's neighbor capacities apply only
to this molecule. Recalculate them for your training set. Store the labels
in each `set.*` directory in coordinate order. An observed zero is a
training target. Omit unavailable optional label files.

For predictions, let F count frames and N count atom slots. Pass coordinates
in Å with shape `(F, N, 3)`, type indices in model order with shape `(N,)`
or `(F, N)`, and either `None` for a molecule or row-major cell vectors
in Å with shape `(F, 9)`. Predictions use the label units. Check the type
map with `model.get_type_map()` before using raw indices.

`model.predict(..., atomic=True)` includes a validity mask with shape
`(F, N, 1)` for site predictions or `(F, G)` for G grid points per frame.
Use `mask[..., 0]` to select included atoms and `mask` to select included
points. A zero mask excludes a site even if its reference is present.
Pass `head="task_name"` when opening a multi-task checkpoint to select
the fitted quantity.

```bash
dp skills read deepmd-data
dp skills read deepmd-model
dp skills read deepmd-train
dp skills read deepmd-python-inference
```
