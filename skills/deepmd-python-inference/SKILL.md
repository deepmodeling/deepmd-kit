---
name: deepmd-python-inference
description: Evaluate a DeePMD-kit energy model with DeepPot or dp test. Check coordinates, type mapping, batches, energies, forces and virials. Extract supported descriptors and embeddings or calculate model deviation.
compatibility: Requires a compatible model file and DeePMD-kit. Checkpoints and exported PyTorch programs require PyTorch.
license: LGPL-3.0-or-later
metadata:
  author: iProzd
  version: '1.1'
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Run Python inference

Identify the requested quantity, model file, head and system. Check [model artifacts](references/model-artifacts.md) if the format or deployment requirements are unclear. The examples below use a single-head energy model trained on oxygen and hydrogen with no additional input fields.

## Predict a frame

```python
import numpy as np
from deepmd.infer import DeepPot

coord = np.array([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]])
cell = np.diag([10.0, 10.0, 10.0]).reshape(1, 9)

with DeepPot("model.ckpt.pt") as model:
    type_map = model.get_type_map()
    atype = np.array([type_map.index(symbol) for symbol in ("O", "H", "H")])
    energy, force, virial = model.eval(coord, cell, atype)

print(energy, force, virial)
```

Use `None` in place of `cell` for a nonperiodic system. Coordinates and cell vectors are in Å. A periodic cell contains the three vectors in row-major order. Translate dataset type IDs through the dataset's element names into the model's ordered type map. Keep the original atom order.

| Output       | Shape                  | Unit |
| ------------ | ---------------------- | ---- |
| Total energy | `(nframes, 1)`         | eV   |
| Force        | `(nframes, natoms, 3)` | eV/Å |
| Virial       | `(nframes, 9)`         | eV   |

Check finite values and dimensions. When the model provides them, `atomic=True` appends atomic energies and virials. A virial is an energy-valued tensor. Converting to stress requires the cell volume and the sign convention of the receiving interface.

## Evaluate a batch

Stack coordinates as `(nframes, natoms, 3)` and periodic cells as `(nframes, 9)`. A shared type vector has shape `(natoms,)`. For frame-dependent types, pass an array of shape `(nframes, natoms)` and `mixed_type=True` on a supporting model. Supply required frame and atomic parameters for the corresponding frames. Compare a frame evaluated alone with the same row of the batch.

Open the model once per workload. For a multi-task checkpoint, pass the selected branch as `head="NAME"` when constructing `DeepPot`.

## Extract features

Use `model.eval_descriptor(coord, cell, atype)` inside the model context to obtain one descriptor per atom. For a supported non-spin energy checkpoint such as DeepPot-SE, the equivalent CLI command writes one NumPy array per system with shape `(nframes, natoms, ndesc)`.

```bash
dp eval-desc -m model.ckpt.pt -s system -o descriptors
```

Full embedding extraction requires a non-spin model with a compatible fitting network and stored weights. For example, use a non-spin DPA4 energy checkpoint to save descriptors, atomic features, structural features and atom types to HDF5.

```bash
dp embed -m dpa4.pt -s system -o embedding.hdf5
```

Use `--head NAME` for multi-task checkpoints. The DeepPot-SE model in the training guide supports both `eval-desc` and `embed`.

## Calculate model deviation

Use independently trained energy models with the same ordered type map and compatible labels. With the arrays above, compare two models as follows.

```python
from deepmd.infer import DeepPot, calc_model_devi

with DeepPot("model_0.pt") as first, DeepPot("model_1.pt") as second:
    assert first.get_type_map() == second.get_type_map() == type_map
    deviation = calc_model_devi(coord, cell, atype, [first, second])
print(deviation)
```

Each row contains the step index, maximum, minimum and average virial deviation, the corresponding force statistics and the energy deviation. Ensemble agreement measures model spread. Use independent labels to estimate prediction errors.

## Compare with labels

```bash
dp test -m model.ckpt.pt -s test_system -n 30 -d sample
```

Check the number of frames and the labels actually present. A bounded sample checks the interface. For final metrics, follow the [held-out evaluation guide](references/held-out-evaluation.md).
