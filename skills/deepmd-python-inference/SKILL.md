---
name: deepmd-python-inference
description: Predict energy, forces and virial in Python. Select a model task, check held-out errors with dp test, extract features and measure model deviation.
license: LGPL-3.0-or-later
metadata:
  author: iProzd
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Predict and verify energy, forces and virial

Use a trusted training checkpoint (`.pt`) directly or load an exported
program (`.pte` or `.pt2`). Run the CPU example in `water/` with
`datasets/water/tiny` and the DPA4C Nano checkpoint `model.ckpt-2.pt`.
If either is missing, follow the first training run in
`dp skills read deepmd-train`.

## Predict the first water frame

```bash
export DEVICE=cpu
dp show model.ckpt-2.pt type-map observed-type --json
```

Check `tasks.Default.type-map`. The model assigns O to 0 and H to 1.
`observed-type` may have a different order. It can be declared, collected
or restored. When the record is missing, DeePMD-kit estimates coverage
from output biases and can miss elements with zero bias. Check the
training data for actual coverage. For a multi-task checkpoint, select
the task before mapping the atoms. Read
`dp skills read deepmd-python-inference references/model-artifacts.md`
for task selection, input conditions, batches and atomic outputs.

```python
from pathlib import Path

import numpy as np
from deepmd.infer import DeepPot

data = Path("datasets/water/tiny")
cells = np.load(data / "set.000/box.npy").reshape(-1, 9)
coords = np.load(data / "set.000/coord.npy").reshape(len(cells), -1, 3)
names = (data / "type_map.raw").read_text().split()
indices = np.loadtxt(data / "type.raw", dtype=int, ndmin=1)
assert indices.shape == (coords.shape[1],)
assert np.all((0 <= indices) & (indices < len(names)))

with DeepPot("model.ckpt-2.pt") as model:
    order = model.get_type_map()
    types = np.array([order.index(names[i]) for i in indices])
    result = model.predict(coords[:1], cells[:1], types)

energy, force, virial = result["energy"], result["force"], result["virial"]
assert all(np.isfinite(x).all() for x in (energy, force, virial))
print(energy.item(), force[0, 0], virial[0, 0])
```

The script reads both frames and predicts only the first. It preserves
atom order and maps each type by element name. A missing name means the
model does not cover that species. For this two-step DPA4C Nano checkpoint,
expect approximately the following values.

| Field    | Shape for one frame | Printed value                                     |
| -------- | ------------------- | ------------------------------------------------- |
| `energy` | `(1, 1)`            | Total −29888.07 eV                                |
| `force`  | `(1, 192, 3)`       | First oxygen `[0.09788, -0.07274, -0.01446]` eV/Å |
| `virial` | `(1, 9)`            | First component (`xx`) −71.12 eV                  |

## Check the compiled model

In `water/`, open the bundled `quickstart/README.md`. Run the Python
block under “Predict one frame in Python” and the block under “Export
and check the first frame” in the same session (follow the export
commands first if you do not already have a CPU `model.pt2` from this
checkpoint). The comparison checks the type maps and reports the largest
absolute difference for each of total energy, force and virial. If a
check fails, verify the checkpoint step, task, input conditions,
precision and target device. Use independent data to assess accuracy.

## Choose the next operation

| Task                                                                   | Read in the installed environment                                          |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Run `dp test` on held-out systems, verify coverage and diagnose errors | `dp skills read deepmd-python-inference references/held-out-evaluation.md` |
| Extract descriptors, atomic features or frame sums                     | `dp skills read deepmd-python-inference references/features.md`            |
| Find structures where models disagree and compare with labels          | `dp skills read deepmd-python-inference references/model-deviation.md`     |
| Verify charge and spin multiplicity on isolated molecules              | `dp skills read deepmd-data references/molecules.md`                       |
| Evaluate magnetic, long-range or curvature models                      | `dp skills read deepmd-interactions`                                       |
| Predict tensors, properties or electronic quantities                   | `dp skills read deepmd-properties`                                         |
| Compare the checkpoint with a CPU export on the same frame             | `dp skills read deepmd-freeze`                                             |
| Check a compressed GPU export and its target                           | `dp skills read deepmd-freeze references/gpu.md`                           |
| Check a simulator against the Python result                            | `dp skills read deepmd-simulation` or `dp skills read lammps-deepmd`       |
