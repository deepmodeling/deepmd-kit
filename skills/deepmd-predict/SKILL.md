---
name: deepmd-predict
description: Predict energies, forces, virials and features in Python. Use dp test for all frames in NPY or LMDB, dp embed to save features and dp model-devi to compare models.
license: LGPL-3.0-or-later
metadata:
  author: iProzd
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Predict with a trained model

Use a trusted `.pt` checkpoint to predict directly. A `.pt2` program
can evaluate the task and outputs it declares on a compatible device.
Keep the source checkpoint for feature extraction, fine-tuning and
freezing for another target.

## Check an existing model

Run the following in a directory with a single-task model `model.pt`
and a matching labeled NPY or LMDB system `data/`. Use a fresh directory
for the detail files.

```sh
dp show model.pt --json &&
mkdir evaluation &&
dp test -m model.pt -s data -d evaluation/details
```

Check the task, element order, input conditions, source paths and
frame count. All stored frames contribute predictions in order.
Each error uses only the positions with a comparable reference.
To try this offline without your own model, run `dp skills example water`
in a writable directory and follow `water/quickstart/README.md`.

## Choose an operation

| Goal                                                          | Read offline                                                         |
| ------------------------------------------------------------- | -------------------------------------------------------------------- |
| Open a task, supply your own frames and request named outputs | `dp skills read deepmd-predict references/model-artifacts.md`        |
| Measure held-out errors and recompute RMSE from detail files  | `dp skills read deepmd-predict references/held-out-evaluation.md`    |
| Extract descriptors, atomic features and their structure sums | `dp skills read deepmd-predict references/features.md`               |
| Compare models and select frames for labeling                 | `dp skills read deepmd-predict references/model-deviation.md`        |
| Verify charge and multiplicity                                | `dp skills read deepmd-data references/molecules.md`                 |
| Evaluate magnetic forces                                      | `dp skills read deepmd-model references/spin.md`                     |
| Check periodic and isolated long-range interactions           | `dp skills read deepmd-model references/long-range.md`               |
| Compute energy Hessians                                       | `dp skills read deepmd-model references/curvature.md`                |
| Predict properties, tensors or electronic quantities          | `dp skills read deepmd-properties`                                   |
| Freeze and check a model                                      | `dp skills read deepmd-freeze`                                       |
| Check a simulation client or LAMMPS plugin                    | `dp skills read deepmd-simulation` or `dp skills read deepmd-lammps` |
