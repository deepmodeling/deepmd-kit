---
name: deepmd-train
description: Train a DeePMD-kit energy model on water or your own data, interpret learning curves, select and resume checkpoints, or configure mixed precision, distributed training and shared multi-task models.
license: LGPL-3.0-or-later
metadata:
  author: iProzd
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Train, resume and check an energy model

| Goal                                                                    | Read offline                                             |
| ----------------------------------------------------------------------- | -------------------------------------------------------- |
| Build an input for your data and select a checkpoint                    | `dp skills read deepmd-train references/own-data.md`     |
| Set loss weights, sampling and precision or diagnose the learning curve | `dp skills read deepmd-train references/optimization.md` |
| Recover a run, initialize weights or use moving averages                | `dp skills read deepmd-train references/restart.md`      |
| Share a descriptor or fitting network between tasks                     | `dp skills read deepmd-train references/multitask.md`    |
| Launch on multiple GPUs or nodes and shard training state               | `dp skills read deepmd-train references/distributed.md`  |
| Transfer weights to another task or element set                         | `dp skills read deepmd-finetune`                         |

## Train DPA4C Nano on water

If you already have `model.ckpt-2.pt`, stay in `water/` and check the
checkpoint below. Otherwise, start in a writable directory without a
`water/` entry.

```bash
dp skills example water &&
cd water &&
cat quickstart/README.md
```

Follow **Train the potential** in `quickstart/README.md` from `water/`.
Check for CPU execution, two single-frame batches of 192 atoms and
finite energy and force errors in `lcurve.out`. Keep the original input,
`out.json` and both numbered checkpoints.

To replay step 2, follow **Replay a water update** in
`dp skills read deepmd-train references/restart.md`. Keep the original
data paths and compare the two learning curves.

### Check the checkpoint

```bash
dp show model.ckpt-2.pt descriptor fitting-net type-map --json
```

Expect `dpa4c`, element order O, H and `float32` for both networks.
Coordinate and force precision can differ. Run `dp test` under
**Check the checkpoint** in `quickstart/README.md`. Confirm two frames,
then recompute the energy and force errors from the detail files with
`python quickstart/check_predictions.py`. Assess accuracy on independent data.

Continue in the same guide to predict directly from the checkpoint.
For deployment, use `dp skills read deepmd-freeze` to export and compare
energy, forces and virial on both frames.

## Choose another starting point

Follow **Compare model inputs** in `quickstart/README.md` for separate
preset and explicit runs for DPA4.5 Nano and DPA4C Nano. Compare the
two `out.json` files within each family. DPA4.5 assumes
a neutral singlet when charge and multiplicity are absent. For isolated
molecules and explicit `charge_spin`, follow
`dp skills read deepmd-data references/molecules.md`.

For model selection and reference energies, read `dp skills read deepmd-model`.
For DPA-3, read `dp skills read deepmd-model references/dpa3.md`.
For other targets, read `dp skills read deepmd-properties`.
For additional interactions and derivatives, use the appropriate
model guide.

```sh
dp skills read deepmd-model references/spin.md
dp skills read deepmd-model references/long-range.md
dp skills read deepmd-model references/curvature.md
```
