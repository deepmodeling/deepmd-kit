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

In a writable directory without a `water/` entry, extract the two periodic
frames and the offline instructions.

```bash
dp skills example water
cd water
cat quickstart/README.md
```

Follow **Train the potential** in `quickstart/README.md`. Keep `water/`
as the working directory. Check for CPU execution, 192 atoms, two
single-frame batches, finite energy and force errors in `lcurve.out`
and both numbered checkpoints. Keep the original input and the resolved
settings in `out.json`. DPA4C and DPA4.5 include all eligible neighbors
within the cutoff. Training computes model statistics without a
preliminary neighbor scan.

### Resume from step 1

If you have already run the two water steps in `water/`, stay in that
directory and go directly to **Resume from step 1** in
`quickstart/README.md` to repeat the second update, or skip to
**Check the checkpoint** below. Save copies of `model.ckpt-2.pt`,
`out.json` and `lcurve.out` first if you need to keep the uninterrupted
results, since replay replaces `model.ckpt-2.pt` and `out.json` and
appends to `lcurve.out`. Confirm the log loads step 1 and the two step 2
rows agree.

### Check the checkpoint and export

Check the network precision separately from the coordinate and force
precision in the training summary.

```bash
dp show model.ckpt-2.pt descriptor fitting-net type-map --json
```

Expect `dpa4c`, element order O, H and `float32` for both networks.
Compare the first-frame energy and force errors with the table in
**Check the checkpoint**. The curve measures the batch before the
update. The test evaluates the saved weights on a training frame.
Assess accuracy on independent systems.

For CPU deployment, follow **Export and check the first frame**.
Keep `DEVICE=cpu` and use a C++ compiler. Reuse `model.pt2` if you
already exported this checkpoint. The example has no virial labels.
Compare the predicted energy, forces and virial directly as shown there.
For compression or a different target, use `dp skills read deepmd-freeze`.

## Choose another starting point

Follow **Compare model inputs** in `quickstart/README.md` for separate
DPA4.5 Nano and explicit DPA4C runs. Check the two DPA4.5 steps and
compare the explicit DPA4C model settings with `out.json`. DPA4.5 assumes
a neutral singlet when charge and multiplicity are absent. For isolated
molecules and explicit `charge_spin`, follow
`dp skills read deepmd-data references/molecules.md`.

For model selection and reference energies, read `dp skills read deepmd-model`.
For DPA-3, read `dp skills read deepmd-model references/dpa3.md`.
Use `dp skills read deepmd-interactions` for spin, long-range terms
and second derivatives or `dp skills read deepmd-properties` for
other targets.
