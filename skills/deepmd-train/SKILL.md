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

Start in a writable directory without a `water` entry. The installed
example contains two periodic frames with energies and forces. Keep
`water` as the working directory for all commands below. Relative data
paths start there.

```bash
export DEVICE=cpu
dp skills example water
cd water
dp train quickstart/dpa4c.json
```

Check for CPU execution, one system with 192 atoms and two batches of one
frame. The DPA4C and DPA4.5 templates include all eligible neighbors
within the cutoff. Training skips the preliminary scan for neighbor
counts and minimum distances and still computes model statistics.

Inspect `out.json` for the resolved model and `lcurve.out` for finite
energy and force errors at steps 1 and 2. Keep both numbered `.pt`
checkpoints and the original input.

## Resume and check one frame

To simulate an interruption, repeat step 2 from the first checkpoint.
This replaces `model.ckpt-2.pt`. Keep an independent copy outside the
run directory if you need the uninterrupted result.

```bash
dp train quickstart/dpa4c.json --restart model.ckpt-1.pt
dp show model.ckpt-2.pt descriptor fitting-net type-map --json
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Check that the log loads step 1 and runs only batch 2. The two step 2
rows in `lcurve.out` should agree on this CPU run. Expect `dpa4c`, the
element order O, H and one tested frame. The training summary reports the
interface precision for coordinates and forces. Use `dp show` to check the
descriptor and fitting network precisions, both `float32` in this example.

The root mean square errors (RMSE) are about 0.29 eV/atom for energy
and 0.89 eV/Å for forces. The learning curve
measures the batch before its update. The test uses the saved weights.
This frame checks the workflow. Assess accuracy on independent systems.

## Export the same checkpoint

For compiled CPU deployment, use a C++ compiler and keep `DEVICE=cpu`.
Reuse `model.pt2` if you already exported this checkpoint.

```bash
dp freeze -c model.ckpt-2.pt -o model.pt2
dp test -m model.pt2 -s datasets/water/tiny -n 1
```

Expect the same one-frame errors to the precision above. The example
has no virial labels. Compare energy, forces and virial directly on
the same frame with `dp skills read deepmd-python-inference`. For
compression or a different target, use `dp skills read deepmd-freeze`.

## Choose another starting point

Run either input from `water`. Each writes a separate learning curve
and checkpoint directory.

```bash
dp train quickstart/dpa4.5.json -o dpa4.5.out.json
dp train quickstart/dpa4c_explicit.json -o dpa4c_explicit.out.json
```

- DPA4.5 Nano writes `dpa4.5.out` and `dpa4.5/model.ckpt-2.pt`. The
  preset assumes a neutral singlet when charge and multiplicity are
  absent. For nonperiodic molecules and explicit `charge_spin`, follow
  `dp skills read deepmd-data references/molecules.md`.
- The explicit DPA4C input writes `dpa4c_explicit.out` and
  `dpa4c_explicit/model.ckpt-2.pt`. Compare `model.type_map`,
  `model.descriptor` and `model.fitting_net` in its resolved JSON
  with `out.json`. They should agree.

For model selection and reference energies, read `dp skills read deepmd-model`.
For DPA3, read `dp skills read deepmd-model references/dpa3.md`.
Use `dp skills read deepmd-interactions` for spin, long-range terms
and second derivatives or `dp skills read deepmd-properties` for
other targets.
