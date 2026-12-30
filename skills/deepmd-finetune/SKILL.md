---
name: deepmd-finetune
description: Transfer DPA3, DPA4, DPA4.5 or DPA4C weights, select or replace a task head, verify a restart, merge experts or adapt a descriptor with dpa-adapt.
license: LGPL-3.0-or-later
metadata:
  author: iProzd, SchrodingersCattt
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Adapt a pretrained model to new data

A descriptor turns atomic environments into features. A fitting network
or *head* maps those features to the desired observable. Choose which
parts to reuse before preparing the target input.

| Goal                                                          | Option for `dp train input.json` | Required source                                                                          |
| ------------------------------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------- |
| Continue the same run with its step and optimizer             | `--restart run.pt`               | Full training checkpoint                                                                 |
| Start a new run with matching weights and their existing bias | `--init-model source.pt`         | Compatible checkpoint, including weights only                                            |
| Adapt to a dataset, element order or task                     | `--finetune source.pt`           | Training checkpoint or a `.pte` or `.pt2` with a model definition and restorable weights |

Choose one option. Initialization and fine-tuning start a fresh optimizer
and schedule. A preset supplies an architecture. Obtain learned weights
from a trusted training run or publisher. Record the model source, version,
reference method and intended task. Check `dp --help` for availability of
registered downloads before relying on any published model name.

## Try a transfer offline

In an empty directory, create a small DPA4C source. If you completed
`dp skills read deepmd-train`, start at `dp show` inside `water/`.

```bash
dp skills example water
cd water
export DEVICE=cpu
dp train quickstart/dpa4c.json
dp show model.ckpt-2.pt --json
dp show model.ckpt-2.pt type-map observed-type
```

Read the recorded `tasks`, descriptor and fitting settings. The example
has one task and type order O, H. The observed types describe statistics
collection. A symbol in the type map alone says little about accuracy.
Keep all target outputs separate from the source.

```bash
mkdir finetune
cp -R quickstart datasets finetune/
cd finetune
dp train quickstart/dpa4c.json --finetune ../model.ckpt-2.pt --use-pretrain-script
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 0
```

Look for the selected `Default` branch, loading of the parent checkpoint,
a change in the output bias, and batches 1 and 2. Check `out.json` for
the effective model, `lcurve.out` for finite energy and force errors and
the test report for two frames. These frames were used in training.

## Adapt the procedure

- For a multi-task source, inspect `dp show source.pt model-branch --json`.
  For one target, add `--task NAME` to select a source task or alias.
  Omission can give you the first descriptor and a fresh fitting network.
  For several targets, use `finetune_head` to select sources per task.
- For downstream data, check element names, units, conditions and labels
  with `dp skills read deepmd-data`. Split by independent systems or
  trajectories. Choose a checkpoint on validation data, then evaluate
  it and the source on the same held-out frames wherever their outputs
  are comparable. Report the selected tasks, label counts, units and
  errors, including performance on any tasks to retain.
- Stop on an unexpected `RANDOM` fitting, a descriptor mismatch or a
  missing required label. Check the selected branch and the resolved
  model before increasing the step budget.

| Procedure                                                              | Installed guide                                                            |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Target settings, fixed descriptors, element mapping and restart checks | `dp skills read deepmd-finetune references/transfer.md`                    |
| DPA3, a complete shared-task example and selecting one head            | `dp skills read deepmd-finetune references/dpa3.md`                        |
| DPA4, DPA4.5 and DPA4C restrictions, native spin and expert merging    | `dp skills read deepmd-finetune references/dpa4.md`                        |
| Fixed features, neural property heads and joint adaptation             | `dp skills read deepmd-finetune references/dpa-adapt.md`                   |
| Test all systems and labels                                            | `dp skills read deepmd-python-inference references/held-out-evaluation.md` |
| Freeze the validated task and compare predictions                      | `dp skills read deepmd-freeze`                                             |
