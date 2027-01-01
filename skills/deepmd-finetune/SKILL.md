---
name: deepmd-finetune
description: Transfer DPA-3, DPA4, DPA4.5 or DPA4C weights, select or replace a task head, verify a restart, merge experts or adapt a descriptor with dpa-adapt.
license: LGPL-3.0-or-later
metadata:
  author: iProzd, SchrodingersCattt
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Adapt a pretrained model to new data

A descriptor turns atomic environments into features. A fitting network
or *head* maps those features to the desired observable. Choose which
parts to reuse before preparing the target input. For a supported model,
use the PyTorch `.pt` checkpoint directly for prediction or `--finetune`.
For `--restart`, use the version that saved the full training state.

| Goal                                                          | Option for `dp train input.json` | Required source                                                                          |
| ------------------------------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------- |
| Continue the same run with its step and optimizer             | `--restart run.pt`               | Full training checkpoint                                                                 |
| Start a new run with matching weights and their existing bias | `--init-model source.pt`         | Compatible checkpoint, including weights only                                            |
| Adapt to a dataset, element order or task                     | `--finetune source.pt`           | Training checkpoint or a `.pte` or `.pt2` with a model definition and restorable weights |

Choose one option. Initialization and fine-tuning start a fresh optimizer
and schedule. A preset supplies an architecture. Obtain learned weights
from a trusted training run or publisher. Record the model source, version,
reference method and intended task. Use a local file for the source model.

## Try a transfer offline

Use the DPA4C Nano checkpoint from `dp skills read deepmd-train`.
If starting from an empty directory, run `dp skills example water`,
enter `water/` and follow **Train the potential** in
`quickstart/README.md`. If the checkpoint already exists, start in
`water/` with the inspection below.

```bash
export DEVICE=cpu
dp show model.ckpt-2.pt --json
dp show model.ckpt-2.pt type-map observed-type
```

Read the recorded `tasks`, descriptor and fitting settings. The example
has one task and type order O, H. Check element coverage
against the training data. Observed types can be declared, collected
during statistics calculation or restored. Without a record, a bias-based
estimate can miss an element with zero output bias.
Keep all target outputs separate from the source. Choose a fresh directory
for each transfer.

```bash
mkdir finetune &&
cp -R quickstart datasets finetune/ &&
cd finetune &&
dp train quickstart/dpa4c.json --finetune ../model.ckpt-2.pt --use-pretrain-script &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 0
```

Look for the selected `Default` branch, loading of the parent checkpoint,
calibration of the energy output and batches 1 and 2. Check `out.json` for
the effective model, `lcurve.out` for finite energy and force errors and
the test report for two frames. These frames were used in training.

## Adapt the procedure

- For a multi-task source, inspect `dp show source.pt model-branch --json`.
  For one target, select a source name or alias with `--task NAME`.
  For several targets, set `finetune_head` in each target branch.
  Check selection and bias inheritance in
  `dp skills read deepmd-finetune references/transfer.md`.
- For downstream data, check element names, units, conditions and labels
  with `dp skills read deepmd-data`. Split by independent systems or
  trajectories. Choose a checkpoint on validation data, then evaluate
  it and the source on the same held-out frames wherever their outputs
  are comparable. Report the selected tasks, label counts, units and
  errors, including performance on any tasks to retain.
- If the log reports an unexpected `RANDOM` fitting, check the source
  branch order, the spelling of the target task names and the selection
  options. Compare the logged branch with the networks in `out.json`.
  Resolve mismatches and missing labels before extending the run.

| Procedure                                                              | Installed guide                                                            |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Target settings, fixed descriptors, element mapping and restart checks | `dp skills read deepmd-finetune references/transfer.md`                    |
| DPA-3, a complete shared-task example and selecting one head           | `dp skills read deepmd-finetune references/dpa3.md`                        |
| DPA4, DPA4.5 and DPA4C restrictions, native spin and expert merging    | `dp skills read deepmd-finetune references/dpa4.md`                        |
| Fixed features, neural property heads and joint adaptation             | `dp skills read deepmd-finetune references/dpa-adapt.md`                   |
| Test all systems and labels                                            | `dp skills read deepmd-python-inference references/held-out-evaluation.md` |
| Freeze the validated task and compare predictions                      | `dp skills read deepmd-freeze`                                             |
