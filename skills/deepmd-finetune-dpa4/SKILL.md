---
name: deepmd-finetune-dpa4
description: Adapt a DPA4 or DPA4.5 energy checkpoint to downstream systems in DeePMD-kit, select a multi-task source branch, validate the result and export to .pt2.
compatibility: Requires DeePMD-kit with PyTorch and compatible pretrained weights.
license: LGPL-3.0-or-later
metadata:
  author: SchrodingersCattt
  version: '1.0'
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Fine-tune DPA4

Start from a compatible local training checkpoint and its original input. Record their provenance and inspect the stored model. The `.pt` suffix alone does not identify the model family.

```bash
dp show pretrained.pt descriptor fitting-net type-map
```

Confirm that the selected branch uses a DPA4 (SeZM) descriptor. For a multi-task checkpoint, list branches before choosing one.

```bash
dp show pretrained.pt model-branch
```

## Prepare the target

Use a fresh run directory and the [training data checks](../deepmd-train/SKILL.md). Preserve a held-out set independent of training and validation. Keep the checkpoint's ordered type map. Check the energy reference, labels, charge and spin conditions and any short-range bridging. Inspect isolated-atom energies if the model uses a vacuum reference.

Start from the checkpoint architecture. A preset describes a training architecture, and even a similarly named grade can have different cutoffs, angular schedules or readout layers. Preserve the selected model's task and model-level settings. Adjust paths, the learning rate, training duration and loss weights to the downstream data.

## Start the run

For a single-task source and a compatible target input, run the following command.

```bash
dp train input.json --finetune pretrained.pt
```

For a multi-task source and single-task target, replace `SOURCE_HEAD` with the inspected name or alias. Omitting the selection can reinitialize the fitting network.

```bash
dp train input.json --finetune pretrained.pt --model-branch SOURCE_HEAD
```

Add `--use-pretrain-script` to inherit the selected descriptor and fitting configuration when reusing a source head. Explicitly check the other model-level settings, including the model type, bridging and spin options. For multi-task targets, set `finetune_head` in each target branch and omit the command-line branch selector.

Inspect `out.json` and the training log for the actual transferred model, type map and bias changes. Check a bounded run for finite training and validation metrics. To continue a fine-tuning run later, resume its full training checkpoint with `--restart`.

## Validate and export

Choose a checkpoint using validation metrics and perform [held-out evaluation](../deepmd-python-inference/references/held-out-evaluation.md). Choose the [inference settings](../deepmd-python-inference/references/dpa4-freeze-policy.md) before freezing.

```bash
dp test -m model.ckpt.pt -s test_system -n 30 -d adapted
dp freeze -c model.ckpt.pt -o adapted.pt2
dp test -m adapted.pt2 -s test_system -n 30 -d exported
```

For a multi-task target add `--head TARGET_HEAD` to the checkpoint test and freeze commands. Compare the resulting single-head archive against that checkpoint on the same frames in the target runtime.
