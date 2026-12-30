---
name: deepmd-finetune-dpa3
description: Adapt a DPA3 energy model to downstream DeePMD systems, select a source head, preserve shared parameters in multi-task training and evaluate the selected export.
compatibility: Requires DeePMD-kit with PyTorch and compatible pretrained weights.
license: LGPL-3.0-or-later
metadata:
  author: iProzd
  version: '1.0'
  repository: https://github.com/deepmodeling/deepmd-kit
---

# Fine-tune DPA3

Use a local checkpoint with known provenance. Record its training configuration, type map, reference method and task names. Check that its descriptor is `dpa3`.

```bash
dp show pretrained.pt descriptor fitting-net type-map
```

For a multi-task checkpoint, list its branches.

```bash
dp show pretrained.pt model-branch
```

A full `.pt` checkpoint can also resume its original run with `--restart`. Fine-tuning starts a new training run. An exported `.pte` or `.pt2` file is usable for fine-tuning only when it contains restorable weights and the model definition.

## Prepare a single target

Use a fresh run directory and the [training data checks](../deepmd-train/SKILL.md). Set the type map for the target data. Check the mapping by element name, especially after reordering. New elements require data for their statistics and validation of the initialized parameters.

For a simple energy model, start from the [DPA3 input](../deepmd-train/models/dpa3.md) and replace the paths, schedule and loss settings. Keep compatible architecture settings if supplying the descriptor and fitting network yourself. To inherit them from a single-task source, run the following command.

```bash
dp train input.json --finetune pretrained.pt --use-pretrain-script
```

For a multi-task source, choose the fitting head with the desired label definition and reference method. Replace `SOURCE_HEAD` with the inspected name or alias.

```bash
dp train input.json --finetune pretrained.pt --model-branch SOURCE_HEAD --use-pretrain-script
```

With a multi-task source and no selected branch, the first source branch supplies the descriptor and the fitting network is initialized afresh. `RANDOM` explicitly requests a fresh fitting network. Supply the target fitting configuration in that case.

Check `out.json` for the resolved descriptor, fitting network, exclusions, conditioning and type map. Check the log for a reinitialized fitting network or unexpected bias adjustment. Keep the original checkpoint available for comparison.

## Prepare multiple targets

Use `model.model_dict` with the same branch names in `loss_dict` and `training.data_dict`. Put shared components in `model.shared_dict` and reference them from each branch. Define `finetune_head` within each target branch to select the source head. An omitted selection can reuse a matching name or initialize a fresh fitting network for a new branch. Set `training.model_prob` for the desired sampling mix.

```bash
dp train multi_input.json --finetune pretrained.pt
```

Check the first updates and validation metrics for each task, including tasks whose accuracy must be retained. Use the input's per-branch settings for this run. The command-line branch selector applies to single-task targets.

## Evaluate and export

Select the adapted checkpoint using validation data. For a multi-task target, explicitly select the same head for testing and freezing.

```bash
dp test -m model.ckpt.pt --head TARGET_HEAD -s test_system -n 30
dp freeze -c model.ckpt.pt --head TARGET_HEAD -o adapted.pt2
dp test -m adapted.pt2 -s test_system -n 30
```

Omit `--head` for a single-task target. Compare predictions before and after export and use [complete held-out evaluation](../deepmd-python-inference/references/held-out-evaluation.md) for the final report.
