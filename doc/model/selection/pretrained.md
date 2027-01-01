# Check a pretrained model on your system

Choose a model whose training domain, reference method and intended outputs are documented. A {ref}`model preset <model-presets>` supplies an architecture. To reuse learned parameters, supply the model file itself.

This release has no built-in pretrained model names. In installations that register models, a matching name takes precedence over a local filename. To select the local file, use `./model.pt` or pass `pathlib.Path("model.pt")` in Python.

## Inspect the model before preparing data

A `.pt` training checkpoint can be evaluated directly. A frozen `.pte` or `.pt2` contains one exported task. For a compiled `.pt2`, use a compatible device and runtime. Keep the training checkpoint if you plan to export for another target.

[Inspect the model](inspect.md) with `dp show`. For a multi-task checkpoint, choose the task matching your reference calculation and pass its name or alias with `--task` when inspecting, testing or freezing the model. A frozen archive already fixes the task and may report only its type map.

Check the element names in your [system](../../data/system.md) and use the model's type order for integer IDs in [Python](../../inference/python.md). The [`observed-type` report](inspect.md#interpret-the-attributes) can help identify gaps in coverage. Neither list establishes accuracy for a new phase, composition or electronic state.

## Evaluate the target system

Verify the energy reference, boundary conditions, electronic state and any required frame or atomic parameters. Reserve labeled structures from each target phase or composition for [testing](../../test/test.md). The {ref}`water example <water-rmse>` checks one training frame. To assess transfer, test all held-out frames.

For example, from the `examples/` directory of the [two-task water run](../../train/multi-task-training.md), evaluate the second task on the separate validation system.

```bash
dp test -m multitask/model.ckpt-4.pt --task water_2 -s datasets/water/validation -d target
```

Substitute your checkpoint, task and validation system. Omit `--task` for a single-task model. Use a fresh detail prefix in place of `target` for each comparison.
For an energy model, inspect force components in `target.f.out` and energy offsets in `target.e.out`. A systematic offset can indicate a different reference energy. Check the errors separately for each phase and composition before deciding whether to reuse the model.

## Choose the next operation

- [Fine-tune](../../train/finetuning.md) on a new dataset to adapt the parameters. Check the selected fitting network and the mapping of element names to the target system.
- [Resume training](../../train/training-advanced.md#resume-training) from a full checkpoint containing the training state. An archive or a weights-only file cannot restore optimizer progress.
- [Freeze](../../freeze/freeze.md) a validated checkpoint for simulation. Compare energy, force and virial predictions before and after export on identical frames.
