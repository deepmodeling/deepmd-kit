# Check a pretrained model on your system

Choose a model whose training domain, reference method and intended outputs are documented. A {ref}`model preset <model-presets>` supplies an architecture. To reuse learned parameters, supply the model file itself.

## Obtain a checkpoint

If you already have a supported `.pt` file, pass its local path directly to `dp show`, `dp test` or the Python prediction API. These operations only look for local files. A prefix such as `model.ckpt-2` must match exactly one supported file for the operation. Give the full filename if both `.pt` and `.pt2` are present.

Use `dp pretrained download --help` to check which model names your installation provides. An empty list means you need to supply your own checkpoint. If the list includes the release you want, replace `MODEL` with its registered name.

```bash
checkpoint=$(dp pretrained download MODEL --cache-dir ./weights) &&
dp show "$checkpoint" type-map
```

The download command prints the local path on success. It checks the file against the registered SHA-256 digest and reuses a matching copy offline. If the file is missing or its digest differs, the command tries the HTTPS mirrors in order. Only a verified download replaces the cached file. Omit `--cache-dir` to use `~/.cache/deepmd/pretrained/models`.

## Inspect the model before preparing data

A `.pt` training checkpoint can be evaluated directly. A frozen `.pt2` contains one exported task and requires a compatible device and runtime for prediction. Keep the training checkpoint if you plan to export for another target.

[Inspect the model](inspect.md) with `dp show`. For a multi-task checkpoint, choose the task matching your reference calculation and pass its name or alias with `--task` when inspecting, testing or freezing the model. For a frozen archive, check the declared inputs and outputs with `dp show model.pt2 deployment`.

Check the element names in your [system](../../data/system.md) and use the model's type order for integer IDs in [Python](/skills/deepmd-predict/references/model-artifacts.md). The [`observed-type` report](inspect.md#interpret-the-attributes) can help identify gaps in coverage. Neither list establishes accuracy for a new phase, composition or electronic state.

## Evaluate the target system

Verify the energy reference, boundary conditions, electronic state and any required frame or atomic parameters. Reserve labeled structures from each target phase or composition for [testing](/skills/deepmd-predict/references/held-out-evaluation.md). The {doc}`water example </examples/quickstart/README>` checks both training frames. To assess transfer, test all held-out frames.

For example, from the `examples/` directory of the [two-task water run](../../train/multi-task-training.md), evaluate the second task on the separate validation system.

```bash
dp test -m multitask/model.ckpt-4.pt --task water_2 -s datasets/water/validation -d target
```

Substitute your checkpoint, task and validation system. Omit `--task` for a single-task model. Use a fresh detail prefix in place of `target` for each comparison.
For an energy model, inspect force components in `target.f.out` and energy offsets in `target.e.out`. A systematic offset can indicate a different reference energy. Check the errors separately for each phase and composition before deciding whether to reuse the model.

## Choose the next operation

- [Fine-tune](../../train/finetuning.md) on a new dataset to adapt the parameters. Check the selected fitting network and the mapping of element names to the target system.
- [Resume training](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples) from a full checkpoint containing the training state. An archive or a weights-only file cannot restore optimizer progress.
- [Freeze](../../freeze/freeze.md) a validated checkpoint for simulation. Compare energy, force and virial predictions before and after export on identical frames.
