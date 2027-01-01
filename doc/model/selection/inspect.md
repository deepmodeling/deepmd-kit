# Inspect a checkpoint or frozen model

Run `dp show` before preparing type indices, selecting a task or reusing a fitting network.
From the `water/` directory created by the {ref}`quickstart <water-example>`, inspect the second checkpoint and compare its type order with the frozen model.

```bash
dp show model.ckpt-2.pt type-map descriptor fitting-net size --json
dp show model.pt2 type-map deployment
```

Both should report oxygen first and hydrogen second.
In the JSON report, `tasks.Default` contains the requested attributes. For `quickstart/dpa4c.json`, the descriptor is `dpa4c` and the fitting type is `ener`.
Omit the attributes with `--json` to read the stored definition in training-input form, with keys such as `type_map`.

## Select a task

For a multi-task checkpoint, request `model-branch` to list the task names and aliases.
Pass `--task` with one of those names when checking a specific fitting network or parameter count.
For example, after [training the two water tasks](../../train/multi-task-training.md), inspect the second task by alias from `examples/`.

```sh
dp show multitask/model.ckpt-4.pt type-map size observed-type --task Water2 --json
```

The JSON result has `multitask` set to `true`. The requested attributes appear under `tasks.water_2`, the stored task name for the alias `Water2`.

## Interpret the attributes

| Attribute                   | What to check                                                                                                                               |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `type-map`                  | Type names in model order. Use this order when passing integer type IDs.                                                                    |
| `observed-type`             | Recorded or estimated elements. Verify coverage against the training systems.                                                               |
| `descriptor`, `fitting-net` | Stored definitions, when present. Check cutoff, type embedding and predicted quantity.                                                      |
| `size`                      | Parameter counts by component and task for a checkpoint or an archive with weights.                                                         |
| `serialization-tree`        | Structure of the serialized model, where serialization is supported.                                                                        |
| `deployment`                | Validated archive declarations (target device, layout, neighborhood, outputs, conditions and communication) for a `.pt2` or `.pte` archive. |

The `observed-type` report uses `info.observed_type` when available. This list can come from training statistics, a declaration in the input or a restored checkpoint.
If the record is missing, the model estimates the list from the first output bias. It includes an element when any component exceeds $10^{-6}$ in absolute value. A zero bias can hide a training element, and a nonzero preset bias can include an element absent from training.

The `size` total counts each parameter once per task and excludes buffers. A shared parameter appears in every task that uses it. Adding task totals can therefore count the same weight more than once.

[Freezing](../../freeze/freeze.md) selects a single task. Use `dp show model.pt2 deployment` or add `--json` to inspect the declared inputs and outputs without loading the executable, importing PyTorch or requiring the target device. Text output omits unrecorded optional fields, while `--json` reports them as `null`. A deployment archive can report the type map and target even if it omits the training configuration.

Verify device placement, kernel execution and host plugin support on the target machine.
To check predictions, use `dp test` with a matching dataset.
