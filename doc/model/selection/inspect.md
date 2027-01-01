# Inspect a checkpoint or frozen model

Run `dp show` before preparing type indices, selecting a task or reusing a fitting network. With a checkpoint and no attributes, the command lists all tasks and summarizes their definitions, element coverage and parameter counts.
From the `water/` directory created by the {doc}`quickstart </examples/quickstart/README>`, inspect the second checkpoint and compare its type order with the frozen model.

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

| Attribute                   | What to check                                                                            |
| --------------------------- | ---------------------------------------------------------------------------------------- |
| `type-map`                  | Type names in model order. Use this order when passing integer type IDs.                 |
| `observed-type`             | Elements recorded for the task during training. Missing records appear as unknown.       |
| `descriptor`, `fitting-net` | Stored definitions, when present. Check cutoff, type embedding and predicted quantity.   |
| `size`                      | Parameter counts by component and task, plus the total across selected checkpoint tasks. |
| `serialization-tree`        | Structure of a serialized checkpoint model, where serialization is supported.            |
| `deployment`                | Declared task, cutoff and ordered entries for a `.pt2` deployment program.               |

The `observed-type` report uses `info.observed_type` when available. This list can come from training statistics, a declaration in the input or a restored checkpoint.
If the record is missing, the text report shows `unknown` and the JSON value is `null`. An explicitly empty record appears as `[]`. Output biases cannot establish training coverage. An observed element can have zero bias, and a preset can assign a nonzero bias to an element absent from the data.

The `size` report includes frozen parameters and excludes buffers. Each task counts the parameters it uses. In a multi-task JSON report, `size.total` counts each parameter once across the selected tasks. For example, two tasks with 802 parameters each and a shared backbone of 96 parameters have 1,508 unique parameters. If an older checkpoint lacks sharing records, the combined count is unknown.

[Freezing](../../freeze/freeze.md) selects a single task. Use `dp show model.pt2 deployment` or add `--json` to inspect the declared entries without loading the executable, importing PyTorch or requiring the target device. The `type-map` attribute lists element names in program order. Compare the device, boundary conditions, tensor types and outputs of each entry before choosing a program. To check the training record or count parameters, inspect the source checkpoint.

Verify device placement, kernel execution and host plugin support on the target machine.
To check predictions, use `dp test` with a matching dataset.
