# Inspect a model with `dp show`

Pass a model file followed by one or more attributes. For a multi-task checkpoint, list the available tasks with `model-branch`. Use `--task` with a name or alias to inspect one task before [fine-tuning](../train/finetuning.md) or [freezing](../freeze/freeze.md).

```bash
dp show multi_model.pt model-branch type-map
dp show model.pt descriptor fitting-net size
dp show frozen_model.pt2 type-map
```

| Attribute            | Output                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------ |
| `model-branch`       | Task names for a multi-task model. `RANDOM` requests a freshly initialized fitting network when fine-tuning. |
| `type-map`           | Type names in model order.                                                                                   |
| `descriptor`         | Descriptor parameters, when stored in the model.                                                             |
| `fitting-net`        | Fitting network parameters, when stored in the model.                                                        |
| `size`               | Parameter counts by component for a single branch.                                                           |
| `observed-type`      | Element types observed during data statistics. This set can be smaller than the type map.                    |
| `serialization-tree` | Structure of the serialized model, labeled by branch for a multi-task checkpoint.                            |

## JSON output

Use `--json` to write one JSON object to standard output. Omit the attributes to read the stored model definition. A frozen model without its training configuration still reports its type map.

```bash
dp show model.pt --json
dp show multi_model.pt type-map size --task water --json
```

The `multitask` field identifies multi-task checkpoints. The `tasks` object maps each selected task's name to its definition or requested attributes. A single-task model uses the key `Default`. Aliases resolve to the stored task name. For example, the second command reports the selected task's `type-map` and `size`. The report describes the stored model. It does not run a prediction.
