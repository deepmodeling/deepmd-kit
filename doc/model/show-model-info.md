# Inspect a model with `dp show`

Pass the model file followed by one or more attributes. For a multi-task checkpoint, use `model-branch` to list the available tasks before selecting one for [fine-tuning](../train/finetuning.md) or [freezing](../freeze/freeze.md).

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
