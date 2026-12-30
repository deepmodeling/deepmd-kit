# Use a pretrained model

Supply a local `.pt` training checkpoint or a frozen `.pte` or `.pt2` model. Use [`dp show`](show-model-info.md) to check the model's element order before preparing data.

```bash
dp show pretrained.pt type-map descriptor fitting-net
dp test -m pretrained.pt -s system
```

For Python inference with a single-task energy model, pass the file path to `DeepPot`.

```python
from deepmd.infer import DeepPot

pot = DeepPot("pretrained.pt")
```

To adapt the model to a new dataset, see [fine-tuning](../train/finetuning.md). To continue an interrupted run, use the [training checkpoint](../train/training-advanced.md#resume-training) containing the optimizer state.
