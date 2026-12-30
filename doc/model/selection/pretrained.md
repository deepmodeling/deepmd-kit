# Check a pretrained model on your system

Start from a local model whose training domain, reference method and intended outputs are documented. A [model preset](../representations/dpa4.md#presets) supplies an architecture. To reuse learned parameters, supply the model file itself.

## Inspect the model before preparing data

A `.pt` training checkpoint can be evaluated directly. A frozen `.pte` or `.pt2` contains one exported task. For a compiled `.pt2`, use a compatible device and runtime. Keep the training checkpoint if you plan to export for another target.

The following commands use the two-step water checkpoint from the [training guide](../../train/training.md). Run them in its `water` directory. Substitute your own path for another model.

```bash
dp show model.ckpt-2.pt --json
dp show model.ckpt-2.pt type-map observed-type
```

The JSON report lists `tasks` and the recorded model definitions. For a multi-task checkpoint, choose the task matching the reference calculation and pass its name with `--task` to [inspect](inspect.md), test or freeze it. A frozen task already identifies its weights. Archives without a training definition may report only the type map.

For water, `type-map` gives oxygen followed by hydrogen, so model type 0 is O and type 1 is H. Check the element names in your [system](../../data/system.md) against this list. The `observed-type` set describes which types appeared during statistics collection. Neither list establishes accuracy for a new phase, composition or electronic state.

## Evaluate a labeled frame

```bash
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Check that the expected observables have finite errors. The water example reports energy in eV, energy per atom in eV/atom and forces in eV/Å. It exercises the interface on training data. To assess transfer, evaluate independent structures from the target system, including representative boundary conditions, charge states and any required frame or atomic parameters. Check that the energy labels and model use compatible reference energies before interpreting an offset.

For [Python inference](../../inference/python.md) with a single-task energy model, check the type order before passing integer atom types.

```python
from deepmd.infer import DeepPot

with DeepPot("model.ckpt-2.pt") as potential:
    print(potential.get_type_map())
```

## Choose the next operation

- [Fine-tune](../../train/finetuning.md) on a new dataset to adapt the parameters. Check the selected fitting network and the mapping of element names to the target system.
- [Resume training](../../train/training-advanced.md#resume-training) from a full checkpoint containing the training state. An archive or a weights-only file cannot restore optimizer progress.
- [Freeze](../../freeze/freeze.md) a validated checkpoint for simulation. Compare energy, force and virial predictions before and after export on identical frames.
