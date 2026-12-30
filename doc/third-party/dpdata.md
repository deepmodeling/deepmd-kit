# Label a trajectory with dpdata

Install [dpdata](https://github.com/deepmodeling/dpdata) 0.2.7 or later in
the DeePMD-kit environment. Use `System.predict` to make a separate labeled
system while keeping the input frames and any reference labels intact.

The `dp` driver passes only coordinates, the cell and fixed atom types.
Use it when any model defaults describe every frame. For per-frame
types, charge and multiplicity, magnetic moments or other model inputs,
use [`DeepPot.predict`](../inference/python.md#supply-model-conditions).

## Predict the water frames

Run this in the `water` directory from the {doc}`quick start <../getting-started/quick_start>`.
Use the [frozen model](../freeze/freeze.md) and the complete `datasets/water/tiny/` directory.

```python
import dpdata

frames = dpdata.System("datasets/water/tiny", fmt="deepmd/npy")
labels = frames.predict("model.pt2", driver="dp")
print(labels["atom_names"], labels["energies"])
print(labels["forces"][0, 0], labels["virials"][0])
labels.to("deepmd/npy", "predictions")
```

Expect two total energies in eV, forces of shape `(2, 192, 3)` in eV/Å and
virials of shape `(2, 3, 3)` in eV. The first energy, first atom's force
and first virial should match [Python inference](../inference/python.md).
Use a fresh output directory for each set of predictions.

## Reuse a model across systems

The driver matches `atom_names` to the model's type map by name. The output
keeps the input atom order and type numbering. Check element names before
prediction, especially if two data sources number elements differently.
For an isolated system, set `nopbc` in the input system so the driver ignores
the cell.

Pass each complete `System` to the same open predictor to allow batching.
Add other `dpdata.System` instances to `systems` for additional trajectories.

```python
from deepmd.infer import DeepPot

systems = [frames]
with DeepPot("model.pt2") as potential:
    for system in systems:
        result = system.predict(potential, driver="dp")
        print(result["energies"])
```

To compare against reference labels and compute errors,
use [`dp test`](../test/test.md).
