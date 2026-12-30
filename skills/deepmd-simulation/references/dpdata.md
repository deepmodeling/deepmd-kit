# Label a trajectory with dpdata

Install dpdata in the same environment as DeePMD-kit. Its `dp` driver
reads positions in Å, cells and atom types for an energy model. For
models requiring additional inputs such as per-frame charge and
multiplicity, use `dp skills read deepmd-python-inference`. The driver
does not forward those fields.

```sh
python -m pip install 'dpdata>=0.2.7'
python -c 'import dpdata; print(dpdata.driver.Driver.get_driver("dp"))'
```

Expect `deepmd.integrations.dpdata.DPDriver`. If discovery fails, check
that `python -m pip show dpdata deepmd-kit` reports both packages in the
active environment. The plugin registers `dp`, `deepmd` and `deepmd-kit`.

## Predict and check both frames

In `water/`, prepare `water-check.npz` with `dp skills read deepmd-simulation`.
Pass the whole system to allow batching. Keep predictions separate from
the original labels. Use a fresh output directory.

```python
from pathlib import Path

import dpdata
import numpy as np

frames = dpdata.System("datasets/water/tiny", fmt="deepmd/npy")
labels = frames.predict("model.pt2", driver="dp")
print(labels["atom_names"], labels["energies"])
print(labels["forces"].shape, labels["virials"].shape)
with np.load("water-check.npz") as ref:
    for key, target, atol in [
        ("energies", "energy", 1e-4),
        ("forces", "forces", 1e-5),
        ("virials", "virial", 1e-4),
    ]:
        np.testing.assert_allclose(
            labels[key], ref[target], rtol=0, atol=atol, equal_nan=False
        )
Path("predictions").mkdir()
labels.to("deepmd/npy", "predictions")
```

Expect two total energies in eV, forces of shape `(2, 192, 3)` in eV/Å
and virials of shape `(2, 3, 3)` in eV. The driver matches the input
`atom_names` to model labels by name. The output keeps the input type
numbering, atom order and frame order. Check the names if the model and
trajectory have different type maps. For isolated molecules, confirm
`frames.data.get("nopbc", False)` is true so the driver ignores the cell.
See `dp skills read deepmd-data` for dataset layout.

## Reuse a predictor

For multiple systems, create the potential once. Select the head when
opening a multi-task checkpoint. A frozen single-head export already
contains the selected task. This example checks frame-by-frame evaluation
against the batch.

```python
from deepmd.infer import DeepPot

with DeepPot("model.pt2") as potential:
    for i, frame in enumerate(frames):
        result = frame.predict(potential, driver="dp")
        print(i, result["energies"][0], labels["energies"][i])
```

Compare the two columns within the energy tolerance above. Use `dp test`
on independent labeled data to measure the model's predictive error.
