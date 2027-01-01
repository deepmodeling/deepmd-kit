# Label a trajectory with dpdata

Install dpdata in the same environment as DeePMD-kit. Its `dp` driver
reads positions in Å, cells and a fixed atom type sequence. Check the
source files before loading. A reader can omit `charge_spin.npy` or
other conditions. The driver can reject unsupported fields only when
they reach `frames.data`. Verify that any defaults describe every frame.

For per-frame types, charge and multiplicity, spin vectors or frame
or atomic parameters, load the arrays explicitly in trajectory order
and use `DeepPot.predict` as in `dp skills read deepmd-python-inference`.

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

## Reuse a multi-task predictor

For a multi-task checkpoint, select the task when opening the model.
Run this example from the separate `water/` directory containing
`multitask/model.ckpt-4.pt` and `datasets/water/tiny/` from
`dp skills read deepmd-train references/multitask.md`.

```python
import dpdata
import numpy as np
from deepmd.infer import DeepPot

frames = dpdata.System("datasets/water/tiny", fmt="deepmd/npy")
with DeepPot("multitask/model.ckpt-4.pt", head="water_2") as potential:
    batch = frames.predict(potential, driver="dp")
    for i, frame in enumerate(frames):
        single = frame.predict(potential, driver="dp")
        np.testing.assert_allclose(
            single["energies"][0],
            batch["energies"][i],
            rtol=0,
            atol=1e-4,
            equal_nan=False,
            err_msg=f"Frame {i}",
        )
```

Each check compares two evaluations of the same task within 0.0001 eV.
`water-check.npz` belongs to the single-task model. Use `dp test` on
independent labeled data to measure predictive error.
