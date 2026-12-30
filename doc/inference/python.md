# Predict energy, forces and virial in Python

Use `DeepPot` with a training checkpoint (`.pt`), an exported program (`.pte`) or a compiled package (`.pt2`). For a multi-task checkpoint, select the task when loading the model, for example `DeepPot("multitask.pt", head="water")`. A [frozen model](../freeze/freeze.md) already selects one task. Use explicit filenames if several models share a prefix.

To select a device for a checkpoint, pass `device` when opening it. For example, `DeepPot("model.pt", device="cuda:1")` uses the second visible GPU. Omit `device` to use the process default set by {envvar}`DEVICE`. A compiled package requires its target device type.

## Predict one periodic frame

Run the Python blocks in order from the `water` directory of the {ref}`water example <water-example>`. The slice `[:1]` selects the first frame while retaining its frame axis. The example uses 192 atoms and orders its types as oxygen (0) and hydrogen (1).

```python
from pathlib import Path

import numpy as np

from deepmd.infer import DeepPot

system = Path("datasets/water/tiny")
coord = np.load(system / "set.000/coord.npy")[:1].reshape(1, -1, 3)
cell = np.load(system / "set.000/box.npy")[:1]
atype = np.loadtxt(system / "type.raw", dtype=int)
type_map = (system / "type_map.raw").read_text().split()

with DeepPot("model.pt2") as model:
    assert model.get_type_map() == type_map == ["O", "H"]
    energy, force, virial = model.eval(coord, cell, atype)

print(energy.shape, force.shape, virial.shape)
print(energy[0, 0], force[0, 0], virial[0, 0])
```

The first line prints `(1, 1) (1, 192, 3) (1, 9)`. The second gives the total energy, the force vector on the first atom and the $xx$ component of the virial. On the CPU example, expect approximately −29888.07 eV, `[0.097875, -0.072738, -0.014458]` eV/Å and −71.12 eV, respectively. Use [independent test data](../test/test.md) to assess accuracy.

## Check the export

Evaluate the same frame with the checkpoint used for freezing. Compare every component in input order. For the DPA4C Nano CPU example, the absolute tolerances below are in eV for energy and virial and in eV/Å for forces. The network weights are single precision.

```python
with DeepPot("model.ckpt-2.pt") as model:
    assert model.get_type_map() == type_map
    reference = model.eval(coord, cell, atype)

tolerances = {"energy": 1e-4, "force": 1e-5, "virial": 1e-4}
for name, actual, expected in zip(
    tolerances, (energy, force, virial), reference, strict=True
):
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=tolerances[name], equal_nan=False
    )
    print(name, np.max(np.abs(actual - expected)))
```

Each line reports the largest absolute difference for one quantity. If the check fails, verify the checkpoint step, task, type map, boundary conditions and inference precision before comparing errors against labels.

## Prepare your own frames

For $B$ frames with $N$ atoms each, pass three arrays to `model.eval(coord, cell, atype)`.

| Input   | Shape       | Meaning                                                                             |
| ------- | ----------- | ----------------------------------------------------------------------------------- |
| `coord` | `(B, N, 3)` | Cartesian coordinates in Å, in input atom order                                     |
| `cell`  | `(B, 9)`    | Three lattice vectors in Å, flattened row by row. Use `None` for nonperiodic frames |
| `atype` | `(N,)`      | Zero-based indices into `model.get_type_map()`, shared by all frames                |

If your data and model list elements in different orders, map each atom's type by element name before calling `eval`. For [mixed types](../data/system.md#mixed-type), pass `mixed_type=True` and `atype` with shape `(B, N)`. Padding slots have type `-1`.

The first three outputs always follow this order for an energy model.

| Output   | Shape       | Meaning                                                      |
| -------- | ----------- | ------------------------------------------------------------ |
| `energy` | `(B, 1)`    | Total energy in eV                                           |
| `force`  | `(B, N, 3)` | Negative coordinate derivatives in eV/Å, in input atom order |
| `virial` | `(B, 9)`    | Total virial in eV, ordered `xx xy xz yx yy yz zx zy zz`     |

Use the [cell volume and sign convention](../test/test.md#evaluate-stress) to convert the virial to stress. Additional outputs follow in this order when present.

- `atomic=True` adds atomic energies `(B, N, 1)` and atomic virials `(B, N, 9)`. These are model contributions. Dividing a frame total by the number of real atoms gives the average per atom.
- A [spin model](../model/outputs/spin.md) takes `spin` in $\mu_B$ with shape `(B, N, 3)` and adds magnetic forces in eV/$\mu_B$ with shape `(B, N, 3)` and a magnetic-site mask `(B, N, 1)`. Use only sites selected by the mask.
- If `model.supports_hessian` is true, `hessian=True` requests the [energy Hessian](../model/outputs/hessian.md) in eV/Å². It comes last, with shape `(B, 3*N, 3*N)` and both axes ordered by atom, then $x,y,z$. Models with `model.has_hessian` return it by default.

Supply any [additional model inputs](embedding.md#supply-model-conditions) required by the selected task. Use `DeepPopulation` for [atomic electron populations](../model/outputs/population.md#predict-populations) and `DeepDensity` for [electron density at query points](../model/outputs/density.md#predict-on-a-grid).

Reuse the model across frames. Give each concurrent worker its own instance. The `with` block releases the model's resources on exit. Call `model.close()` explicitly if you manage its lifetime yourself.

## Request a named output

Use `model.predict(coord, cell, atype, output="energy")` to return a dictionary containing just `energy` with shape `(B, 1)`. This skips force and virial differentiation on a training checkpoint. An exported program retains the computation selected at freeze time. With `output` omitted, `predict` returns the available named quantities.

## Portable weights

For a NumPy reference calculation, save the example's single-task model as a portable `.dp` file. To use YAML, change the destination and the file opened by `DeepPot` to `model.yaml` or `model.yml`. These files contain the model definition and weights without training state.

```python
from deepmd.dpmodel.serialization import save_dp_model
from deepmd.export.serialization import serialize_from_file

save_dp_model("model.dp", serialize_from_file("model.ckpt-2.pt"))
with DeepPot("model.dp") as model:
    numpy_energy = model.predict(coord, cell, atype, output="energy")["energy"]
print(numpy_energy[0, 0])
```

The NumPy reference does not differentiate the energy. Use a checkpoint or an exported program for forces and virials.

## Choosing a neighbor search

Start with the automatic search. The model determines whether its neighborhood has a size limit. Changing the search method keeps that choice. The following options apply to `.pt`, `.pte` and `.pt2` and to the [ASE calculator](../third-party/ase.md#choose-a-neighbor-search).

The `"vesin"` and `"nv"` searches require CPU or NVIDIA CUDA tensors and the corresponding PyTorch bindings. An explicit request fails if that search is unavailable. On ROCm, leave the search on `"auto"` or select a compatible method.

### Bounded neighborhoods

For models with a neighbor limit such as [SE-A](../model/representations/se-e2-a.md), set `nlist_backend` and leave `neighbor_graph_method` at its default.

| `nlist_backend` | Search                                                                                                                 |
| --------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `"auto"`        | Prefer Vesin for one frame and NVALCHEMI for multiple frames. Try the other if unavailable, then use the native search |
| `"native"`      | Search all pairs, including periodic images. Memory use can grow quadratically                                         |
| `"vesin"`       | Use Vesin's cell lists through its PyTorch bindings                                                                    |
| `"nv"`          | Use the CPU or CUDA search provided by `nvalchemi-toolkit-ops`                                                         |

Bounded spin and grid models use the native search by default. With an external ASE neighbor list, leave `nlist_backend` at its default. For ordinary bounded energy models, pass an `ase.neighborlist.NewPrimitiveNeighborList` as `neighbor_list` with the model cutoff, `bothways=True` and `self_interaction=False`. Grid models require the native search.

### Full neighborhoods

For models such as [DPA4](../model/representations/dpa4.md) and [DPA4C](../model/representations/dpa4c.md), set `neighbor_graph_method`. Leave `nlist_backend` at its default and omit `neighbor_list`.

The default `"auto"` selects a search for the device and frame count. Explicit choices are `"vesin"`, `"nv"` (NVALCHEMI), `"cell"`, `"ase"` and `"dense"`. The `"cell"` search runs on the CPU. The `"dense"` search checks every pair and can exhaust memory on large systems. See [NVALCHEMI](../third-party/nvalchemi.md) for batched dynamics and relaxation.
