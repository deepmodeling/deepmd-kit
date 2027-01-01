# Predict energy, forces and virial in Python

Use `DeepPot` with a training checkpoint (`.pt`), an exported program (`.pte`) or a compiled package (`.pt2`). For a multi-task checkpoint, select the task when loading the model, for example `DeepPot("multitask.pt", head="water")`. Omitting `head` selects `Default` by name or alias. Pass `head=0` to evaluate the first recorded task. A [frozen model](../freeze/freeze.md) already selects one task. Use explicit filenames if several models share a prefix.

To select a device for a checkpoint, pass `device` when opening it. For example, `DeepPot("model.pt", device="cuda:1")` uses the second visible GPU. Omit `device` to use the process default set by {envvar}`DEVICE`. A compiled package requires its target device type.

## Predict one periodic frame

Run this block from the `water` directory of the {ref}`water example <water-example>` after training. It evaluates `model.ckpt-2.pt` directly without freezing. The slice `[:1]` selects the first frame while retaining its frame axis. The example uses 192 atoms and orders its types as oxygen (0) and hydrogen (1).

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-predict -->
end-before: <!-- /water-predict -->
---
```

The first line gives the shapes `(1, 1) (1, 192, 3) (1, 9)`. The second gives the energy, the first force vector and the $xx$ component of the virial.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-prediction -->
end-before: <!-- /water-prediction -->
---
```

Use [independent test data](../test/test.md) to assess accuracy.

## Check the export

After [freezing `model.ckpt-2.pt` to `model.pt2`](../freeze/freeze.md), run the block below in the same Python session to compare every component in input order against the checkpoint prediction above. For the DPA4C Nano CPU example, the absolute tolerances below are in eV for energy and virial and in eV/Å for forces. The network weights are single precision.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-check -->
end-before: <!-- /water-check -->
---
```

Each line reports the largest absolute difference for one quantity. If the check fails, verify the checkpoint step, task, type map, boundary conditions and inference precision before comparing errors against labels.

## Prepare your own frames

For $B$ frames with $N$ atoms each, pass three arrays to `model.eval(coord, cell, atype)`.

| Input   | Shape       | Meaning                                                                             |
| ------- | ----------- | ----------------------------------------------------------------------------------- |
| `coord` | `(B, N, 3)` | Cartesian coordinates in Å, in input atom order                                     |
| `cell`  | `(B, 9)`    | Three lattice vectors in Å, flattened row by row. Use `None` for nonperiodic frames |
| `atype` | `(N,)`      | Zero-based indices into `model.get_type_map()`, shared by all frames                |

For [frame-dependent types](../data/system.md#mixed-type), pass an integer array of shape `(B, N)` to `eval` or `predict`. If the data and model list elements in different orders, remap the nonnegative indices by element name. Preserve the padding index `-1` and exclude padded rows from analysis.

Supply any [model conditions](#supply-model-conditions) required by the selected task. Reuse the model across frames. Give each concurrent worker its own instance. The `with` block releases the model's resources on exit. Call `model.close()` explicitly if you manage its lifetime yourself.

### Supply model conditions

Pass the following keyword arguments to `eval` or `predict` as needed. The model reports the widths $P$ and $A$ through `get_dim_fparam()` and `get_dim_aparam()`. See [inputs and labels](../data/system.md#inputs-and-labels) for the corresponding on-disk layouts.

| Keyword       | Python shape | When required                                                                    |
| ------------- | ------------ | -------------------------------------------------------------------------------- |
| `fparam`      | `(B, P)`     | The model takes frame parameters and has no `default_fparam`                     |
| `aparam`      | `(B, N, A)`  | The model takes atomic parameters                                                |
| `charge_spin` | `(B, 2)`     | The model takes total charge and spin multiplicity and has no `default_chg_spin` |
| `spin`        | `(B, N, 3)`  | A spin model requires a magnetic moment in $\mu_B$ per atom                      |

Use `(P,)` to share frame parameters. For atomic parameters, use `(N, A)` to share a set of rows across frames or `(A,)` to share one vector across all atoms and frames. Keep the component axis even for a single value, for example `(B, N, 1)`.

Each `charge_spin` row holds `[charge, multiplicity]` for one frame. Use integer charges from −100 to 99 and integer multiplicities from 0 to 99. Physical multiplicities start at 1. For an explicit PyTorch input, supply one pair per frame, even when the states match. A flat `(2*B,)` array also works in frame order. The NumPy reference accepts one shared pair as well.

For a [linear combination](../model/interactions/linear.md#check-compatibility), omit a parameter only if the terms that use it share a default. For [compressed DPA4C](../model/representations/dpa4c.md#model-compression) with fixed tables, omit `charge_spin`. If the package can rebuild its tables, group frames by state and pass one state per call.

### Read the results

For an energy model, `eval` returns the following three arrays first.

| Output   | Shape       | Meaning                                                      |
| -------- | ----------- | ------------------------------------------------------------ |
| `energy` | `(B, 1)`    | Total energy in eV                                           |
| `force`  | `(B, N, 3)` | Negative coordinate derivatives in eV/Å, in input atom order |
| `virial` | `(B, 9)`    | Total virial in eV, ordered `xx xy xz yx yy yz zx zy zz`     |

Use the [cell volume and sign convention](../test/test.md#evaluate-stress) to convert the virial to stress. Additional outputs follow in this order when present.

- `atomic=True` adds atomic energies `(B, N, 1)` and atomic virials `(B, N, 9)`. These are model contributions. If a Python export omits `atom_virial` from `model.available_outputs`, request the energies alone with `model.predict(coord, cell, atype, output="atom_energy")`.
- A [spin model](../model/outputs/spin.md) adds magnetic forces in eV/$\mu_B$ with shape `(B, N, 3)` and a magnetic-site mask `(B, N, 1)`. Use only sites selected by the mask.
- If `model.supports_hessian` is true, `hessian=True` requests the [energy Hessian](../model/outputs/hessian.md) in eV/Å². It comes last, with shape `(B, 3*N, 3*N)` and both axes ordered by atom, then $x,y,z$. Models with `model.has_hessian` return it by default.

Use `DeepPopulation` for [atomic electron populations](../model/outputs/population.md#predict-populations) and `DeepDensity` for [electron density at query points](../model/outputs/density.md#predict-on-a-grid).

## Request a named output

Use `model.predict(coord, cell, atype, output="energy")` to return a dictionary containing just `energy` with shape `(B, 1)`. This skips force and virial differentiation on a training checkpoint. An exported program retains the computation selected at freeze time. For an ordinary energy model the default outputs are `energy`, `force` and `virial`. Inspect `model.available_outputs` and pass `output` to request additional fields.

(portable-weights)=

## Portable weights

A portable `.dp`, `.yaml` or `.yml` file stores the model definition and weights without training state. Converting a `.pt` training checkpoint to a portable file requires PyTorch:

```python
from deepmd.dpmodel.serialization import save_dp_model
from deepmd.export.serialization import serialize_from_file

save_dp_model("model.dp", serialize_from_file("model.ckpt-2.pt"))
```

Once saved, `DeepPot` evaluates the portable file with the [NumPy reference](../install/install-from-source.md#numpy-reference) without importing PyTorch. Run this block in the same session or in a standalone NumPy environment:

```python
from pathlib import Path

import numpy as np

from deepmd.infer import DeepPot

system = Path("datasets/water/tiny")
coord = np.load(system / "set.000/coord.npy")[:1].reshape(1, -1, 3)
cell = np.load(system / "set.000/box.npy")[:1]
atype = np.loadtxt(system / "type.raw", dtype=int)

with DeepPot("model.dp") as model:
    assert model.get_type_map() == ["O", "H"]
    numpy_energy = model.predict(coord, cell, atype, output="energy")["energy"]
print(numpy_energy[0, 0])
```

To use YAML instead of `.dp`, change the filename to `model.yaml` or `model.yml` in both steps. For a live NumPy model, use `serialize_model` from `deepmd.dpmodel.serialization` to record its neighbor selection with its weights.
Pass the resulting record to `save_dp_model`. Saving only the inner weights from `model.serialize()` omits the selection and can restore legacy neighbor limits.

With portable weights, `eval` fills the unavailable force and virial arrays with `NaN`, and explicit derivative requests raise an error. Request only `energy` with `predict` as above for a NumPy calculation. Use a checkpoint or exported program for derivatives.

## Choosing a neighbor search

Start with the automatic search. The model determines whether its neighborhood has a size limit. Changing the search method keeps that choice. The following options apply to `.pt`, `.pte` and `.pt2` and to the [ASE calculator](../third-party/ase.md#choose-a-neighbor-search).

The `"vesin"` and `"nv"` searches require CPU or NVIDIA CUDA tensors and the corresponding PyTorch bindings. The `"vesin"` search requires Vesin 0.7.0 or later. An explicit request fails if that search is unavailable. On ROCm, leave the search on `"auto"` or select a compatible method.

### Bounded neighborhoods

For models with a neighbor limit such as [SE-A](../model/representations/se-e2-a.md), set `nlist_backend` and leave `neighbor_graph_method` at its default.

| `nlist_backend` | Search                                                                                                                  |
| --------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `"auto"`        | Prefer Vesin for one frame and NVALCHEMI for multiple frames. Try the other library if the preferred one is unavailable |
| `"native"`      | Search all pairs, including periodic images. Memory use can grow quadratically                                          |
| `"vesin"`       | Use Vesin's cell lists through its PyTorch bindings                                                                     |
| `"nv"`          | Use the CPU or CUDA search provided by `nvalchemi-toolkit-ops`                                                          |

If neither library is available, the automatic search for ordinary bounded models chooses between all pairs and a cell list based on system size and device.

For bounded spin and grid models, leave `nlist_backend` on `"auto"` or set it to `"native"`. Omit `neighbor_list` for grids and for [Uni-Mol](../model/representations/unimol.md) alone. Uni-Mol uses the complete molecule. In a bounded hybrid with Uni-Mol, only the local components use the external list.

For an ordinary bounded energy model, you can pass a dedicated `ase.neighborlist.NewPrimitiveNeighborList` as `neighbor_list`. Use the model cutoff, `bothways=True` and `self_interaction=False`. Leave `nlist_backend` at its default. Evaluation updates the list's cache and may change its cutoffs and pair options. Keep a separate list for each model instance.

### Full neighborhoods

For models such as [DPA4](../model/representations/dpa4.md) and [DPA4C](../model/representations/dpa4c.md), set `neighbor_graph_method`. Leave `nlist_backend` at its default and omit `neighbor_list`.

At exactly the cutoff, `"ase"`, `"vesin"` and `"nv"` exclude the pair, while `"dense"` and `"cell"` include it. Models that count neighbors can give different predictions at this boundary. To reproduce a calculation, set `neighbor_graph_method` to the same search on both runs.

The default `"auto"` selects a search for the device, frame count and number of atoms per frame. Explicit choices are `"vesin"`, `"nv"` (NVALCHEMI), `"cell"`, `"ase"` and `"dense"`. The `"cell"` search runs on the CPU. The `"dense"` search checks every pair and can exhaust memory on large systems. See [NVALCHEMI](../third-party/nvalchemi.md) for batched dynamics and relaxation.
