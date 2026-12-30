# Python interface

> [!NOTE]
> See [Environment variables](../env.md) for the runtime environment variables.

Use `DeepPot` to evaluate an energy model from a training checkpoint
(`.pt`) or a [frozen model](../freeze/freeze.md) (`.pt2` or `.pte`).
Pass `head="water"` to select the `water` branch of a multi-task checkpoint.

The example assumes a type map of `["O", "H"]`. Coordinates and cell
vectors are in Å. Use `None` for the cell of a nonperiodic system.

```python
import numpy as np

from deepmd.infer import DeepPot

dp = DeepPot("model.pt")
coord = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.5], [1.0, 0.0, 3.0]]])
cell = (10 * np.eye(3)).reshape(1, 9)
atype = [1, 0, 1]
e, f, v = dp.eval(coord, cell, atype)
```

For a standard energy model, `e` is the total energy in eV with shape
`(nframes, 1)`, `f` contains forces in eV/Å with shape `(nframes, natoms, 3)`,
and `v` is the virial in eV with shape `(nframes, 9)`. Forces follow the
input atom order. Reuse the model instance across frames.

For batched molecular dynamics and relaxation with graph models, see
[nvalchemi](../third-party/nvalchemi.md).

## Portable weights

Use a portable model file (`.dp`, `.yaml` or `.yml`) for NumPy reference
calculations. For example, save the weights of a single-task checkpoint
and evaluate its energy on the same frame.

```python
from deepmd.dpmodel.serialization import save_dp_model
from deepmd.infer.reader import read_model

save_dp_model("model.dp", read_model("model.pt"))
reference = DeepPot("model.dp")
energy = reference.eval(coord, cell, atype)[0]
```

The portable file omits training state. NumPy does not differentiate the
energy with respect to coordinates or cell vectors. Use the checkpoint
or an exported program when you need forces and virials.

## Descriptors and embeddings

For a non-spin model with a descriptor, use `eval_descriptor` to return
the per-atom descriptor matrix. The command-line equivalent is
[`dp eval-desc`](../test/test.md#evaluate-descriptors).

```python
descriptors = dp.eval_descriptor(coord, cell, atype)
```

For models with graph support, [`eval_embedding`](embedding.md) returns
the descriptor, per-atom feature and per-structure feature in one pass.
Both methods accept `dtype="fp32"`, `"fp64"` or `"native"`.
The default is `"native"` for descriptors and `"fp32"` for embeddings.

## Model deviation

Evaluate [model deviation](../test/model-deviation.md) with an ensemble
of independently trained models that use the same type map.

```python
from deepmd.infer import calc_model_devi

models = [DeepPot("model.000.pt"), DeepPot("model.001.pt")]
model_devi = calc_model_devi(coord, cell, atype, models)
```

## Choosing a neighbor search

### Fixed-size neighbor lists

For a `.pt`, `.pt2` or `.pte` model with a fixed-size neighbor list, both
`DeepPot` and the ASE calculator accept `nlist_backend`. The default,
`"auto"`, selects an available search for the input batch. For a single
frame it tries Vesin, then NV, then the native search. For multiple frames it
tries NV, then Vesin, then the native search. Virtual-atom spin models
accept `"auto"` and `"native"` and use the native
search for both.

Without an optional search library,
the native extended-coordinate search has quadratic cost in the number of
atoms (including periodic images).

| `nlist_backend` | Neighbor search                                                                                                                                                                             |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"auto"`        | Select by availability and frame count.                                                                                                                                                     |
| `"native"`      | Use the native extended-coordinate builder for neighbor-list inputs.                                                                                                                        |
| `"vesin"`       | Use Vesin's cell-list search, which scales as $O(N)$ at fixed density and cutoff. Install `vesin[torch]>=0.6`. Explicitly requesting Vesin without the Torch bindings raises `ImportError`. |
| `"nv"`          | Use the CPU or CUDA search provided by `nvalchemi-toolkit-ops`.                                                                                                                             |

```py
from deepmd.calculator import DP
from deepmd.infer import DeepPot

dp = DeepPot("model.pt2", nlist_backend="vesin")
atoms.calc = DP(model="model.pt2", nlist_backend="vesin")
```

Here `atoms` is an ASE `Atoms` object.

To supply an external neighbor list for a fixed-size model, use
{class}`ase.neighborlist.NewPrimitiveNeighborList` with the model cutoff.
Leave `nlist_backend` at its default.

```python
from ase.neighborlist import NewPrimitiveNeighborList

neighbor_list = NewPrimitiveNeighborList(
    cutoffs=dp.get_rcut(), bothways=True, self_interaction=False
)
dp = DeepPot("model.pt2", neighbor_list=neighbor_list)
```

### Full neighbor graphs

For graph models, including DPA4/SeZM, DPA4.5 and DPA4C, use
`neighbor_graph_method` with `DeepPot` or the [ASE calculator](../third-party/ase.md#choose-a-neighbor-search).
Leave `nlist_backend` at its default and omit `neighbor_list`.

```py
dp = DeepPot("model.pt2", neighbor_graph_method="auto")
```

The choices are `"auto"`, `"vesin"`, `"nv"`, `"cell"`, `"ase"` and `"dense"`.
Every method includes all neighbors within the cutoff. The `"dense"` search
checks all pairs and can require substantial memory for large systems.
It keeps the full graph even when a fixed-size neighbor list would omit
neighbors.
