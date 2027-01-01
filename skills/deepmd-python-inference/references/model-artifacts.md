# Load a task and prepare its inputs

## Identify the model

Use the full filename if several files share a prefix. Inspect the
recorded definition to find the descriptor, fitted quantity, type order
and optional conditions. In the `water/` example, run

```bash
dp show model.ckpt-2.pt --json
dp show model.ckpt-2.pt type-map size observed-type --json
```

Expect a single task, `Default`, with a `dpa4c` descriptor and an `ener`
fitting network. The definition uses `type_map`. The second command
returns the requested attribute `type-map`. Use this ordered list for
integer IDs. With no dataset `type_map.raw`, confirm the original index
convention in `type.raw` for fixed types or `real_atom_types.npy` for mixed types.

| Input                                   | When to use it                                                                                                           |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `.pt` training checkpoint               | Direct predictions, features, fine-tuning or freezing. Restart requires a complete training state.                       |
| `.pte` exported program                 | Predictions using the task and outputs selected at export.                                                               |
| `.pt2` compiled archive                 | Repeated predictions on the target device with a compatible runtime. Retain the checkpoint to freeze for another target. |
| `.dp`, `.yaml` or `.yml` portable model | NumPy reference computation. Derivatives unavailable from the reference can contain NaNs.                                |

A model preset defines an architecture. Predict with trained weights.
For a pretrained model, obtain the file with its reference method, units
and intended physical domain. Check that it covers the selected species
and electronic states. Use `dp skills read deepmd-finetune` to adapt it
and `dp skills read deepmd-freeze` for export and compression.

## Select the task

For a multi-task checkpoint, list the available tasks before choosing
a name or alias. The `model-branch` attribute requires a multi-task
model. Run this example in the separate `water/` directory created by
`dp skills read deepmd-train references/multitask.md`.

```bash
dp show multitask/model.ckpt-4.pt model-branch
dp show multitask/model.ckpt-4.pt type-map descriptor fitting-net --task water_2 --json
dp test -m multitask/model.ckpt-4.pt --task water_2 -s datasets/water/tiny -n 1
```

Open `DeepPot("multitask/model.ckpt-4.pt", head="water_2")` in Python.
Without a selector, multi-task prediction needs a task or alias named
`Default`. Pass `head=0` to evaluate the first recorded task.
A frozen file contains one selected task. Open it without
`head`. Use `DeepEval` from `deepmd.infer` if you want to detect the
output kind automatically. Check `model.output_kind` before interpreting
the fields. Read `dp skills read deepmd-properties` for other quantities.

## Supply the physical conditions

For `B` frames and `N` atom slots, preserve input atom order across all
per-atom arrays. Pass Cartesian coordinates in Å with shape `(B, N, 3)`
or flattened by frame as `(B, 3*N)`.
For a periodic system, flatten the three lattice vectors in Å as rows
into `(B, 9)`. For an isolated system, pass `None` as the cell argument.
Keep periodic and isolated frames in separate calls.

Both `predict` and `eval` accept integer type indices of shape `(N,)`
for shared species or `(B, N)` for frame-dependent types. Keep `-1`
for padded slots during type mapping. Indexing a Python list with `-1`
would select its last element. Exclude these slots when reducing or
plotting atomic results.

Inspect the selected model in Python before preparing optional arrays.
This example runs independently from `water/`.

```python
from deepmd.infer import DeepEval

with DeepEval("model.ckpt-2.pt", device="cpu") as model:
    print(model.output_kind, model.get_type_map(), model.get_rcut())
    print(model.get_dim_fparam(), model.has_default_fparam())
    print(model.get_dim_aparam(), model.has_spin)
    print(
        model.has_chg_spin_ebd(), model.get_dim_chg_spin(), model.has_default_chg_spin()
    )
```

The water model has a 6 Å cutoff and requires only geometry and types.
For other models supply the enabled keywords to `predict` or `eval`
with the same units and order used for training.

| Keyword       | Shape       | Rule                                                                                                                       |
| ------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------- |
| `fparam`      | `(B, P)`    | `P = model.get_dim_fparam()`. Required for positive width without a default. Share one vector with shape `(P,)`.           |
| `aparam`      | `(B, N, Q)` | `Q = model.get_dim_aparam()`. Required for positive width. Share `(N, Q)` across frames or `(Q,)` across atoms and frames. |
| `charge_spin` | `(B, 2)`    | For a frame input, supply each total charge in elementary charges followed by spin multiplicity `2S+1`. Both are integers. |
| `spin`        | `(B, N, 3)` | For `model.has_spin`, pass atomic magnetic moments in Bohr magnetons.                                                      |

If `model.has_chg_spin_ebd()` is true, check `model.get_dim_chg_spin()`.

- For a positive width, give one pair per frame, even for repeated
  states. Use integer charges from −100 to 99 and multiplicity indices
  from 0 to 99. Physical multiplicities start at 1. For isolated molecules
  call `model.predict(coords, None, types, charge_spin=states)`. Each
  frame in the batch can have a different state. Omitting `charge_spin`
  selects `default_chg_spin`, for example `[0, 1]` for a neutral singlet.
  Without a stored default the pair is required.
- A zero width means that the state is built into the tables. If
  `model.requires_uniform_charge_spin` is true, the `.pt2` package can
  rebuild them. Group frames by charge and multiplicity, call the model
  once per group with its pair and restore the original frame order.
  Omitting `charge_spin` selects the stored default.
- With fixed tables, select frames matching the stored state. Omit
  `charge_spin` only in the call to this model. Even a matching explicit
  state is rejected.

Keep the original `charge_spin.npy` files. To run `dp test` on data that
include them, use the checkpoint or a `.pt2` able to rebuild the tables.
The test command groups consecutive frames by state when required. For
isolated molecules keep `nopbc` at the system root. See
`dp skills read deepmd-data references/molecules.md`.

## Request outputs and check a batch

In the original single-task `water/` example, run this in the same Python
session as the first-frame block in `dp skills read deepmd-python-inference`.

```python
with DeepPot("model.ckpt-2.pt") as model:
    batch = model.predict(coords, cells, types, atomic=True)
    subset = model.predict(coords, cells, types, output=("energy", "force"))

assert set(subset) == {"energy", "force"}
for key, atol in (("energy", 1e-4), ("force", 1e-5), ("virial", 1e-4)):
    np.testing.assert_allclose(
        batch[key][:1], result[key], rtol=0, atol=atol, equal_nan=False
    )
assert batch["mask"].all()
for key in ("energy", "virial"):
    total = batch["atom_" + key].sum(axis=1, dtype=np.float64)
    np.testing.assert_allclose(total, batch[key], rtol=0, atol=1e-4, equal_nan=False)
```

The absolute tolerances apply to this single-precision network on CPU.
Use `output="energy"` for energy alone. Named requests determine which
keys are returned, including atomic fields. A live energy model can skip
unrequested derivatives. An exported program retains the computation
chosen during freezing.

| Key                          | Shape                    | Interpretation                                           |
| ---------------------------- | ------------------------ | -------------------------------------------------------- |
| `energy`                     | `(B, 1)`                 | Total energy in eV                                       |
| `force`                      | `(B, N, 3)`              | Cartesian forces in eV/Å                                 |
| `virial`                     | `(B, 9)`                 | Total virial in eV, ordered `xx xy xz yx yy yz zx zy zz` |
| `atom_energy`, `atom_virial` | `(B, N, 1)`, `(B, N, 9)` | Model-specific atomic contributions in eV                |
| `mask`                       | `(B, N, 1)`              | Included atomic centers for this head                    |

For the water model, `model.eval(coords, cells, types)` returns a tuple
of energy, force and virial arrays in that order. With `atomic=True` the tuple
adds the atomic energies and virials. Use the named interface for a
mask or a subset. Use the checkpoint if an archive omits atomic virials.
Compare total virials across models because atomic partitions can differ.
For magnetic forces, Hessians and their units, read
`dp skills read deepmd-interactions`.

## Check portable weights

Choose an unused destination. Converting a single-task `.pt` checkpoint
to a portable `.dp` record uses PyTorch (`serialize_from_file` extracts
the model definition and weights, and `save_dp_model` writes them without
optimizer or exponential moving average (EMA) state):

```python
from deepmd.dpmodel.serialization import save_dp_model
from deepmd.export.serialization import serialize_from_file

save_dp_model("water.dp", serialize_from_file("model.ckpt-2.pt"))
```

Once saved, `DeepPot` evaluates `water.dp` with the NumPy reference
without importing PyTorch. Run this block in the same session from
“Predict the first water frame” in `dp skills read deepmd-python-inference`,
or in a standalone NumPy environment after loading `coords`, `cells`,
`types` and `order`:

```python
from deepmd.infer import DeepPot

with DeepPot("water.dp") as model:
    assert model.get_type_map() == order
    print(model.available_outputs)
    value = model.predict(coords[:1], cells[:1], types, output="energy")
print(value["energy"].item())
```

Expect about −29888.07 eV. Check `model.available_outputs` before
requesting derivatives. The NumPy reference rejects explicit derivative
requests and can return NaN placeholders in the default tuple. Use a
checkpoint or exported program for derivatives.

## Control memory and device placement

Reuse an open model across frames and release it with `with` or `close()`.
Give each concurrent worker its own instance. For PyTorch models,
`device="cuda:0"` selects the first visible GPU. Without `device`, a
`.pt` or `.pte` model follows `DEVICE`. A CPU `.pt2` package stays on CPU.
A CUDA package uses `DEVICE` to select the default GPU. Loading a `.pt2`
package on a different device type fails before execution with an error
naming the compiled target. Run `dp show model.pt2 deployment` to
inspect the recorded target, graph layout and `do_atomic_virial`
without loading the program. To check which GPU executes a prediction,
follow “Optional execution diagnostics” in
`dp skills read deepmd-freeze references/gpu.md`.

If the batch exhausts device memory, set `DP_INFER_BATCH_SIZE` before
running Python. For this water system, `DP_INFER_BATCH_SIZE=192` targets
one frame. The budget counts atoms across frames. A single frame still
has to fit. Reduce `DP_TEST_CHUNK_ATOMS` separately for host memory during
dataset evaluation.

## Choose a neighbor search

For a portable NumPy file, keep its saved neighborhood choice. If the
record lacks that choice, models supporting neighbor limits apply their
saved capacities. DPA4 and DPA4C always use full neighborhoods.
For a supported bounded model file, `neighbor_list` accepts an ASE
`ase.neighborlist.NewPrimitiveNeighborList`. Dedicate a separate instance
to each model because evaluation updates it in place. Live NumPy models
and grids build their own lists.

For `.pt`, `.pte` and `.pt2`, keep the default `"auto"` unless you need a
specific search. Check
`model.metadata["bounded_neighbors"]` and pass the corresponding option
when opening the model. Keep the same cutoff, inputs and output request
when comparing results.

- Full neighborhoods such as DPA4C and DPA4.5 use `neighbor_graph_method`.
  Choose `"cell"` for the native host search, `"ase"` for ASE, `"vesin"`,
  `"nv"` or `"dense"`. Dense all-pairs searches can exhaust memory.
- Bounded neighborhoods use `nlist_backend`. Choose `"native"`, `"vesin"`
  or `"nv"`. For bounded spin models and grids, use `"auto"` or `"native"`.
- Omit external `neighbor_list` objects for grids, full neighborhoods
  and pure Uni-Mol models. In a bounded hybrid with Uni-Mol, the list
  supplies only the local components. Use an external ASE list only
  with `"auto"` or `"native"`.

The `"vesin"` search requires Vesin 0.7.0 or later with its PyTorch
bindings. The `"nv"` search requires NVALCHEMI Toolkit Ops and Warp for the
selected device. For successive frames, `neighbor_skin` in Å allows supported
searches to reuse a neighbor list. See
`dp skills read deepmd-simulation references/ase.md`.
