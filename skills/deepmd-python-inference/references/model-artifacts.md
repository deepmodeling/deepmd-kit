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
convention before using `type.raw`.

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
`Default`. A frozen file contains one selected task. Open it without
`head`. Use `DeepEval` from `deepmd.infer` if you want to detect the
output kind automatically. Check `model.output_kind` before interpreting
the fields. Read `dp skills read deepmd-properties` for other quantities.

## Supply the physical conditions

For `B` frames and `N` atom slots, preserve input atom order across all
per-atom arrays. Pass Cartesian coordinates in Å with shape `(B, N, 3)`.
For a periodic system, flatten the three lattice vectors in Å as rows
into `(B, 9)`. For an isolated system, pass `None` as the cell argument.
Keep periodic and isolated frames in separate calls.

Fixed species use a vector of `N` model type indices. For frame-dependent
types pass an integer array of shape `(B, N)` to `predict`. With `eval`,
also set `mixed_type=True`. For padded slots preserve `-1` during type
mapping. Indexing a Python list with `-1` would select its last element.
Exclude these slots when reducing or plotting atomic results.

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

| Keyword       | Shape       | Rule                                                                                                                                       |
| ------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `fparam`      | `(B, P)`    | `P = model.get_dim_fparam()`. Required for positive width without a default. Share one vector with shape `(P,)`.                           |
| `aparam`      | `(B, N, Q)` | `Q = model.get_dim_aparam()`. Required for positive width. Share `(N, Q)` across frames or `(Q,)` across atoms and frames.                 |
| `charge_spin` | `(B, 2)`    | For charge-conditioned models, supply one integer pair per frame, total charge in elementary charges followed by spin multiplicity `2S+1`. |
| `spin`        | `(B, N, 3)` | For `model.has_spin`, pass atomic magnetic moments in Bohr magnetons.                                                                      |

For an isolated molecule with charge conditioning, call
`model.predict(coords, None, types, charge_spin=states)`. Verify
`model.has_chg_spin_ebd()` first. An omitted state can silently select
`default_chg_spin`, for example `[0, 1]` for a neutral singlet. Without
a stored default the pair is required. Check `charge_spin.npy` in each
`set.*` directory and the `nopbc` marker at the system root. Compare
explicit conditions with
`dp test` as in `dp skills read deepmd-data references/molecules.md`.
When a compressed model folds the condition into tables, use one state
per call. Group frames by state and restore their original order afterward.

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

For the single-task water checkpoint, choose an unused destination and
reuse `coords`, `cells` and `types` from the first-frame block.

```python
from deepmd.dpmodel.serialization import save_dp_model
from deepmd.export.serialization import serialize_from_file

save_dp_model("water.dp", serialize_from_file("model.ckpt-2.pt"))
with DeepPot("water.dp") as model:
    assert model.get_type_map() == order
    value = model.predict(coords[:1], cells[:1], types, output="energy")
print(value["energy"].item())
```

Expect about −29888.07 eV. Use a checkpoint or exported program for
energy derivatives. For another model, verify the requested fields are
available and finite before using them.

## Control memory and device placement

Reuse an open model across frames and release it with `with` or `close()`.
Give each concurrent worker its own instance. Select the checkpoint
device explicitly, for example `device="cuda:0"` for the first visible
GPU, or use the process default set by `DEVICE`. Check
`dp skills read deepmd-install` for device and library diagnostics.

If the batch exhausts device memory, set `DP_INFER_BATCH_SIZE` before
running Python. For this water system, `DP_INFER_BATCH_SIZE=192` targets
one frame. The budget counts atoms across frames. A single frame still
has to fit. Reduce `DP_TEST_CHUNK_ATOMS` separately for host memory during
dataset evaluation.

Start with automatic neighbor search. To compare implementations on a
checkpoint, use `neighbor_graph_method` for full neighborhoods such as
DPA4C and DPA4.5 (`"cell"`, `"ase"`, `"vesin"`, `"nv"` or `"dense"`).
For bounded models use `nlist_backend` (`"native"`, `"vesin"` or `"nv"`).
`"nv"` selects NVALCHEMI. Dense all-pairs searches can exhaust memory.
Keep the same cutoff, inputs and output request when comparing results.
