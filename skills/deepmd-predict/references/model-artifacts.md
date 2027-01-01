# Predict energy, forces and virial in Python

Start in `water/` after the two CPU updates in `quickstart/README.md`.
The first prediction reads the DPA4C Nano checkpoint `model.ckpt-2.pt`
and the input arrays in `datasets/water/tiny/`. It creates no files.

## Predict one periodic frame

```python
from deepmd import infer
from quickstart.check_predictions import read_frame

frame = read_frame(0)
with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    print(session.type_map, session.device, session.precision)
    result = session.predict(frame, outputs=("energy", "force", "virial"))

print(result["energy"][0], result["force"][0, 0], result["virial"][0, 0, 0])
print(result.valid("force").sum())
```

Expect type order O, H and a CPU calculation. The results are total
energy in eV, the first oxygen's force in eV/Å, the xx component of
the virial in eV and a count of 192 valid force vectors. Use
`read_frame(1)` to predict the second configuration. Both frames
come from the training data. To assess accuracy, test independent
systems with `dp skills read deepmd-predict references/held-out-evaluation.md`.

## Select a task and device

Inspect the model with `dp show model.ckpt-2.pt --json`. A preset
defines an architecture. Use trained weights for prediction. An
ordinary single-task checkpoint needs no task name. With a named
checkpoint, select by name or alias. Omitting the name requires an
unambiguous `Default`, including when only one named task exists.

From the separate water copy in
`dp skills read deepmd-train references/multitask.md`, run

```sh
dp show model.ckpt-4.pt --json &&
dp test -m model.ckpt-4.pt --task Water2 -s datasets/water/tiny
```

Use `infer.open_session("model.ckpt-4.pt", task="Water2")` in Python.
Check `session.task` for the selected name `water_2`. Read
`session.input_specs`, `session.output_specs` and `session.feature_specs`
to see which quantities the task declares. The requested combination
must also be available on the selected device for your inputs.

Use an explicit filename if several files share a prefix. A supported
DeePMD-kit 3 `pt-expt` checkpoint can supply weights directly. Check
the model's origin before opening any `.pt`. For a `.pt2` program use
`dp show model.pt2 deployment` to inspect the fixed task and entry
requirements. Keep the original `.pt` for training, extracting features
or preparing another export.

Pass `device="cuda:0"` for the first visible NVIDIA GPU. An explicit
device takes precedence over the process setting `DEVICE`. Check the
actual device on the open session. A program needs a compatible target.
Reuse an open session across compatible frames and close it with a
`with` block. Ordinary host results remain usable after it closes.

## Prepare your own frames

For F frames with S slots each, give `AtomicFrames` the arrays below.
This example reads both water frames as one batch. Replace the file
paths for another periodic system with a fixed type sequence. Preserve
the order of atoms and all per-atom inputs.

```python
from pathlib import Path

import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

system = Path("datasets/water/tiny")
data = system / "set.000"
types = np.loadtxt(system / "type.raw", dtype=int, ndmin=1)
frames = AtomicFrames(
    positions=np.load(data / "coord.npy").reshape(-1, len(types), 3),
    atom_types=types,
    type_map=tuple((system / "type_map.raw").read_text().split()),
    pbc=True,
    cell=np.load(data / "box.npy").reshape(-1, 3, 3),
)
with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    batch = session.predict(frames, outputs=("energy", "force"), batch_size=1)

print(batch["energy"].shape, batch["force"].shape)
print(batch.valid("force").shape, batch.valid("force").sum())
```

Expect shapes `(2,)` and `(2, 192, 3)`. The force validity array has
shape `(2, 192)` and 384 valid rows. `batch_size=1` processes one frame
at a time and returns both frames in order.

- Use Cartesian `positions` in Å with shape `(F, S, 3)` or `(S, 3)` for
  one frame. Periodic `cell` vectors in Å are the rows of a nonsingular
  matrix with shape `(3, 3)` or `(F, 3, 3)`. For isolated molecules,
  use `pbc=False` and omit `cell`.
- `atom_types` has shape `(S,)` for fixed types or `(F, S)` for types
  that vary by frame. Use `real_atom_types.npy` for mixed NPY data.
  The indices refer to the supplied `type_map`. DeePMD-kit maps the
  elements present to model indices without rearranging atoms.
  With no source names, check that the indices already follow the
  model order. `-1` means a vacant slot.
- For data in multiple sets or LMDB, use `dp test` to evaluate the
  complete source. A single `set.000` can contain only part of an
  NPY system.

## Supply model conditions

Pass a mapping as `conditions=` in `AtomicFrames`. Supply only the
inputs required by your task, in the units and order used for training.

| Condition     | Shape       | Meaning                                                    |
| ------------- | ----------- | ---------------------------------------------------------- |
| `fparam`      | `(F, P)`    | P frame parameters                                         |
| `aparam`      | `(F, S, A)` | A parameters for each atom slot                            |
| `charge_spin` | `(F, 2)`    | Total charge in elementary charges, then spin multiplicity |
| `spin`        | `(F, S, 3)` | Magnetic moment vectors in μB                              |
| `grid`        | `(F, G, 3)` | G density query points per frame in Å                      |

A specified zero is an input. Omit an input only if the model provides
the intended default. For example, the DPA4.5 Nano water preset assumes
a neutral singlet when `charge_spin` is absent. The two numbers describe
the whole frame. A magnetic model needs the individual moment vectors
even for zero moments. See `dp skills read deepmd-model references/spin.md`.

A compressed program with state-dependent tables fixes the electronic
state. Explicit values must match it. Use the source checkpoint or a
program with variable inputs to compare states. See
`dp skills read deepmd-data references/molecules.md` for an example
where identical coordinates have different labels.

## Read the results

Use `result[name]` for values, `result.specs[name]` for the quantity
definition and `result.valid(name)` for its valid positions. A single
frame keeps its frame axis. Request at least one quantity. Only
requested names appear in the result.

| Energy-model quantity | Shape          | Units |
| --------------------- | -------------- | ----- |
| `energy`              | `(F,)`         | eV    |
| `force`               | `(F, S, 3)`    | eV/Å  |
| `virial`              | `(F, 3, 3)`    | eV    |
| `atom_energy`         | `(F, S)`       | eV    |
| `atom_virial`         | `(F, S, 3, 3)` | eV    |
| `force_mag`           | `(F, S, 3)`    | eV/μB |

Check availability before requesting optional quantities. The force
is the negative energy gradient. A site that contributes no atomic
energy can still experience a force. Use each output's own validity
array. The virial uses the force axis first with components
`xx xy xz yx yy yz zx zy zz`. Tensile-positive stress is the negative
total virial divided by the absolute cell volume. Compare total
virials before comparing model-specific atomic contributions.

For a differentiable energy model, a full `hessian` has a matrix of
shape `(3N, 3N)` in eV/Å² per frame, where N counts real atoms in
input order. Read `dp skills read deepmd-model references/curvature.md`
for derivative checks. For non-energy tasks, see
`dp skills read deepmd-properties`.

## Request a named output

Use `session.predict(frames, outputs=("energy",))` for total energy
alone. A deployment entry can compute additional quantities internally.
To extract a representation from a source checkpoint, request
`features=("descriptor",)`. When requesting features and outputs
together, use the two separate mappings.

```python
from deepmd import infer
from quickstart.check_predictions import read_frame

with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    result = session.predict(
        read_frame(0), outputs=("force",), features=("descriptor",)
    )
    print(result.outputs["force"].shape, result.features["descriptor"].shape)
```

The DPA4C Nano water example gives a three-component force and a
descriptor for each atom. Check that both shapes start with `(1, 192)`.
For saving features use `dp skills read deepmd-predict references/features.md`.

## Choosing a neighbor search

The model defines its cutoff and any neighbor limits. Use the same
model, precision and boundary conditions when comparing predictions.
For successive frames, `neighbor_skin` in Å allows supported targets
to reuse candidate lists. Leave it at zero for independent frames.
An unsupported reuse request fails when opening the session.

The default `batch_size="auto"` adapts to available device memory.
Use `DP_INFER_BATCH_SIZE` to limit the automatic batch budget in atom
slots. A single frame must still fit. An explicit positive `batch_size`
limits the number of frames per call. Check the full frame count and
the original order after changing batch boundaries.

## Check the export

After producing `details.e.out` and `details.f.out` with the water
checkpoint and freezing the matching CPU program, run

```sh
python quickstart/check_predictions.py --deployed model.pt2
```

Check the largest differences and locations for both energies, all
1,152 force components and all 18 virial components. The two water
frames have no virial labels, so this measures agreement between
predictions. See `dp skills read deepmd-freeze` for deployment checks.
