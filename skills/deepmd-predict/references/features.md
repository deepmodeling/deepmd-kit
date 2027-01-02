# Extract atomic descriptors and fitting features

Use the same model, task, type mapping and physical conditions for all
frames that you intend to compare. A feature column depends on the learned
weights. Changing checkpoints can change its meaning. Reference labels are
optional.

## Choose a representation

Use a nonmagnetic `.pt` checkpoint with a learned descriptor and a fitting
network that exposes the inputs to its final projection. For multi-task
checkpoints add `--task NAME`. A combined potential such as a ZBL bridge
uses its first learned term. A table-only potential has no learned features.

Use `dp embed` to save descriptors, fitting inputs, the sum over contributing
atoms in each frame and atom type IDs. The sum depends on system size.
A non-energy task may use a different physical reduction.

For Uni-Mol pretraining use validation losses. For supervised
property prediction with a Uni-Mol descriptor, see
`dp skills read deepmd-properties references/unimol.md`.

Run in `water/` with `datasets/water/tiny/` and `model.ckpt-2.pt` from the
first DPA4C Nano training run in `dp skills read deepmd-train`. Choose
a fresh output path to preserve earlier results.

```bash
dp embed -m model.ckpt-2.pt -s datasets/water/tiny -o embedding.hdf5
```

Use `-s` for a directory containing DeePMD NPY systems or LMDB
databases, or list one search root per nonempty line with `-f systems.txt`.
Relative paths start at the working directory. Each root is searched
recursively and repeated selections count again. Groups
use source basenames and, where available, LMDB system IDs. Name
collisions add a numeric suffix. Read the attributes `source_index`,
`system` and `system_id` for the source identity and `frame` for the
original frame indices. For conditions such as `fparam`, `aparam`
and `charge_spin`, see
`dp skills read deepmd-predict references/model-artifacts.md`.

## Verify the saved axes

```python
import h5py
import numpy as np

with h5py.File("embedding.hdf5") as file:
    group = file["tiny"]
    print(file.attrs["type_map"], group.attrs["system"], group.attrs["nframes"])
    for name, values in group.items():
        print(name, values.shape, values.dtype)
    assert group["descriptor"].shape == (2, 192, 70)
    atom = group["atomic_feature"][:]
    frame = group["structural_feature"][:]
    np.testing.assert_allclose(atom.sum(axis=1), frame, atol=5e-4, equal_nan=False)
```

The example has two frames, 192 atoms and no masked centers. The sum
check allows for different single-precision summation orders.

| HDF5 dataset         | Water shape    | Axes                                             |
| -------------------- | -------------- | ------------------------------------------------ |
| `descriptor`         | `(2, 192, 70)` | Frame, atom, descriptor component                |
| `atomic_feature`     | `(2, 192, 96)` | Frame, atom, fitting component                   |
| `structural_feature` | `(2, 96)`      | Frame, fitting component                         |
| `atom_types`         | `(2, 192)`     | Frame, atom. Values index the file's `type_map`. |

Each group preserves frame and atom order. Use `descriptor_valid` and
`atomic_feature_valid` to select defined rows. The frame sum uses the
rows marked by `structural_feature_contributors`. An excluded center
may still have an individual feature. Check `structural_feature_valid`
before using each sum.

For `layout="packed"`, the source has variable or unknown stored
widths. Read slot rows for frame `i` from `slot_offsets[i]` up to but
excluding `slot_offsets[i + 1]`. For `layout="dense"`, index the first
axis by frame. In both layouts a negative type identifies a vacancy.

## Extract features in memory

From `water/`, open the checkpoint to request the descriptor for
the first frame. Use the same atom order to compare it with the file.

```python
from deepmd import infer
from quickstart.check_predictions import read_frame

with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    result = session.predict(read_frame(0), features=("descriptor",))
    print(result["descriptor"].shape)
```

Expect `(1, 192, 70)` for the Nano checkpoint. Use `session.feature_specs`
to check other available representations. The output precision of
`dp embed` defaults to `fp32`. Set `--dtype` to `native`, `fp32` or
`fp64` to select storage precision. Converting the output cannot recover
precision lost during inference.
