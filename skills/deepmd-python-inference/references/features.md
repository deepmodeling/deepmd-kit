# Extract atomic descriptors and fitting features

Use the same model, task, type mapping and physical conditions for all
frames that you intend to compare. A feature column depends on the learned
weights. Changing checkpoints can change its meaning. Reference labels are
optional.

## Choose a representation

Use a nonmagnetic model with a learned descriptor. A `.pt` checkpoint is
the simplest source. A `.pte` or `.pt2` archive must retain the weights.
For multi-task checkpoints add `--task NAME`. A combined potential such
as a ZBL bridge uses its first learned term. A table-only potential has
no learned features.

- Use `dp eval-desc` for the per-atom descriptors.
- If the model also exposes the inputs to its final fitting layer,
  `dp embed` saves those inputs, their masked sum per frame and the atom
  type IDs alongside the descriptors. The sum depends on system size.
  A non-energy task may use a different physical reduction.

For Uni-Mol pretraining use validation losses. `DeepEval`, `dp eval-desc`
and `dp embed` do not support the pretraining head. For supervised
property prediction with a Uni-Mol descriptor, see
`dp skills read deepmd-properties references/unimol.md`.

Run in `water/` with `datasets/water/tiny/` and `model.ckpt-2.pt` from the
first DPA4C Nano training run in `dp skills read deepmd-train`. Choose
unused output paths because the commands replace existing files.

```bash
dp eval-desc -m model.ckpt-2.pt -s datasets/water/tiny -o descriptors
dp embed -m model.ckpt-2.pt -s datasets/water/tiny -o embedding.hdf5
```

Use `-s` with a directory for NumPy systems or with a file or group for
HDF5. Directory searches skip HDF5 files. To combine formats, supply
one system per line with `-f systems.txt`. Group names
and NumPy filenames use the system basename with suffixes such as `_1`
for repeated names. For model conditions such as `fparam`, `aparam`
and `charge_spin`, see
`dp skills read deepmd-python-inference references/model-artifacts.md`.

## Verify the saved axes

```python
import h5py
import numpy as np

desc = np.load("descriptors/tiny.npy")
with h5py.File("embedding.hdf5") as file:
    group = file["tiny"]
    print(file.attrs["type_map"], group.attrs["system"], group.attrs["nframes"])
    for name, values in group.items():
        print(name, values.shape, values.dtype)
    np.testing.assert_allclose(group["descriptor"][:], desc, equal_nan=False)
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

Frame and atom order follow the input. Exclude padding (`atom_types < 0`)
from analyses. Centers listed in `atom_exclude_types` can retain individual
features while contributing nothing to the frame sum. Account for these
masks before checking sums on other systems.

## Extract features in memory

Continue in the Python session from “Predict the first water frame” in
`dp skills read deepmd-python-inference`.

```python
with DeepPot("model.ckpt-2.pt") as model:
    descriptor, atomic, structural = model.eval_embedding(coords, cells, types)
print(descriptor.shape, atomic.shape, structural.shape)
```

To request one array, replace the call inside the `with` block with
`descriptor = model.eval_descriptor(coords, cells, types)` or
`atomic = model.eval_fitting_last_layer(coords, cells, types)` and print
only that array's shape. Both methods default to `native` precision. The combined call and
`dp embed` default to `fp32`. Set `dtype` in Python or `--dtype` on the
command line to `native`, `fp32` or `fp64` for the output arrays. Converting
the output cannot recover precision lost in the network. Compare identical
batches when investigating small numerical differences.

`model.eval_typeebd()` reads a learned embedding table for species on
supported models. The DPA4C water model learns type embeddings, but this
method does not expose them. Use `eval_descriptor()` for geometry-dependent
features.
