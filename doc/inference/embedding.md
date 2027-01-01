# Extract descriptors and fitting features

Use `dp eval-desc` for per-atom descriptors or `dp embed` to include fitting and structural features. Neither command needs reference labels.

Start from a training checkpoint (`.pt`) or a [frozen model](../freeze/freeze.md) (`.pte` or `.pt2`) that includes weights. For a multi-task checkpoint, select the task with `--task`. Compare features from the same model and head so that each column has the same meaning.

Use a NumPy or HDF5 [system](../data/system.md) with the same geometry, types and [model conditions](python.md#supply-model-conditions) as for prediction. For compressed models with state-dependent tables, group frames by charge and multiplicity.

## Save and read a feature file

In the `water/` directory of the {ref}`water example <water-example>`, choose the output you need. Each command processes the two frames in input order.

```sh
dp eval-desc -m model.ckpt-2.pt -s datasets/water/tiny -o desc
dp embed -m model.ckpt-2.pt -s datasets/water/tiny -o embedding.hdf5
```

- `dp eval-desc` writes `desc/tiny.npy` with shape `(2, 192, 70)`. Its axes are frame, atom and descriptor component. The default precision is `native`.
- `dp embed` creates or replaces `embedding.hdf5` with one group per system. The default feature precision is `fp32`. Check each group's `system` attribute for the source path.

For several NumPy systems, pass a parent directory to `-s`. For [HDF5](../data/data-conv.md#hdf5), specify the file or group directly, for example `-s 'converted/water.hdf5#/H2O'`. To combine the formats, use `-f systems.txt` with one system per line.

Output filenames and group names use the final component of each system path. Repeated names receive suffixes such as `_1` and `_2`. Use fresh output paths to keep earlier results.

```python
import h5py

with h5py.File("embedding.hdf5") as file:
    group = file["tiny"]
    print(file.attrs["type_map"], group.attrs["nframes"])
    for key in ("descriptor", "atomic_feature", "structural_feature", "atom_types"):
        print(key, group[key].shape)
```

The example has two frames and 192 atoms. All datasets preserve frame order. The atomic rows follow input atom order.

| Dataset              | Water example shape | Meaning                                             |
| -------------------- | ------------------- | --------------------------------------------------- |
| `descriptor`         | `(2, 192, 70)`      | Local environment vector for each atom              |
| `atomic_feature`     | `(2, 192, 96)`      | Input to the final fitting projection for each atom |
| `structural_feature` | `(2, 96)`           | Sum of the included atomic features in each frame   |
| `atom_types`         | `(2, 192)`          | Indices into the file's `type_map`                  |

The descriptor and fitting widths depend on the model. With no hidden fitting layers, `atomic_feature` is the fitting input. Excluded centers listed in `atom_exclude_types` retain their per-atom features but do not contribute to the sum. For padded systems select rows with `atom_types >= 0`. Features in padding slots have no physical meaning.

## Extract features in Python

Reuse the arrays from [predicting one frame](python.md#predict-one-periodic-frame). Use `model.eval_descriptor(coord, cell, atype)` for the descriptor alone. The `eval_embedding` method returns the descriptor, the atomic features and their masked sum for each frame in one pass without evaluating forces or virials.

```python
with DeepPot("model.ckpt-2.pt") as model:
    descriptor, atomic, structural = model.eval_embedding(coord, cell, atype)

print(descriptor.shape, atomic.shape, structural.shape)
```

The three shapes are `(1, 192, 70)`, `(1, 192, 96)` and `(1, 96)`. When comparing these values with the file, use the same frames and batch size. Floating-point reductions can differ slightly between batches. Set {envvar}`DP_TEST_CHUNK_ATOMS` to `192` for `dp embed` to process one water frame at a time.

To change the output precision, set `dtype` in Python or `--dtype` on the command line. Both accept `fp32`, `fp64` and `native` (the model's output precision). The Python methods use the same defaults as the commands.

## Check model support

Use a non-spin model with a learned descriptor and a fitting network that exposes its final hidden features. Energy, dipole, polarizability, density-of-states and property models can provide these features. For non-energy tasks the structure sum is a summary of features and may differ from the model's physical reduction.

A combined potential such as a ZBL-bridged model exposes the features of its first learned term. A table-only potential has no learned representation. For [Uni-Mol](../model/representations/unimol.md), use a supervised property head. The pretraining head is unavailable through these commands.
