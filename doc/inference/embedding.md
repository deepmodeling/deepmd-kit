# Extract descriptors and fitting features

Use `dp eval-desc` for [descriptors alone](../test/test.md#evaluate-descriptors). Use `dp embed` for the descriptor, the input to the final fitting projection and a feature vector for the whole structure. Neither command needs reference labels.

Start from a training checkpoint (`.pt`) or a [frozen model](../freeze/freeze.md) (`.pte` or `.pt2`) that includes weights. For a multi-task checkpoint, select the task with `--task`. Compare features from the same model and head so that each column has the same meaning.

## Save and read a feature file

From the `water` directory of the {ref}`water example <water-example>`, run the following command for both frames.

```sh
dp embed -m model.ckpt-2.pt -s datasets/water/tiny -o embedding.hdf5
```

The command creates or replaces the HDF5 file. It names each group after its system directory. To process several systems, pass a parent directory to `-s` or replace `-s datasets/water/tiny` with `-f systems.txt` and list one directory per line. Repeated names receive suffixes such as `_1` and `_2`. Check each group's `system` attribute for the original path.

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

Reuse the arrays from [predicting one frame](python.md#predict-one-periodic-frame). The three arrays returned by `eval_embedding` have the same order as the first three rows of the table. The method computes them in one pass without evaluating forces or virials.

```python
with DeepPot("model.ckpt-2.pt") as model:
    descriptor, atomic, structural = model.eval_embedding(coord, cell, atype)

print(descriptor.shape, atomic.shape, structural.shape)
```

The three shapes are `(1, 192, 70)`, `(1, 192, 96)` and `(1, 96)`. When comparing these values with the file, use the same frames and batch size. Floating-point reductions can differ slightly between batches. Set {envvar}`DP_TEST_CHUNK_ATOMS` to `192` for `dp embed` to process one water frame at a time.

To change the output precision, set `dtype` in Python or `--dtype` on the command line. Both accept `fp32`, `fp64` and `native` (the model's output precision). Embeddings default to `fp32`. Descriptors requested alone default to `native`.

## Supply model conditions

Include the same [system fields](../data/system.md) used for prediction. In the table, $B$ is the number of frames, $N$ is the number of atoms, and the model reports the widths $P$ and $Q$ through `get_dim_fparam()` and `get_dim_aparam()`.

| File in each set  | Python keyword | Shape       | When required                                                                    |
| ----------------- | -------------- | ----------- | -------------------------------------------------------------------------------- |
| `fparam.npy`      | `fparam`       | `(B, P)`    | The model takes frame parameters and has no `default_fparam`                     |
| `aparam.npy`      | `aparam`       | `(B, N, Q)` | The model takes atomic parameters                                                |
| `charge_spin.npy` | `charge_spin`  | `(B, 2)`    | The model takes total charge and spin multiplicity and has no `default_chg_spin` |

Each `charge_spin` row is a pair `[charge, multiplicity]`. For a linear combination, all conditioned terms must agree on a default to use it implicitly. Otherwise supply the pair explicitly. For compressed tables that depend on this pair, use one state per call and group systems by state.

## Check model support

Use a non-spin model with a learned descriptor and a fitting network that exposes its final hidden features. Energy, dipole, polarizability, density-of-states and property models can provide these features. For non-energy tasks the structure sum is a summary of features and may differ from the model's physical reduction.

A combined potential such as a ZBL-bridged model exposes the features of its first learned term. A table-only potential has no learned representation. For a Uni-Mol pretraining head, request only the descriptor with `eval_descriptor` or `dp eval-desc`.
