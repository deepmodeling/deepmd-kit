# DPA-ADAPT: Atomistic DPA Adaptation for Property Tasks

DPA-ADAPT adapts pretrained DPA models to atomistic property prediction
tasks. Use the `dpa_adapt` Python package or the `dpa-adapt` command
(short alias `dpaad`). The toolkit prepares the DeePMD training input
for neural models.

## Installation

```bash
pip install 'deepmd-kit[dpa-adapt]'
```

This installs PyTorch, scikit-learn, dpdata, ASE and RDKit alongside DeePMD-kit.
For GPU use, install your preferred PyTorch build first.

## Quickstart

Supply the path to your pretrained DPA checkpoint as `pretrained="model.pt"`
in Python or `--pretrained model.pt` on the command line. The model's type
map must cover the elements in the dataset. The
[QM9 HOMO–LUMO gap example](../../examples/dpa_adapt/) includes training
and test data for two strategies.

For a multi-task checkpoint, list the branches before choosing the source
for adaptation.

```bash
dp show multitask.pt model-branch
```

Use `model_branch` (`--model-branch`) for descriptor extraction,
`frozen_sklearn`, `frozen_head` and `finetune`. For `mft`, select an
energy branch with `aux_branch` (`--aux-branch`). Omit these options for
a single-task checkpoint.

## Fine-tuning strategies

| Strategy         | What is trained                                                          |
| ---------------- | ------------------------------------------------------------------------ |
| `frozen_sklearn` | A scikit-learn regressor on pooled descriptors                           |
| `frozen_head`    | A new property head with the descriptor held fixed                       |
| `finetune`       | The descriptor and a new property head together                          |
| `mft`            | A shared descriptor, a downstream head and an auxiliary force-field head |

### frozen_sklearn

Use a pretrained descriptor to fit a scikit-learn regressor without a
DeePMD training run.

```python
from dpa_adapt import DPAFineTuner

model = DPAFineTuner(
    pretrained="model.pt",
    strategy="frozen_sklearn",
    predictor="rf",
    pooling="mean",
    seed=42,
)
model.fit(train_data="/data/train/*", target_key="homo")
pred = model.predict(data="/data/test")
metrics = model.evaluate(data="/data/test")
```

| Parameter      | Type            | Default  | Description                                                           |
| -------------- | --------------- | -------- | --------------------------------------------------------------------- |
| `pretrained`   | `str`           | Required | Path to the pretrained checkpoint                                     |
| `predictor`    | `str`           | `"rf"`   | `"rf"` (random forest), `"linear"` (Ridge), `"mlp"` (MLPRegressor)    |
| `pooling`      | `str`           | `"mean"` | `"mean"`, `"sum"`, `"mean+std"`, `"mean+std+max+min"`                 |
| `model_branch` | `str` or `None` | `None`   | Multi-task branch for descriptor extraction                           |
| `fparam_dim`   | `int`           | `0`      | Dimension of per-frame context features; > 0 reads `set.*/fparam.npy` |
| `seed`         | `int`           | `42`     | Random seed for the sklearn head                                      |

### frozen_head and finetune

Both strategies train a property head using the same options.
`frozen_head` keeps the pretrained descriptor fixed and `finetune`
updates its parameters. Supply both training and validation data
(`--train-data` and `--valid-data` on the command line). Use separate
output directories for independent runs. An existing checkpoint at or beyond `max_steps` is reused.

```python
from dpa_adapt import DPAFineTuner

model = DPAFineTuner(
    pretrained="model.pt",
    strategy="frozen_head",
    property_name="homo",
    task_dim=1,
    intensive=True,
    learning_rate=1e-3,
    stop_lr=1e-5,
    max_steps=100_000,
    batch_size="auto:512",
    seed=42,
    output_dir="./dpa_output",
)
model.fit(train_data="/data/train", valid_data="/data/valid")
pred = model.predict(data="/data/test")
metrics = model.evaluate(data="/data/test")
```

| Parameter            | Type             | Default            | Description                                                                           |
| -------------------- | ---------------- | ------------------ | ------------------------------------------------------------------------------------- |
| `pretrained`         | `str`            | Required           | Path to the pretrained checkpoint                                                     |
| `strategy`           | `str`            | `"frozen_sklearn"` | `"frozen_head"` (freeze backbone) or `"finetune"` (full update)                       |
| `property_name`      | `str`            | `"property"`       | Label key under `set.*/`, e.g. `"homo"` reads `set.*/homo.npy`                        |
| `task_dim`           | `int`            | `1`                | Output dimensionality of the property fitting net                                     |
| `intensive`          | `bool`           | `True`             | `True` = mean-pool over atoms (intensive); `False` = sum (extensive)                  |
| `init_branch`        | `str` or `None`  | `None`             | Branch for descriptor initialization. Defaults to `model_branch`                      |
| `fitting_net_params` | `dict` or `None` | `None`             | Overrides for fitting-net fields (`neuron`, `activation_function`, `resnet_dt`, etc.) |
| `learning_rate`      | `float`          | `1e-3`             | Start learning rate (`start_lr` in deepmd-kit `exp` scheduler)                        |
| `stop_lr`            | `float`          | `1e-5`             | End learning rate                                                                     |
| `decay_steps`        | `int` or `None`  | `None`             | Steps between LR decays; `None` → 1000                                                |
| `warmup_steps`       | `int`            | `0`                | Linear LR warmup steps; 0 = disabled                                                  |
| `max_steps`          | `int`            | `100_000`          | Total training steps (`numb_steps`)                                                   |
| `batch_size`         | `str` or `int`   | `"auto:512"`       | deepmd-kit batch_size spec (e.g. `"auto:256"` or `128`)                               |
| `loss_function`      | `str`            | `"mse"`            | `"mse"` or `"smooth_mae"`                                                             |
| `fparam_dim`         | `int`            | `0`                | Dimension of per-frame context features; > 0 reads `set.*/fparam.npy`                 |
| `seed`               | `int`            | `42`               | Random seed (descriptor, fitting net, training)                                       |
| `output_dir`         | `str`            | `"./dpa_output"`   | Directory for `input.json`, checkpoints, and logs                                     |
| `save_freq`          | `int`            | `10_000`           | Checkpoint save interval in steps                                                     |
| `disp_freq`          | `int`            | `1_000`            | Log display interval in steps                                                         |

### mft

Train a downstream head and an auxiliary energy and force head on a
shared descriptor. Provide both the downstream systems and the auxiliary
force-field systems to `fit`. The example uses a single-task energy
checkpoint.

```python
from dpa_adapt import DPAFineTuner

model = DPAFineTuner(
    pretrained="model.pt",
    strategy="mft",
    property_name="homo",
    aux_prob=0.5,
    downstream_task_type="property",
    max_steps=50_000,
    output_dir="./mft_output",
)
model.fit(train_data="/data/train", aux_data="/data/force_field")
pred = model.predict(data="/data/test")
metrics = model.evaluate(data="/data/test")
```

| Parameter               | Type                   | Default      | Description                                                                                                         |
| ----------------------- | ---------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------- |
| `aux_branch`            | `str`                  | `"Default"`  | Energy branch to use for the descriptor and auxiliary head                                                          |
| `aux_prob`              | `float`                | `0.5`        | Auxiliary sampling weight. The downstream weight is `1.0 - aux_prob` for property tasks and `1.0` for energy tasks. |
| `downstream_task_type`  | `str`                  | `"property"` | Use `"property"` for a property head or `"ener"` for an energy head.                                                |
| `type_map`              | `list[str]` or `None`  | `None`       | Shared type map covering both datasets. Defaults to the selected checkpoint branch.                                 |
| `aux_batch_size`        | `str`, `int` or `None` | `None`       | Batch size for the auxiliary task                                                                                   |
| `downstream_batch_size` | `str`, `int` or `None` | `None`       | Batch size for the downstream task                                                                                  |
| `fitting_net_params`    | `dict` or `None`       | `None`       | Energy fitting network parameters. Defaults to the selected checkpoint branch.                                      |

## Data preparation

DPA-ADAPT trains on `deepmd/npy` data. Use `dpa-adapt data convert` (or the Python
`convert` helper) to route common inputs into the right conversion pipeline:

- **SMILES CSV**: a `.csv` file with a `SMILES`/`smiles` column. RDKit generates 3D
  conformers, or existing `.mol`/`.sdf`/`.xyz`/`.pdb` files can be supplied with
  `mol_dir`.
- **Structure files / trajectories**: POSCAR, OUTCAR, `*.xyz`, `vasprun.xml`, ABACUS,
  CP2K, Gaussian, LAMMPS, ASE, `deepmd/raw`, `deepmd/npy`, LMDB, and other dpdata
  formats. Omit `fmt` when dpdata can infer it; set `fmt` explicitly for ambiguous
  inputs.

```python
from dpa_adapt import convert

# Structure file / trajectory → dpdata → deepmd/npy
convert("POSCAR", "./npy")
convert("OUTCAR", "./npy", fmt="vasp/outcar")

# Glob patterns: one match is converted as one system; multiple matches are batched.
convert("calcs/**/OUTCAR", "./npy_root", fmt="vasp/outcar")

# CSV with a SMILES column → RDKit 3D conformers → deepmd/npy.
# property_col names the input target column and output label name.
convert(
    "molecules.csv",
    "./npy",
    fmt="smiles",  # optional when a SMILES/smiles column is present
    smiles_col="SMILES",
    property_col="HOMO",
    train_ratio=0.9,
)

# CSV + pre-generated molecular structures: skip RDKit conformer generation.
convert(
    "molecules.csv",
    "./npy",
    fmt="smiles",
    smiles_col="SMILES",
    property_col="GAP",
    mol_dir="./mol_files",
    mol_template="id{row}.sdf",
)
```

CLI equivalents:

```bash
# SMILES table
dpa-adapt data convert --input molecules.csv --output ./npy \
    --fmt smiles --smiles-col SMILES --property-col HOMO --train-ratio 0.9

# Structure file or glob of calculation outputs
dpa-adapt data convert --input POSCAR --output ./npy
dpa-adapt data convert --input "calcs/**/OUTCAR" --output ./npy_root --fmt vasp/outcar
```

Lower-level helpers:

```python
import numpy as np

from dpa_adapt import convert, attach_labels, check_data

convert("OUTCAR", "./npy", fmt="vasp/outcar")
convert("calcs/**/OUTCAR", "./npy_root", fmt="vasp/outcar")

# Single system
attach_labels("./npy/", head="bandgap", values=np.array([1.0, 2.0, 3.0]))

# Multiple systems: values[i] → sorted(glob("npy/*/"))[i]
labels = np.load("labels.npy")  # shape (n_systems,)
attach_labels("./npy/", head="bandgap", values=labels)

check_data("/data/system")  # → list[Issue]
```

For the full option list and supported dpdata formats, see
[`input_formats.md`](input_formats.md).

### Model inputs and context features

Descriptor extraction and `frozen_sklearn` read the selected checkpoint's
inputs from each `set.*/` directory in frame order. Supply `charge_spin.npy`
with shape `(n_frames, 2)` for charge and spin multiplicity, `fparam.npy`
for frame parameters and `aparam.npy` for atomic parameters as required
by the checkpoint. A missing optional input uses the model default for
that set. Changing a condition invalidates the cached descriptors.

To add downstream context such as temperature or pressure, set
`fparam_dim` to the number of columns in each `set.*/fparam.npy`.
The file must contain one row per frame.

```python
model = DPAFineTuner(pretrained="model.pt", strategy="frozen_sklearn", fparam_dim=2)
model.fit(train_data="data/train", target_key="property")
```

- `frozen_sklearn` standardizes the columns and appends them to the pooled descriptors.
- `frozen_head`, `finetune` and property MFT pass the columns to the new property head.
- Energy MFT reuses the selected energy head. A positive `fparam_dim` must
  match the head's `numb_fparam`.

## Inference and uncertainty

### Scikit-learn bundles

After fitting a [`frozen_sklearn` model](#frozen_sklearn), use `freeze()` to save the fitted
regressor, pooling settings and checkpoint path. Keep the original
`.pt` checkpoint accessible at that path for descriptor extraction.
Load only trusted bundles with `DPAPredictor`. On the command line,
`dpa-adapt fit --strategy frozen_sklearn` saves the bundle to the path
specified by `--output` (default `frozen_model.pth`).

```python
from dpa_adapt import DPAPredictor

model.freeze("regressor.pth")
predictor = DPAPredictor("regressor.pth")
result = predictor.predict("/data/test", return_uncertainty=True)
metrics = predictor.evaluate("/data/test")
```

For a random forest, `result.uncertainty` is the standard deviation across
trees. For an MLP, fit a committee of independently seeded regressors
before requesting uncertainty. Ridge regression does not provide an
uncertainty estimate.

```python
predictor = DPAPredictor("mlp.pth", n_committee=5)
predictor.fit("/data/train", target_key="homo")
result = predictor.predict("/data/test", return_uncertainty=True)
```

### Neural models

For `frozen_head`, `finetune` and `mft`, `fit()` writes a `.pt` checkpoint to
`output_dir` (CLI option `--output-dir`). Use the fitted instance to predict and evaluate on labeled
`deepmd/npy` systems. For an MFT downstream energy task, use `evaluate()`
to obtain predictions and metrics. To export the trained downstream
model, call `model.freeze("model.pte")` or `model.freeze("model.pt2")`.

You can also run [`dp test`](../test/test.md) directly on a checkpoint.
Select `--task property` for an MFT property head or `--task DOWNSTREAM`
for an MFT energy head.

```bash
dp test -m ./dpa_output/model.ckpt-100000.pt -s /data/test
dp test -m ./mft_output/model.ckpt-50000.pt -s /data/test --task property
```

## Cross-validation

Formula-grouped splitting prevents same-composition leakage between folds.
`group_by` accepts `"formula"` (uses each system's directory name as the group
key — requires directories named by formula, e.g. `H2O/`, `CH4/`) or a list
of labels the same length as `systems`:

```python
from dpa_adapt import cross_validate, train_test_split, load_dataset

systems = load_dataset("/data/root", label_key="energy")

# Case 1: directory names are formulas (e.g. data/H2O/, data/CH4/)
train, valid, test = train_test_split(systems, group_by="formula", seed=42)

# Case 2: directory names are not formulas (e.g. QM9's sys_0000, sys_0001, …)
formulas = ["H2O", "H2O", "CH4", "CH4", ...]  # one label per system
train, valid, test = train_test_split(systems, group_by=formulas, seed=42)

# Cross-validate (same group_by options apply)
result = cross_validate(model, systems, label_key="energy", cv=5, group_by=formulas)
# → {"aggregate": {"mae_mean": ..., "rmse_std": ...}, ...}
```

## Python API

```python
from dpa_adapt import (
    DPAFineTuner,  # fine-tune (strategies: frozen_sklearn, frozen_head, finetune, mft)
    DPAPredictor,  # inference from scikit-learn bundles
    extract_descriptors,  # standalone descriptor extraction
    cross_validate,  # leak-proof cross-validation
    train_test_split,  # formula-grouped splitting
    convert,  # format-sniffing data conversion
    smiles_to_npy,  # CSV+SMILES → deepmd/npy
    check_data,  # data sanity checks
    attach_labels,  # inject label arrays
    load_dataset,  # label-filtered data loading
)
```

Standalone descriptor extraction:

```python
X = extract_descriptors(
    "/data/systems",
    pretrained="model.pt",
    pooling="mean+std",
)
# → np.ndarray (n_frames, feat_dim * 2)
```

## CLI

| Command                                                       | Description                                                         |
| ------------------------------------------------------------- | ------------------------------------------------------------------- |
| `dpa-adapt fit` / `dpaad fit`                                 | Fine-tune (`--strategy frozen_sklearn\|frozen_head\|finetune\|mft`) |
| `dpa-adapt predict` / `dpaad predict`                         | Predict with a scikit-learn bundle                                  |
| `dpa-adapt evaluate` / `dpaad evaluate`                       | Evaluate a scikit-learn bundle                                      |
| `dpa-adapt extract-descriptors` / `dpaad extract-descriptors` | Extract pooled DPA descriptors to `.npy`                            |
| `dpa-adapt cv` / `dpaad cv`                                   | Cross-validate a scikit-learn model                                 |
| `dpa-adapt data convert` / `dpaad data convert`               | Convert structure / CSV → `deepmd/npy`                              |
| `dpa-adapt data validate` / `dpaad data validate`             | Sanity-check `deepmd/npy` directories                               |
| `dpa-adapt data attach-labels` / `dpaad data attach-labels`   | Inject `.npy` label arrays                                          |

```bash
# Data conversion
# Structure file
dpa-adapt data convert --input POSCAR --output ./npy

# SMILES CSV: --property-col names the input target column and output label name.
dpaad data convert --input data.csv --output ./npy --fmt smiles \
    --property-col homo

# Fit a scikit-learn regressor
dpa-adapt fit --train-data ./npy/train --pretrained model.pt \
    --strategy frozen_sklearn --predictor rf --target-key homo --output regressor.pth

# MFT
dpaad fit --train-data /data/qm9 --aux-data /data/force_field \
    --pretrained model.pt --strategy mft --target-key homo

# Predict and evaluate with the scikit-learn bundle
dpa-adapt predict --model regressor.pth --data ./npy/test --output pred.npy
dpa-adapt evaluate --model regressor.pth --data ./npy/test
```

`dpa-adapt --help` and `dpaad --help` do not load torch — all heavy imports are lazy.
