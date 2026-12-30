# Fit and evaluate a property predictor

Install the adaptation dependencies in the environment that runs DeePMD-kit.

```sh
python -m pip install 'deepmd-kit[dpa-adapt]'
```

Start in a fresh copy of `examples/`. The included QM9 data gives
one HOMO–LUMO gap per molecule in eV. Train a DPA4C Nano source model on
two molecules, then inspect the checkpoint.

```sh
dp train training/adaptation/input.json -o adapt-source.out.json
dp show adapt-source-2.pt --json
```

Use your own `.pt` file to adapt an existing model. Its type map must
cover the elements of the [input systems](input_formats.md). For a
multi-task checkpoint, choose a task name or alias with `--model-branch`
(`model_branch` in Python). Joint training selects an energy task through
`--aux-branch` (`aux_branch`).

## Fit a regressor on fixed descriptors

Each molecule contributes a row of features. Fit on the next two training
molecules and reserve `datasets/qm9/gap/test` for the final evaluation.

```sh
dpa-adapt fit --pretrained adapt-source-2.pt --train-data 'datasets/qm9/gap/train/sys_000[23]' \
    --target-key gap --predictor rf --output adapt-gap.pth
dpaad predict --model adapt-gap.pth --data 'datasets/qm9/gap/test/*' --output adapt-gaps.npy
dpaad evaluate --model adapt-gap.pth --data 'datasets/qm9/gap/test/*'
```

`adapt-gaps.npy` contains three rows and one column, in sorted directory order.
MAE and RMSE have the units of the labels. R² measures the fraction of
variance explained and can be negative. This small split checks the
workflow only.

The `.pth` bundle stores the fitted scikit-learn estimator and a reference
to its source checkpoint. Keep the weights and their path unchanged. Load
only trusted bundles, since deserialization can execute Python code.

```python
from dpa_adapt import DPAPredictor, extract_descriptors

model = DPAPredictor("adapt-gap.pth")
result = model.evaluate("datasets/qm9/gap/test/*")
assert result.predictions.shape == result.labels.shape == (3, 1)
features = extract_descriptors(
    "datasets/qm9/gap/test/*", "adapt-source-2.pt", pooling="mean+std"
)
assert features.shape == (3, 140)
```

For `d` descriptor components per atom, `mean` and `sum` return `d`
components per frame. `mean+std` appends the sample standard deviation
(zero for one atom). `mean+std+max+min` also appends both extrema, for
`4d` columns. Pooling excludes virtual atoms. Feature extraction reuses
cached rows for matching systems, checkpoint, task, element order,
conditions and pooling. Set `cache=False` or use `extract-descriptors --no-cache` to compute them afresh.

Choose `rf` for a random forest, `ridge` or `linear` for Ridge regression,
and `mlp` for a multilayer perceptron. A forest reports the standard
deviation across trees when `predict(..., return_uncertainty=True)` is
requested. For an MLP, load the bundle with `n_committee` greater than one
and call `fit` on the training systems to train independently seeded
members. The spread measures disagreement in label units. Ridge does not
provide this estimate.

## Train a neural property head

`frozen_head` trains the new fitting network while keeping the source
descriptor fixed. Choose `finetune` to update both. Supply separate
validation systems and use a fresh `output_dir` for each experiment. These
two strategies reuse a numbered checkpoint when its step reaches or exceeds
`max_steps`. A larger step limit starts a fresh fit from the source.

```python
from dpa_adapt import DPAFineTuner

tuner = DPAFineTuner(
    "adapt-source-2.pt",
    strategy="frozen_head",
    property_name="gap",
    batch_size=1,
    max_steps=2,
    output_dir="adapt-head",
)
checkpoint = tuner.fit(
    "datasets/qm9/gap/train/sys_000[23]",
    valid_data="datasets/qm9/gap/train/sys_0004",
)
metrics = tuner.evaluate("datasets/qm9/gap/test/*")
assert metrics.n_frames == 3
tuner.freeze("adapt-gap.pte")
```

This writes `adapt-head/model.ckpt-2.pt` and exports the selected task to
`adapt-gap.pte`. Use `dp test` for either artifact. Set `intensive=False` for
an extensive property that sums atomic contributions. Set `task_dim` to the
number of columns in a vector-valued label.

```sh
dp test -m adapt-head/model.ckpt-2.pt -s datasets/qm9/gap/test
dp test -m adapt-gap.pte -s datasets/qm9/gap/test
```

## Train jointly with an auxiliary potential

Use `strategy="mft"` to train a shared descriptor on two tasks
{cite:p}`Zhang_2026_multitaskfinetuning`. This requires an energy
checkpoint and auxiliary energy and force systems in addition to the
downstream data. The QM9 property checkpoint alone cannot supply the
auxiliary potential.

Pass the auxiliary systems as `aux_data` to `fit` or `--aux-data` on the
command line. Both tasks use a common element list, inferred from the
selected energy task unless `type_map` is supplied. Keep the original
element order for a switched pair table. The two task batch sizes can be
set independently with `aux_batch_size` and `downstream_batch_size`.

| Downstream task | Initialization and labels                                                    | Sampling weights (auxiliary, downstream) | Task for `dp test --task` |
| --------------- | ---------------------------------------------------------------------------- | ---------------------------------------- | ------------------------- |
| `property`      | Fresh head supervised by `property_name`                                     | `aux_prob`, `1 - aux_prob`               | `property`                |
| `ener`          | Transferred energy fitting network with energy, force and virial supervision | `aux_prob`, `1`                          | `DOWNSTREAM`              |

`aux_prob` defaults to 0.5. Use `evaluate` for predictions and metrics on
the downstream labels. Energy evaluation compares total energies in eV.
`freeze` exports the downstream task.

## Check generalization across systems

Keep related structures in the same fold. For a hierarchy such as
`data/CH4/run_1` and `data/CH4/run_2`, the default `formula` grouping uses
the parent directory name. For independent molecules in a flat directory,
select `system` or pass `group_by=None` to `cross_validate`. Here the three
molecules excluded from source training form independent groups.

```sh
dpa-adapt cv --pretrained adapt-source-2.pt --predictor rf \
    --data 'datasets/qm9/gap/train/sys_000[234]' --label-key gap --group-by system --cv 3
```

Cross-validation fits a fresh scikit-learn regressor per fold.
`composition` averages the features and scalar label over frames in each
group. `frame` scores individual frames while keeping groups together.
The reported mean and standard deviation summarize fold scores. R² is
omitted for folds with fewer than three targets or constant labels.
For custom groupings, pass one group name per loaded system to
`cross_validate` or `train_test_split` in Python.
