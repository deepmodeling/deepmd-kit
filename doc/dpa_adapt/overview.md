# Fit and evaluate a property predictor

Install the adaptation dependencies in the environment that runs DeePMD-kit.

```sh
python -m pip install 'deepmd-kit[dpa-adapt]'
```

Start in a fresh copy of `examples/`. The QM9 dataset provides one
HOMO–LUMO gap per molecule in eV. Train a DPA4C Nano source model, then
inspect the checkpoint. Each of the two steps samples one molecule from
the training systems `sys_0000` and `sys_0001`.

[Train the source model](/examples/training/adaptation/README.md#train-a-source-model), then inspect the saved checkpoint.

```sh
dp show adapt-source-2.pt --json
```

Use your own `.pt` file to adapt an existing model. Its type map must
cover the elements of the [input systems](input_formats.md). For a
multi-task checkpoint, choose a task name or alias with `--model-branch`.
Use `model_branch` in `DPARegressor` or `init_branch` in `DPATrainer`.
Joint training selects an energy task through `--aux-branch` (`aux_branch`).

## Fit a regressor on fixed descriptors

The random forest uses the mean atomic descriptor of each molecule,
with 70 components. Fit on the next two training molecules and reserve
`datasets/qm9/gap/test` for the final evaluation.

Run the [random forest example](/examples/training/adaptation/README.md#fit-a-random-forest).

`adapt-gaps.npy` contains three rows and one column, in sorted directory order.
MAE and RMSE have the units of the labels. R² measures the fraction of
variance explained and can be negative. This small split checks the
workflow only.

The `.pth` bundle stores the estimator, the resolved absolute path of the
source checkpoint and its SHA-256 digest. Keep that checkpoint in place.
If you fit using a symlink, the predictor keeps using the original target
when the link moves. To relocate the checkpoint, supply an identical copy with
`--pretrained` or `FittedRegressor.load(path, pretrained=copy)`. Reopening
checks the digest and the selected task even when the descriptor cache is warm. Load only trusted bundles, since deserialization can execute
Python code.

Evaluate the forest in Python. The separate `mean+std` extraction doubles
the feature width from 70 to 140 by adding one standard deviation per
component.

```python
from dpa_adapt import FittedRegressor, extract_descriptors

with FittedRegressor.load("adapt-gap.pth") as model:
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

Choose `rf` for a random forest, `ridge` for Ridge regression or `mlp` for
a multilayer perceptron. The preprocessing pipeline fits its scale on
the eligible training rows. For named targets, training uses rows carrying
all requested labels. Evaluation reports the count and errors separately
for each observed target. To fit an unnamed label matrix, pass `labels=`
to `DPARegressor.fit` and supply matching columns to `evaluate`. Unnamed
labels have no implicit file name.

For a random forest or MLP committee, set `--n-committee` or
`DPARegressor(..., n_committee=3)` when fitting. The bundle retains every
member. Ordinary prediction, evaluation and
`predict(data, return_uncertainty=True)` use the same mean. The
`uncertainty` array gives the population standard deviation of member
predictions or, for a single random forest, of its trees. This measures
disagreement in the label units. It does not calibrate the prediction
error. Ridge and a single MLP provide point estimates only.

## Train a neural property head

`frozen_head` trains the new fitting network while keeping the source
descriptor in inference mode, including its element-specific weights. Choose `finetune` to update both. Supply separate
validation systems and use a fresh `output_dir` for each experiment.

Each call to `fit` starts an experiment. The returned `NeuralModel`
identifies the numbered online checkpoint published by this run. The
output directory also holds `result.json` with the checkpoint path,
SHA-256 digest, downstream task, output name, width, declared units, consumed batches
and applied updates. A run without a newly published checkpoint cannot
supply a fitted model.

```python
from dpa_adapt import DPATrainer

trainer = DPATrainer(
    pretrained="adapt-source-2.pt",
    freeze_backbone=True,
    property_name="gap",
    train_systems="datasets/qm9/gap/train/sys_000[23]",
    valid_systems="datasets/qm9/gap/train/sys_0004",
    batch_size=1,
    max_steps=2,
    output_dir="adapt-head",
)
model = trainer.fit()
print(model.checkpoint.path)
metrics = model.evaluate("datasets/qm9/gap/test/*")
assert metrics.n_frames == 3
```

Set `intensive=False` to sum atomic contributions. Set `task_dim` to
the width of a vector-valued label. To train a DPA-3 descriptor and
property head from scratch, omit `pretrained` and `freeze_backbone`
and supply `type_map` in the element order of the target model.

Reopen the experiment with the record and its checkpoint. The source
model, training data and regression dependencies are unnecessary.
`predict` reads structures and conditions without labels. Each input
occurrence contributes its frames in order. `evaluate` also reads labels.
Use `metrics.comparable` to select the `metrics.n_valid` rows that
contributed to the scores. This distinguishes a missing reference from
a measured zero. Use `include_arrays=False` for a summary only.

```python
from dpa_adapt import NeuralModel

model = NeuralModel.load("adapt-head")
values = model.predict("datasets/qm9/gap/test/*")
assert values.shape == (3, 1)
print(model.evaluate("datasets/qm9/gap/test/*", include_arrays=False))
```

Each operation checks the recorded digest before using the weights.
Adding a higher-numbered file leaves the selection unchanged. Replacing
the bound checkpoint with different contents raises an error. For a
supported deployment target, `model.freeze(destination="adapt-gap.pt2")` exports
the same downstream model. The gap is in eV in both files.

```sh
dp test -m adapt-head/model.ckpt-2.pt -s datasets/qm9/gap/test
```

## Train jointly with an auxiliary potential

Use `MFTFineTuner` or `--strategy mft` to train a shared descriptor on two tasks
{cite:p}`Zhang_2026_multitaskfinetuning`. This requires an energy
checkpoint and labeled auxiliary systems in addition to the downstream
data. The QM9 property checkpoint alone cannot supply the auxiliary
potential. Both the auxiliary head and any downstream energy head use
available energy, force and virial labels. Omit unavailable labels.
A stored zero is a training target.

Pass the auxiliary systems as `aux_data` to `fit` or `--aux-data` on the
command line. Both tasks use a common element list, inferred from the
selected energy task unless `type_map` is supplied. Keep the original
element order for a switched pair table.

For a property target, the auxiliary and downstream
[batch sizes](../train/sampling.md#choose-batches) default to
`auto:128` and `auto:512`, respectively. For an energy target, both
default to `batch_size`. Override either with `aux_batch_size` or
`downstream_batch_size`.

| Downstream task | Initialization and labels                                                    | Sampling weights (auxiliary, downstream) | Task for `dp test --task` |
| --------------- | ---------------------------------------------------------------------------- | ---------------------------------------- | ------------------------- |
| `property`      | Fresh head supervised by `property_name`                                     | `aux_prob`, `1 - aux_prob`               | `property`                |
| `ener`          | Transferred energy fitting network with energy, force and virial supervision | `aux_prob`, `1`                          | `DOWNSTREAM`              |

The fitted auxiliary task is named `auxiliary` regardless of the source task name.
The trainer normalizes the weights to choose a task at each step. At the
default `aux_prob` of 0.5, the probability of drawing the auxiliary task
is 1/2 for a property target and 1/3 for an energy target.

Read the normalized sampling weights under `probabilities` in `result.json`. A saved task may have received no direct supervision.
Check its training metrics before comparing results. The `NeuralModel`
returned by `fit` selects the downstream output for prediction, evaluation
and deployment. Energy evaluation compares total energies in eV.

## Check generalization across systems

Keep related structures in the same fold. Use nonoverlapping globs.
Repeated systems stay in one fold but count once per occurrence.
By default each source is one group unless it carries per-frame molecular
groups. Supply `--group-by CH4,CH4,NH3,H2O` for four systems where the
first two must stay together, or pass the equivalent list as `group_by`
in Python. Here the three molecules excluded from source training form
separate groups.

```sh
dpa-adapt cv --pretrained adapt-source-2.pt --predictor rf \
    --data 'datasets/qm9/gap/train/sys_000[234]' --label-key gap --group-by system --cv 3
```

Cross-validation fits a fresh pipeline on each training fold. Use
`--split-seed` to shuffle ordered group names independently of the
estimator seed. Each group appears in one validation fold. To reserve
groups for a final test, pass `--manifest split.json` with an explicit
partition covering all named groups once. For example,

```json
{
  "parts": [
    [
      "CH4"
    ],
    [
      "NH3"
    ]
  ],
  "test": [
    "H2O"
  ]
}
```

The CLI and Python default to scoring individual frames. Multi-target
fitting uses frames with every requested label. Each validation score
counts all eligible frames with that label, including frames missing
other targets. A fold with no observations for a target reports zero
valid frames and contributes no score for that target. With
`--granularity group`, the regressor averages raw features, additional
conditions and scalar labels over the same eligible frames in each group
before fitting and scoring. The result gives equal-weight means and
standard deviations across folds, counts of defined folds and pooled
out-of-fold scores for each label. R² is undefined when the references
in a fold have no variance.
