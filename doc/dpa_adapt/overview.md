# Fit and evaluate a property predictor

Install the adaptation dependencies in the environment that runs DeePMD-kit.

```sh
python -m pip install 'deepmd-kit[dpa-adapt]'
```

Start in a fresh copy of `examples/`. The QM9 dataset provides one
HOMO–LUMO gap per molecule in eV. Train a DPA4C Nano source model, then
inspect the checkpoint. Each of the two steps samples one molecule from
the training systems `sys_0000` and `sys_0001`.

```{include} ../../examples/training/adaptation/README.md
---
start-after: <!-- adapt-train -->
end-before: <!-- /adapt-train -->
---
```

```sh
dp show adapt-source-2.pt --json
```

Use your own `.pt` file to adapt an existing model. Its type map must
cover the elements of the [input systems](input_formats.md). For a
multi-task checkpoint, choose a task name or alias with `--model-branch`
(`model_branch` in Python). Joint training selects an energy task through
`--aux-branch` (`aux_branch`).

## Fit a regressor on fixed descriptors

The random forest uses the mean atomic descriptor of each molecule,
with 70 components. Fit on the next two training molecules and reserve
`datasets/qm9/gap/test` for the final evaluation.

```{include} ../../examples/training/adaptation/README.md
---
start-after: <!-- adapt-fit -->
end-before: <!-- /adapt-fit -->
---
```

`adapt-gaps.npy` contains three rows and one column, in sorted directory order.
MAE and RMSE have the units of the labels. R² measures the fraction of
variance explained and can be negative. This small split checks the
workflow only.

The `.pth` bundle stores the estimator, the resolved absolute path of the
source checkpoint and its SHA-256 digest. Keep that checkpoint in place.
If you fit using a symlink, the predictor keeps using the original target
when the link moves. Older bundles without a digest cannot verify the
weights. Load only trusted bundles, since deserialization can execute
Python code.

Evaluate the forest in Python. The separate `mean+std` extraction doubles
the feature width from 70 to 140 by adding one standard deviation per
component.

```python
from dpa_adapt import DPAPredictor, extract_descriptors

with DPAPredictor("adapt-gap.pth") as model:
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
and `mlp` for a multilayer perceptron. The MLP reserves 10% of each
training split for early stopping. Use enough frames to leave at least
two for this check in every fold.

For uncertainty estimates, call
`predict` with `return_uncertainty=True`. For a random forest this returns
the mean and standard deviation across trees in the saved forest, even
after fitting a committee. In that case ordinary prediction uses the
committee mean. A threshold calibrated on differences between committee
members does not apply to the spread across trees.

For an MLP, load a bundle fitted with
`--predictor mlp` and set `n_committee` greater than one in `DPAPredictor`.
Before predicting, call `model.fit(train_data, target_key="gap")` or pass
`labels` instead of `target_key` to fit independently seeded members.
For multiple targets, supply each saved field name once. `fit` uses the
saved column order even if you list the names in a different order.
Arrange unnamed label arrays in that order yourself.
The spread measures disagreement in label units. Ridge does not provide
this estimate.

## Train a neural property head

`frozen_head` trains the new fitting network while keeping the source
descriptor fixed. Choose `finetune` to update both. Supply separate
validation systems and use a fresh `output_dir` for each experiment.

Both strategies reuse the latest numbered checkpoint only at
`max_steps`. A lower limit raises an error. A higher limit starts a
fresh fit from the source. Reuse requires a record of the same source
weights and task, training and validation system lists and training
settings, including the model, batch size, seed, loss and learning
schedule. Keep the data unchanged. The check compares system paths,
so adding a system under a selected parent changes the list.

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

After `fit`, evaluation uses the selected checkpoint. To reopen this run,
construct `DPAFineTuner` as above and call `evaluate` without `fit`.
Match the output directory, property settings and step. Reopening a run
requires a checkpoint that records the planned and completed steps.
Both must match the filename. For a checkpoint without this record,
evaluate the file directly with `dp test`.

For a single-task property run, `DPATrainer` can read the label
and width from the latest numbered checkpoint.

```python
from dpa_adapt import DPATrainer

trainer = DPATrainer(output_dir="adapt-head")
print(trainer.evaluate("datasets/qm9/gap/test/*"))
```

Pass `max_steps` and `property_name` to select a specific step and
check the label. When training with `DPATrainer`, these options default
to 100,000 steps and `homo`.

```sh
dp test -m adapt-head/model.ckpt-2.pt -s datasets/qm9/gap/test
dp test -m adapt-gap.pte -s datasets/qm9/gap/test
```

For unlabeled molecules, open `adapt-gap.pte` with
{py:class}`~deepmd.infer.DeepProperty` and call
`(values,) = model.eval(coords, cells, atom_types)` using the
[model's element order](../inference/python.md#prepare-your-own-frames).
For the gap example, `values` has shape `(n_frames, 1)` in eV.
The neural `DPAFineTuner.predict` also reads the property labels.
Use `dpa-adapt predict` for the scikit-learn bundle.

## Train jointly with an auxiliary potential

Use `strategy="mft"` to train a shared descriptor on two tasks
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
[batch sizes](../train/training-advanced.md#choose-batches) default to
`auto:128` and `auto:512`, respectively. For an energy target, both
default to `batch_size`. Override either with `aux_batch_size` or
`downstream_batch_size`.

| Downstream task | Initialization and labels                                                    | Sampling weights (auxiliary, downstream) | Task for `dp test --task` |
| --------------- | ---------------------------------------------------------------------------- | ---------------------------------------- | ------------------------- |
| `property`      | Fresh head supervised by `property_name`                                     | `aux_prob`, `1 - aux_prob`               | `property`                |
| `ener`          | Transferred energy fitting network with energy, force and virial supervision | `aux_prob`, `1`                          | `DOWNSTREAM`              |

The trainer normalizes the weights to choose a task at each step. At the
default `aux_prob` of 0.5, the probability of drawing the auxiliary task
is 1/2 for a property target and 1/3 for an energy target.

Use `evaluate` for predictions and metrics on the downstream labels.
Energy evaluation compares total energies in eV.
`freeze` exports the downstream task.

## Check generalization across systems

Keep related structures in the same fold. Use nonoverlapping globs.
Repeated systems stay in one fold but count once per occurrence.
For a hierarchy such as
`data/CH4/run_1` and `data/CH4/run_2`, the default `formula` grouping uses
the parent directory name. For independent molecules in a flat directory,
select `system` or pass `group_by=None` to `cross_validate`. Here the three
molecules excluded from source training form separate groups.

```sh
dpa-adapt cv --pretrained adapt-source-2.pt --predictor rf \
    --data 'datasets/qm9/gap/train/sys_000[234]' --label-key gap --group-by system --cv 3
```

Cross-validation fits a fresh scikit-learn regressor per fold and keeps
each group in one fold. Without a split manifest, folds follow sorted
group names. The seed controls the regressor.

The CLI defaults to `--granularity composition`.
It averages features and scalar labels over the frames of each group
before fitting and scoring. Python's `cross_validate` defaults to
`granularity="frame"` and fits and scores individual frames. Choose the
same granularity explicitly when comparing the two interfaces.

The reported mean and standard deviation summarize fold scores. R² is
omitted from the aggregate for folds with fewer than three targets or
constant labels.

For custom groups in Python, pass one `group_by` entry per system to
`cross_validate` or `train_test_split`. `load_dataset` reports and skips
systems without the requested label. Match the group names to the
remaining systems in the order returned.
