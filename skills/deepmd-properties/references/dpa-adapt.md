# Adapt fixed DPA features or train a property head

Install the optional dependencies in the environment that runs DeePMD-kit.

```bash
python -m pip install 'deepmd-kit[dpa-adapt]'
```

The command `dpa-adapt` and the Python package `dpa_adapt` use the same
workflows. Inspect the source with `dp show source.pt --json`. Choose a
checkpoint with a descriptor covering the data elements and conditions.
Use `--model-branch NAME` for a multi-task source, or `--aux-branch NAME`
for joint training. For `fit`, `cv` and `extract-descriptors`, use
`--type-map O,H` to specify the element order for unnamed inputs or
a neural target. Match the order used by the data.

| `fit --strategy`           | What is trained                                                      | Output and evaluation                                |
| -------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------- |
| `frozen_sklearn` (default) | Regressor on pooled, fixed features                                  | `.pth` bundle for `dpa-adapt predict` and `evaluate` |
| `frozen_head`              | New property fitting with a fixed descriptor                         | `.pt` checkpoint for `dp test`                       |
| `finetune`                 | New property fitting and the descriptor together                     | `.pt` checkpoint for `dp test`                       |
| `mft`                      | Joint downstream and auxiliary energy tasks with a shared descriptor | Multi-task `.pt` for `dp test --task`                |

For ordinary energy and force fine-tuning use `dp train --finetune`.
Regressing a scalar energy from pooled features does not provide a force
field. Only load trusted predictor bundles, since loading a serialized
estimator can execute Python code. The bundle records the resolved
absolute path and digest of the source checkpoint. Keep that file in place or provide a byte-identical
copy with `--pretrained` when reopening the regressor.

## Fit and check a regressor offline

In `water/` after training DPA4C Nano with `quickstart/README.md`, use
total energies in eV as an example scalar label. The two training
frames serve only to check the data flow. A research evaluation needs independent systems.

```bash
dpa-adapt data validate --data datasets/water/tiny &&
dpa-adapt fit --pretrained model.ckpt-2.pt --train-data datasets/water/tiny \
    --target-key energy --predictor rf --pooling sum --output total.pth &&
dpa-adapt predict --model total.pth --data datasets/water/tiny --output total.npy &&
dpa-adapt evaluate --model total.pth --data datasets/water/tiny &&
python - <<'PY'
import numpy as np

y = np.load("datasets/water/tiny/set.000/energy.npy").reshape(-1, 1)
pred = np.load("total.npy")
assert pred.shape == y.shape == (2, 1) and np.isfinite(pred).all()
print("RMSE in eV", np.sqrt(np.mean((pred - y) ** 2)))
PY
```

Check that the error matches the reported RMSE at the printed precision.
MAE and RMSE have label units. R² is dimensionless and undefined for
constant reference labels.

Use `rf` for a random forest, `ridge` for Ridge regression,
and `mlp` for a multilayer perceptron. For `d` features per real atom,
`mean` and `sum` give `d` columns per frame. `mean+std` appends sample
standard deviations, zero for a single atom. `mean+std+max+min` returns
`4d` columns. Virtual sites are excluded. To inspect the features without
a cached result, run the extraction with the same task and pooling.

```bash
dpa-adapt extract-descriptors --pretrained model.ckpt-2.pt \
    --data datasets/water/tiny --pooling sum --no-cache --output features.npy
```

Expect two rows. Cached features depend on the checkpoint, task, element
order, geometry, conditions and pooling. Keep system order fixed when
comparing to a separate labels array.

## Train on your property labels

Use DeePMD NPY systems as in `dp skills read deepmd-data`. The example
paths below assume `train/`, `valid/` and `test/` each contain individual
systems and `source.pt` is a local checkpoint. Quote globs so the command
can expand them in sorted order. For an intensive molecular gap in eV,
put `gap.npy` next to each `coord.npy` with one value per frame in the
same order. Use a valid identifier as the name. Check units and label
coverage separately from `data validate`.

Neural adaptation requires a descriptor. For a composite `linear_ener`
source, use a sum of one DPA term and one `inner_potential` with the
same ordered type map. Define exclusions on the composition.

Both `frozen_head` and `finetune` require validation data.
Each fit starts a fresh experiment. Reserve a separate directory to
avoid conflicts with existing checkpoints. The experiment records its
published online checkpoint, downstream task and declared units in
`result.json`. Use the same units for each target in training, validation
and evaluation. A fixed descriptor retains its inference behavior during
head training.

```bash
dpa-adapt data validate --data 'train/*' 'valid/*' &&
dpa-adapt fit --strategy frozen_head --pretrained source.pt \
    --train-data 'train/*' --valid-data 'valid/*' --target-key gap \
    --batch-size 1 --max-steps 2 --disp-freq 1 --output-dir gap-head &&
dp test -m gap-head/model.ckpt-2.pt -s valid
```

Inspect `gap-head/input.json`, the training and validation manifests,
`gap-head/lcurve.out` and the number of validation frames. To train
the descriptor as well, repeat with `--strategy finetune` in a fresh
output directory and compare on the same validation systems.

To reopen the run, keep `result.json` and the numbered checkpoint
together. Prediction checks the recorded digest and reads only the
required structure and condition columns. It works without `source.pt`.

```python
from dpa_adapt import NeuralModel

model = NeuralModel.load("gap-head")
print(model.checkpoint.path, model.task)
values = model.predict("valid/*")
print(model.evaluate("valid/*", include_arrays=False))
```

To train a DPA-3 property model from scratch in Python, use
`DPATrainer` with `type_map`, `property_name`, `train_systems` and
`valid_systems`. Omit `pretrained` and keep `freeze_backbone=False`.
Its `fit()` returns the same kind of `NeuralModel`.

- Use `--no-intensive` for an extensive property summed over atoms.
  For a vector label, supply one array with shape `(n_frames, task_dim)`
  and set `--task-dim` for the neural head. Only `frozen_sklearn` accepts
  a list such as `--target-key homo,lumo` for separate scalar files.
- To include frame context in `fit` or `cv`, set `--fparam-dim N`. Supply `fparam.npy`
  with shape `(n_frames, N)` and identical column order and units in
  every set. Fixed-feature regressors standardize context using training
  statistics. Neural heads take the columns as fitting inputs.
  Supply any source-required `charge_spin.npy` or `aparam.npy` as well.
- Compare fixed features with `dpa_adapt.extract_descriptors`. Set
  `model_branch` only for a multi-task source. Leave it unset for
  the single-task property checkpoint. Set `cache=False` and use
  identical frames and pooling. A frozen descriptor should preserve
  pooled features to numerical precision. To compare individual atoms,
  request the `descriptor` feature from the prediction session as in
  `dp skills read deepmd-finetune references/transfer.md`.

## Share the descriptor with an auxiliary potential

For `mft` supply an energy checkpoint and labeled auxiliary systems.
Even with a downstream property task, the auxiliary head fits available
energy, force and virial labels. Omit missing labels. Stored zeros count
as targets.
The following fit starts from a single-task energy model.

```bash
dpa-adapt fit --strategy mft --pretrained source.pt --aux-data 'aux/*' \
    --train-data 'train/*' --valid-data 'valid/*' --target-key gap \
    --aux-prob 0.5 --aux-batch-size 1 --downstream-batch-size 1 \
    --max-steps 4 --disp-freq 1 --output-dir joint-gap &&
dp show joint-gap/model.ckpt-4.pt model-branch --json &&
cat joint-gap/lcurve.out &&
dp test -m joint-gap/model.ckpt-4.pt --task property -s valid
```

Use one type map covering both datasets. It defaults to the energy
head's map and can be specified with `--type-map H,C,N,O` for those
elements. A switched pair table requires the original order. The property
task uses a new head. For `--aux-prob p` the sampling weights are `p`
and `1 - p`. Confirm the validation frame count. With `--disp-freq 1`,
look for a finite training metric (`_trn`) from each task in
`joint-gap/lcurve.out`. Validation metrics alone do not show which
tasks supplied updates. If either task has no recorded update, check
the sampling weights and training log before extending the trial.

For `--downstream-task-type ener` the task is `DOWNSTREAM` and inherits
the energy fitting. Provide energy, force and virial labels according
to the objective. The weights are `p` and `1`, so the auxiliary fraction
is `p / (1 + p)`. A positive `--fparam-dim` must match the source energy
fitting's `numb_fparam`. Evaluate both the downstream and auxiliary
tasks against independent labels.

## Estimate generalization across systems

For a fixed-feature baseline on independent systems, use at least one
group per fold.

```bash
dpa-adapt cv --pretrained source.pt --data 'train/*' --label-key gap \
    --predictor rf --group-by system --granularity frame --cv 3
```

Pass one explicit name per source with `--group-by A,A,B,C` to keep
related structures together. Direct coordinate arrays get independent
row numbers for each conversion. Supply matching `groups` in Python to
associate conformers across conversions. The default uses recorded molecular groups
or whole sources. Use `--granularity group` to average raw features,
conditions and labels over each group before fitting and scoring.
The default scores individual frames. Use `--split-seed` to vary the
partition independently of the estimator seed. Check the reported group
count and number of valid folds per metric.
Use nonoverlapping globs. Repeated systems stay in one fold but count
once per occurrence. Hold out the test systems.

## Evaluate the selected checkpoint

After choosing the strategy and training length, evaluate the selected
checkpoint once on `test/`. For example, if you selected the
joint property model, run the command below. For a single-task fit,
substitute its checkpoint and omit `--task property`.

```bash
dp test -m joint-gap/model.ckpt-4.pt --task property -s test
```

Confirm the number of test frames and report the gap errors in eV.
