# Monitor errors and profile training

## Check performance on held-out frames

Set {ref}`training.validation_data.systems <training/validation_data/systems>` to the systems reserved for validation. The [water example](training.md) ships with training frames only. In a source checkout, work from a copy of `examples/` and set `systems` in `training.validation_data` to `["datasets/water/validation"]` in `quickstart/dpa4c.json`.

With [sharding stages 2 and 3](parallel-training.md#shard-training-state), training skips sampled validation. Otherwise, `lcurve.out` adds `_val` columns beside the training errors at each reporting step. Set `training.disp_freq` to the interval in steps. The first step is also reported. {ref}`numb_btch <training/validation_data/numb_btch>` selects how many batches to draw across the validation data. Sampled errors can fluctuate because the frames change.

Each sampled validation error uses the frames or atoms carrying its labels. The combined `rmse_val` weights each batch objective by the number of real atoms in supervised frames before taking the square root. Regrouping frames can change this value when terms have different label coverage or when frames contain different numbers of atoms, even for a single fully labeled term. Compare the individual errors across batch layouts.

The training columns in `lcurve.out` report successful updates on rank 0. With independent [task sampling](multi-task-training.md), a task can show `nan` here even if it contributes gradients on another rank. A missing reference label can also produce `nan`. Investigate nonfinite losses on labeled training batches separately.

With `training.disp_avg` enabled, each column averages the steps with observations for that quantity. A batch with magnetic force labels but no magnetic sites contributes nothing to the magnetic force average. A measured zero on an active site counts. If the whole interval has no observations, the column shows `nan`.

## Select a checkpoint using the full validation set

Full validation requires a single energy or spin-energy model without `model_dict` and `training.zero_stage` below 2. Configure `training.validation_data` and add a top-level `validating` section. Supply labels for the selected quantity and set both its starting and limiting loss weights to nonzero values.

Use `F:RMSE` for the water energy model to rank checkpoints by the root mean square error of force components. For a spin-energy model, choose `FR:RMSE` for spatial forces or `FM:RMSE` for magnetic forces. See [spin loss weights](../model/outputs/spin.md#train-and-check-a-nio-frame).

```json
{
  "validating": {
    "full_validation": true,
    "full_val_start": 0,
    "validation_freq": 1000,
    "validation_metric": "F:RMSE",
    "save_best": true,
    "max_best_ckpt": 1
  }
}
```

This runs a separate pass every 1,000 steps. For the two-step water run, set `validation_freq` to 1. Read `val.log` for the metric values, units and selected checkpoint paths.

Full validation applies the [frame copy counts](../data/system.md#inputs-and-labels). Each reported quantity uses the frames that carry its labels, even when its loss weight is zero. Only periodic frames with virial labels contribute to virial and stress errors. Use [nonsingular cells](../test/test.md#evaluate-stress). Missing labels contribute no observations. Measured zeros count. For RMSE, pool the squared errors and valid counts across batches before taking the square root.

Per-atom energy errors use the number of atoms contributing to the energy. With [atomic coefficients](../model/outputs/energy.md#weighted-sums-of-atomic-energies) enabled, full validation compares the weighted sum with the label even in a force-only fit. [`dp test`](../test/test.md#interpret-energy-and-force-errors) evaluates the ordinary total and divides by all real atoms for its per-atom error.

With `save_best` enabled, training retains up to `max_best_ckpt` files with the lowest errors in each ranking. In `best.ckpt.<id>-<step>.t-<rank>.pt`, rank 1 has the lowest error. Check the paths in `val.log` against the files still present. Later improvements can rename or remove a file within the same ranking.

On restart, point `validating.save_best_dir` to the directory containing the selected files. The checkpoint records the most recent ranking that saved a file. Changing the validation paths or metric starts a separate ranking when the first file is saved under the new settings. For energy ranking, this also applies to changes in the use of atomic coefficients or the contributing types. Use a fresh path for changed validation data.

Keep `loss.symm_virial` unchanged when resuming a recorded full-validation run. Start a separate run to change this convention.

With [EMA](training-advanced.md#keep-checkpoints) enabled, set `validating.ema_full_validation` to `true` to rank averaged weights independently. The default log is `val_ema.log` and the selected files use the `best_ema.ckpt` prefix.

## View scalar metrics in TensorBoard

Install the optional viewer in the training environment.

```bash
python -m pip install tensorboard
```

In a fresh [water example](training.md), add these fields to the existing `training` object in `quickstart/dpa4c.json`. Keep its data settings and step budget.

```json
{
  "tensorboard": true,
  "tensorboard_log_dir": "log",
  "tensorboard_freq": 1
}
```

Run `dp train quickstart/dpa4c.json` from the example root. Once event files appear under `log/`, open a second terminal in the example root, alongside `quickstart/` and `log/`, and start TensorBoard.

```bash
tensorboard --logdir log
```

Open the local URL shown by TensorBoard. Check `train/learning_rate` and the per-task charts such as `Default/train/rmse_f` for the water example. Training scalars average ranks with observations for that task and quantity. TensorBoard skips a point if no rank has observations. Validation charts use sampled batches and current weights. The full-set and EMA results are in their validation logs.

## Record a trace

Set `training.profiling` to `true` for a Chrome trace in `timeline.json`, or choose a path with `training.profiling_file`. A `.gz` suffix requests compression. Distributed runs add the rank to the filename. Set `training.enable_profiler` to `true` to write PyTorch traces under `tensorboard_log_dir`. Both trace options work independently of scalar logging.

The profiler records steps 17–19 of a run with at least 19 steps remaining. For a shorter run, it records the final three steps or all remaining steps if fewer than three remain. Restarting begins a new capture schedule. Short traces can include initialization and compilation, so use a longer run to diagnose steady-state performance.
