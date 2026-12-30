# Monitor errors and profile training

## Check performance on held-out frames

Set {ref}`training.validation_data.systems <training/validation_data/systems>` to the systems reserved for validation. The [water example](training.md) ships with training frames only. In a source checkout, work from a copy of `examples/` and set `systems` in `training.validation_data` to `["datasets/water/validation"]` in `quickstart/dpa4c.json`.

At each reporting step, `lcurve.out` adds `_val` columns beside the training errors. Set `training.disp_freq` to the interval in steps. The first step is also reported. {ref}`numb_btch <training/validation_data/numb_btch>` selects how many batches to draw across the validation data. Sampled errors can fluctuate because the frames change.

A `nan` in an individual column can indicate a missing reference label or a [task](multi-task-training.md) without a successful update in the interval. Check the data and task name before interpreting a missing value. Inspect nonfinite losses on labeled training batches separately.

## Select a checkpoint using the full validation set

For a single energy or spin-energy task with `training.zero_stage` below 2, configure `training.validation_data` and add the top-level `validating` section. This example ranks checkpoints by the root mean square error of the force components. Supply force labels and enable the force term in the loss.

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

This runs a separate pass every 1,000 steps. For the two-step water run, set `validation_freq` to 1 instead. Read `val.log` for the metric values, units and paths of the selected `best.ckpt` files. The ranking uses the full set. For force RMSE, squared errors and valid component counts accumulate across batches before taking the square root. See [testing a model](../test/test.md) to evaluate a chosen checkpoint on a separate test set.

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

Run `dp train quickstart/dpa4c.json` from the example root. Once event files appear under `log/`, start TensorBoard from a second terminal in that directory.

```bash
tensorboard --logdir log
```

Open the local URL shown by TensorBoard. Check `train/learning_rate` and the per-task charts such as `Default/train/rmse_f` for the water example. Training scalars average the metrics from ranks running the same task. Validation charts use sampled batches and current weights. The full-set and EMA results are in their validation logs.

## Record a trace

Set `training.profiling` to `true` for a Chrome trace in `timeline.json`, or choose a path with `training.profiling_file`. A `.gz` suffix requests compression. Distributed runs add the rank to the filename. Set `training.enable_profiler` to `true` to write PyTorch traces under `tensorboard_log_dir`. Both trace options work independently of scalar logging.

The profiler records steps 17–19 of a run with at least 19 steps remaining. For a shorter run, it records the final three steps or all remaining steps if fewer than three remain. Restarting begins a new capture schedule. Short traces can include initialization and compilation, so use a longer run to diagnose steady-state performance.
