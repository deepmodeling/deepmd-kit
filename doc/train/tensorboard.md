# TensorBoard

Install TensorBoard and enable scalar logging in the `training` section of your input.

```bash
pip install tensorboard
```

```json
{
  "training": {
    "tensorboard": true,
    "tensorboard_log_dir": "log",
    "tensorboard_freq": 1000
  }
}
```

Run `dp train input.json`. Once event files appear in `log`, start TensorBoard in a second terminal from the same directory.

```bash
tensorboard --logdir log
```

Open the URL printed by TensorBoard to view the learning rate and per-task metrics.

Training metrics are averaged across ranks running the same task. Validation charts use sampled batches and current model weights. Full validation and EMA results appear in the validation logs.

## PyTorch profiler

Set `training.enable_profiler` to `true` to save PyTorch traces in `tensorboard_log_dir`. Set `training.profiling` to `true` to save a Chrome trace to `profiling_file` (default `timeline.json`). Distributed runs add the rank to the filename. You can enable either or both formats without logging scalar metrics.

The profiler waits up to one step, warms up for up to 15 steps and records up to three steps. A 10-step run records steps 8–10. The schedule restarts when you resume training. If 24 steps remain, the profiler records steps 17–19 of the resumed run.

To view PyTorch traces, install `tensorboard` and `torch-tb-profiler`, launch TensorBoard with the trace directory and open the **PyTorch Profiler** tab.
