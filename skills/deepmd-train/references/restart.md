# Resume an interrupted run or start from weights

## Choose the starting state

| Goal                                                  | Option for `dp train input.json` | What to supply                                                    |
| ----------------------------------------------------- | -------------------------------- | ----------------------------------------------------------------- |
| Continue the same optimization                        | `--restart model.ckpt.pt`        | Full training checkpoint with optimizer and completed step        |
| Start at step zero with compatible weights            | `--init-model source.pt`         | Matching model, task names, ordered elements and parameter shapes |
| Adapt to a new task, head or supported element change | `--finetune source.pt`           | A source with a model definition and weights                      |

Choose one option. Use `dp show source.pt --json` to inspect the
architecture and tasks before choosing. Prediction alone cannot verify
the optimizer state. Keep a new run in its own directory, including
when using `--init-model`. With `--use-pretrain-script`, initialization
or fine-tuning can inherit the source model definition. Check the
resolved model, especially when you specified overrides.

Use `dp skills read deepmd-finetune` for head selection, family-specific
transfer rules and supported `.pt` files. Resume only from a complete
DeePMD-kit 4 training checkpoint.

## Resume with the same samples

Work from the original run directory. Retain the resolved network, data
paths and contents, element and task order, shared references, spin
settings, exclusions, trainable layers, optimizer, precision, schedule
and process count. Preserve the seed, batching and sampling settings.
Use the original launcher for a distributed run. Restore all tasks in
their original `model_dict` order.

If initialization or fine-tuning inherited networks with
`--use-pretrain-script`, use the resolved target input (for example,
`out.json`) in place of `input.json`. It contains the inherited
architecture. Choose an unused filename for the resolved restart input.

```bash
dp train input.json --restart model.ckpt.pt -o resumed.json
```

The default name `model.ckpt.pt` selects the latest saved step. A
numbered checkpoint selects a particular step. A later row left in
a log cannot advance the checkpoint. When batches remain and training
display is enabled, check the restart marker in the curve.

`training.numb_steps` counts batches consumed over the entire run.
After 600 batches with a target of 1,000, 400 remain. The next batch is
601 even if prefetch has already read it. With seven successful updates
in eight batches, the ninth batch starts at learning-rate index 7.
Only successful updates advance the schedule and the exponential moving
average (EMA). Extending the target can change the decay, warmup and
mixed-precision boundaries.

A target equal to the number of batches already consumed leaves no
work. The command succeeds without writing `resumed.json`, appending
a restart marker or saving another checkpoint. The Python result
retains the cumulative counts and has `final_checkpoint=None`.
A target below the consumed count is an error.

## Replay a water update

Start in the original `water/` directory after training the DPA4C Nano
example with `dp skills read deepmd-train`. The same check works in
`water/finetune` after `dp skills read deepmd-finetune`. Use the
`out.json` and numbered checkpoint from the run you want to check.
Keep the original data paths. Copying the data into another directory
changes the source recorded by the sampler.

Run this block once in a directory without a `replay/` entry. It sends
only the replay outputs to that directory.

```bash
mkdir replay &&
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("out.json").read_text())
cfg["training"].update(disp_file="replay/lcurve.out", save_ckpt="replay/model.ckpt")
with Path("replay/input.json").open("x") as stream:
    json.dump(cfg, stream, indent=2)
PY
DEVICE=cpu dp train replay/input.json -o replay/out.json --restart model.ckpt-1.pt &&
cat replay/lcurve.out
```

Check for a restart at batch 1 and a single new row for batch 2.
Compare its learning rate and errors with step 2 of `lcurve.out`.
Compare `replay/model.ckpt-2.pt` and `model.ckpt-2.pt` on the same
frames. Use the same device and precision. A deterministic replay
should reproduce the update.

## Resolve a restart failure

- **Missing state.** Use a full v4 training checkpoint. A v3 source
  file, a model-only checkpoint or an EMA snapshot cannot resume
  optimization. Start a separate run with `--init-model` for compatible
  weights or `--finetune` to transfer selected components.
- **Task, parameter or element mismatch.** Check task order, shared
  networks, element order and trainability against the resolved input.
  To take a single head into another run, use `--finetune` with `--task`.
- **Data mismatch.** Check the original paths, array copy counts, frame
  groups, seeds and sampling settings. The checks cannot detect every
  change to coordinates or labels. If you deliberately change sampling,
  set `training.reset_data_progress` to `true` for that restart only.
  At the same process count this resets sampling for every task while
  restoring the model random streams.
- **Different process count.** Training retains the model, optimizer,
  budget, epoch length, task probabilities and schedule progress. It starts fresh task and data sampling
  streams and warns that batches can repeat.
- **Checkpoint already exists.** A scheduled numbered file blocks a
  replay at the same destination. Keep the existing results. Use new
  output paths as in the water check above.

## Keep the right files

`training.save_ckpt` sets the prefix, by default `model.ckpt`.
A positive `save_freq` sets the interval in consumed batches. A run that
consumes at least one new batch also saves the last step, even with periodic
saving disabled. With a separate
`save_dir`, numbered files move there and the latest link and
`checkpoint` pointer stay beside the prefix. Archive the actual
numbered checkpoint with the input and data record.

`max_ckpt_keep` retains recent checkpoints, five by default. On restart,
older files still managed by this run can leave the retention window.
`ckpt_keep_ratio` sets the retention window to a fraction of scheduled
saves, rounded up, overriding `max_ckpt_keep` and `ema_ckpt_keep`.
Keep independent copies of milestones you want to retain indefinitely.

## Evaluate averaged weights

For EMA, set `training.enable_ema` to `true`. The default `ema_decay` of
0.999 gives each successful update a weight of 0.001 and retains 0.999
of the preceding average. With the default checkpoint prefix, evaluate
on the same validation data as the ordinary weights.

```bash
dp test -m model.ckpt.pt --valid-data input.json
dp test -m model_ema.ckpt.pt --valid-data input.json
```

For full validation of averaged weights, also enable
`validating.ema_full_validation` with the schedule from
`dp skills read deepmd-train references/own-data.md`.
This produces `val_ema.log` and, with best-model saving enabled,
`best_ema.ckpt` files. Resume from the regular checkpoint to continue
updating its EMA.
