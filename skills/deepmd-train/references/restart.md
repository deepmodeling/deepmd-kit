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
`out.json`) in place of `input.json` below. The restart command needs the
inherited architecture in place of empty network objects. Current
checkpoints can restore shared links. For older checkpoints that lack these links,
restore the original sharing references with the resolved settings.

```bash
dp train input.json --restart model.ckpt.pt -o resumed.json
```

The default link points to the latest saved step. Use a numbered file
to choose a specific step. To repeat earlier steps, use a separate
copy of the input and data. Training stops if a numbered checkpoint
it needs to write already exists. Keep each checkpoint together with
its link and pointer in the original directory.

Confirm that the log names the intended checkpoint. If it completed
step 600 and `training.numb_steps` is 1,000, the next batch is 601 and
400 batches remain. A display interval can hide the first resumed batch.
A target equal to the saved step leaves no work. Increasing the target
can change rate decay, warmup and mixed-precision boundaries calculated
from the total length.

The full checkpoint restores weights and buffers, optimizer, schedule
position and applicable loss scaling and moving averages. Current
checkpoints record sampling positions and random streams for the
next batch. For a reproducibility check, use **Resume from
step 1** in `water/quickstart/README.md` from `dp skills example water`.
Compare the rate and errors with the uninterrupted row, then compare
saved predictions on identical frames.

## Resolve a restart failure

- **Missing optimizer, parameter table or step.** Resume from a full
  checkpoint such as `model.ckpt.pt`. The exponential moving average
  (EMA) snapshot `model_ema.ckpt.pt` contains only averaged weights.
  A frozen descriptor with a close-contact history needs its saved
  contact policy. If restart information is missing, use `--init-model`
  to start a separate optimization.
- **Task, parameter or element mismatch.** Compare the resolved network
  settings, element order and shared components with the original run.
  To extract one task, use `--finetune` or `dp freeze` with `--task`.
- **Different data order.** Restore system paths, HDF5 groups, file
  contents, seeds and sampling rules. Changing the number of processes
  restarts the sampling streams. Older checkpoints without saved
  positions can also repeat batches. If model random states are missing,
  stochastic operations can give a different update on the same batch.
- **Changed sampling or an incompatible LMDB sampling record.** Set
  `training.reset_data_progress` to `true` for that restart only.
  This retains the optimizer and step but restarts data and task
  sampling across all tasks. Remove the setting for later restarts.
  It cannot make incompatible parameters loadable.

## Keep the right files

`training.save_ckpt` sets the prefix, by default `model.ckpt`.
A positive `save_freq` sets the interval in steps. Training also saves
the last step when it falls between intervals. With a separate
`save_dir`, numbered files move there and the latest link and
`checkpoint` pointer stay beside the prefix. Archive the actual
numbered checkpoint with the input and data record.

`max_ckpt_keep` retains recent checkpoints from the current invocation,
five by default. A restart leaves earlier numbered files in place.
`ckpt_keep_ratio` sets the retention window to a fraction of scheduled
saves, rounded up, overriding `max_ckpt_keep` and `ema_ckpt_keep`.
Keep independent copies of milestones you want to retain indefinitely.

## Evaluate averaged weights

For EMA, set `training.enable_ema` to `true`. The default `ema_decay` of
0.999 gives each successful update a weight of 0.001 and retains 0.999
of the preceding average. With the default checkpoint prefix, evaluate
on the same validation data as the ordinary weights.

```bash
dp test -m model.ckpt.pt --valid-data input.json -n 0
dp test -m model_ema.ckpt.pt --valid-data input.json -n 0
```

For full validation of averaged weights, also enable
`validating.ema_full_validation` with the schedule from
`dp skills read deepmd-train references/own-data.md`.
This produces `val_ema.log` and, with best-model saving enabled,
`best_ema.ckpt` files. Resume from the regular checkpoint to continue
updating its EMA.
