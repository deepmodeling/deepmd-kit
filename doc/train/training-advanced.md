# Resume and configure a run

## Resume training

Use a full training checkpoint (`.pt`) and the original input. Keep the architecture, task names, parameter sharing, trainability and optimizer settings unchanged. Use the same run directory so relative paths still identify the same systems.

The [water example](training.md) saves a checkpoint after each step. To simulate an interruption, restart from step 1. This command replaces the step 2 checkpoint and appends another step 2 row to `lcurve.out`. Save a separate copy first if you need to retain the original result.

```bash
dp train quickstart/dpa4c.json --restart model.ckpt-1.pt
```

Check that the log identifies the checkpoint and reports only batch 2. The two step 2 rows should agree on a deterministic CPU run. For an interrupted job, use `--restart model.ckpt.pt` to resume the latest saved step. The target `training.numb_steps` counts the entire run, including completed steps. Restarting at the target leaves no steps to run. Extending the target can change a [learning-rate schedule](learning-rate.md) derived from the total length.

A full checkpoint restores the model and optimizer and resumes the learning-rate schedule. It also carries the mixed-precision loss scale and moving average when in use. For [multi-task training](multi-task-training.md), restart all tasks together. Use [fine-tuning](finetuning.md) to take one head into a separate run.

### Continue the sampling sequence

Keep the dataset contents and paths, HDF5 groups, batching, sampling rules, seed and number of processes unchanged. The next batch follows the last consumed batch when the checkpoint contains the sampling state. Replacing data in place can change the samples even if the paths match.

- If you intentionally move data or change sampling rules, set {ref}`reset_data_progress <training/reset_data_progress>` to `true`. This restarts data and task sampling for every task while retaining training progress. Remove the setting for subsequent restarts.
- Changing the number of processes starts fresh sampling streams. The same applies to checkpoints without saved data positions. Batches may repeat.
- If the checkpoint lacks the optimizer state or step, use `--init-model` to start a separate run with compatible weights. A successful prediction alone does not establish that a file can resume training.

### Keep checkpoints

{ref}`save_ckpt <training/save_ckpt>` names the checkpoint prefix. Use `save_dir` to place numbered files in a separate directory. The latest-checkpoint link and `checkpoint` pointer stay beside the prefix, even with a separate `save_dir`. The default prefix gives `model.ckpt.pt` and `checkpoint` in the working directory. The multi-task example uses `multitask/model.ckpt.pt` and `multitask/checkpoint`. A run ending between `save_freq` intervals also saves its final step.

{ref}`max_ckpt_keep <training/max_ckpt_keep>` sets the number of recent checkpoints to retain. With retention enabled, saving after a restart can also remove files from later steps of the same run. Keep independent runs in separate directories. Use `ckpt_keep_ratio` to set the retention window as a fraction of the scheduled saves. This overrides both `max_ckpt_keep` and `ema_ckpt_keep`.

For an exponential moving average (EMA) of the parameters, set `training.enable_ema` to `true`. Each successful update retains the fraction `ema_decay` of the preceding average. Evaluate or [freeze](../freeze/freeze.md) the averaged weights from `model_ema.ckpt.pt`. Use the regular `model.ckpt.pt` to resume training with its EMA state.

## Choose batches

Set {ref}`training_data.systems <training/training_data/systems>` to a [system](../data/system.md), a parent directory or a list of paths. Directory discovery can find NPY, HDF5 and LMDB data. Check the expanded list at startup before assigning per-system settings.

Choose {ref}`batch_size <training/training_data/batch_size>` for each process. For a system with $n$ atoms per frame, the atom-budget rules use a positive integer $N$.

| Value            | How the batch is formed                                                                             |
| ---------------- | --------------------------------------------------------------------------------------------------- |
| Positive integer | Request this many frames per batch. A list assigns a size to each expanded system in order.         |
| `"auto:N"`       | Request $\lceil N/n \rceil$ frames. A full batch contains at least $N$ atoms. `"auto"` uses 32.     |
| `"max:N"`        | Request $\max(1, \lfloor N/n \rfloor)$ frames. A single larger frame forms its own batch.           |
| `"filter:N"`     | Use `"max:N"` and exclude systems or LMDB frames larger than $N$. Check that training data remain.  |
| `"mix:N"`        | For LMDB, pack frames of different sizes together. A single larger frame still forms its own batch. |

For `"mix:N"`, a model that accepts concatenated frames counts only real atoms against the budget. A model requiring equal frame widths counts the padded size, the number of frames times the largest atom count in the batch. Padding contributes no labels. An atom budget alone cannot bound memory for systems with very different neighbor counts.

Set either `training.numb_steps` for a fixed step budget or `training.numb_epoch` for a nominal number of passes. The latter accepts fractions. Random sampling can revisit a frame before it visits every other frame.

### Control how often a system contributes

Read `n_bch` and `prob` in the data summary as batch counts and batch-selection probabilities. Choose a policy within each training group.

- `auto_prob: "prob_sys_size"` allocates draws in proportion to batch counts. To assign 60% to the first two systems and 40% to the third, use `"prob_sys_size;0:2:0.6;2:3:0.4"`. The ending indices are exclusive.
- `auto_prob: "prob_uniform"` balances the expected number of sampled frames per retained system. Systems yielding 1 and 10 frames per batch receive batch probabilities of $10/11$ and $1/11$. Actual shares can change if a geometry filter rejects frames.
- {ref}`sys_probs <training/training_data/sys_probs>` sets explicit batch probabilities. Equal batch probabilities can give unequal frame counts.

For LMDB, uniform sampling includes the nonempty internal systems. A pass over $M$ such systems containing $N$ retained frames draws $\lceil N/M \rceil$ frames per system before distributed padding. Smaller systems may repeat frames. Larger systems may supply a different subset each pass.

### Combine collections

Use a list of `training_data` groups to control the share of a whole collection. From a fresh copy of `examples/` in the source repository, edit `quickstart/dpa4c.json`. To draw from two water systems with different atom budgets, replace the value of `training.training_data` with this list.

```json
[
  {
    "systems": "datasets/water/train/0",
    "batch_size": "max:512",
    "prob": 0.6
  },
  {
    "systems": "datasets/water/train/2",
    "batch_size": "max:256",
    "prob": 0.4
  }
]
```

Run `dp train quickstart/dpa4c.json` from the example root. Each batch comes from one group. Check for group probabilities 0.6 and 0.4 above the two system summaries. Both rows show `prob` equal to 1 because each group has only one system.

Assigned probabilities must sum to one if every group specifies `prob`. Groups without `prob` divide the remainder in proportion to their batch counts.

A single LMDB can use block weights for its internal system indices. In a group with several sources including LMDB, use `prob_sys_size` or `prob_uniform` and omit `sys_probs`. Give an LMDB its own group to assign a separate weight or use its internal indices.

### Reuse data statistics

Initialization samples each system and atom count in storage order, up to `model.data_stat_nbatch` nonempty batches per stream. The sample includes any final partial batch within this limit. Group probabilities and prefetching do not determine the sample. If a declared output has no labels in the sample, its statistics can use the first later batch with a valid label without changing the samples for other outputs.

Set `training.stat_file` to an HDF5 path ending in `.h5` or `.hdf5`, or to a directory for NumPy files. The default `stat_file_mode` of `"update"` writes missing entries. Use a fresh path when the training data or model settings change. Once the cache is complete, choose `"read"` to let concurrent runs share it. Missing entries then raise an error. For multiple tasks, set these fields under `training.data_dict` for each task and choose separate paths.

## Compile training

Use a [supported PyTorch installation](../install/install-from-source.md) and a C++ compiler. In a fresh copy of the [water example](training.md), edit `quickstart/dpa4c.json`. Set {ref}`training.enable_compile <training/enable_compile>` to `true` and run `dp train quickstart/dpa4c.json`. Check for the training compilation message and completion of both steps. Compare the errors with the uncompiled run on the same device. The first call includes compilation, so use a longer run to measure steady-state throughput.

Use full descriptor sharing when compiling a shared model. [Sharding stages 2 and 3](parallel-training.md#shard-training-state) exclude compilation. On CPU, compiling a periodic long-range model with a particle mesh requires PyTorch 2.13 or later. Set `validating.compiled_infer` separately to compile validation as well. The environment variable `DP_COMPILE_INFER` takes precedence.

## CUDA training

With CUDA operators installed, make the allocated NVIDIA GPU visible. From a fresh example root, run the {download}`DPA4.5 water example <../../examples/quickstart/dpa4.5.json>`.

```bash
DEVICE=cuda DP_CUDA_TRAIN=1 dp train quickstart/dpa4.5.json -o dpa4.5.out.json
```

Check the device in the startup log and look for the second step in `dpa4.5.out`. {envvar}`DP_CUDA_TRAIN` enables optimized operators for supported models. It does not select the device or the numerical precision.

### Mixed precision

Set {ref}`training.enable_amp <training/enable_amp>` to `"bf16"` or `"fp16"` for automatic mixed precision on supported GPUs. On NVIDIA GPUs, BF16 requires compute capability 8.0 or higher and FP16 requires 7.0 or higher. FP16 uses dynamic loss scaling. A rejected update consumes a batch without advancing the learning-rate schedule. On CPU an explicit AMP request gives a warning and training runs without AMP. [Hessian supervision](../model/train-energy-hessian.md) disables AMP and TF32 for the derivative calculation.

To use BF16 for the first 90% of the run, set `training.enable_amp` to `"bf16:0.9"`. The remaining steps disable both AMP and TF32, even if `training.enable_tf32` is enabled. The fraction applies to the total step count, including steps completed before restart.

An explicit AMP setting overrides `descriptor.use_amp`. Omitting it or setting it to `null` preserves the descriptor setting. For a full-precision comparison, turn off descriptor AMP where present, omit `training.enable_amp` and disable `training.enable_tf32`. Compare predictions on the same validation frames with the same `validating.amp_infer` and `validating.tf32_infer` settings. See [runtime variables](../env.md) for environment overrides.
