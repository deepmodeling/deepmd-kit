# Advanced options

In this section, we will take `$deepmd_source_dir/examples/water/se_e2_a/input.json` as an example of the input file.

## Learning rate

See {doc}`learning-rate` for detailed documentation on learning rate schedules.

## Optimizer

Choose {ref}`Adam <optimizer[Adam]>`, {ref}`AdamW <optimizer[AdamW]>` or {ref}`HybridMuon <optimizer[HybridMuon]>` in the {ref}`optimizer <optimizer>` section of `input.json`.

```json
{
  "optimizer": {
    "type": "Adam"
  }
}
```

- {ref}`adam_beta1 <optimizer[Adam]/adam_beta1>` and {ref}`adam_beta2 <optimizer[Adam]/adam_beta2>` control the Adam/AdamW moment decay.
- {ref}`weight_decay <optimizer[Adam]/weight_decay>` applies L2 penalty in Adam, while {ref}`weight_decay <optimizer[AdamW]/weight_decay>` is decoupled in AdamW.

## Training parameters

Other training parameters are given in the {ref}`training <training>` section.

```json
    "training": {
        "training_data": {
            "systems":    ["../data/data_0/", "../data/data_1/", "../data/data_2/"],
            "batch_size": "auto"
        },
        "validation_data":{
            "systems":    ["../data/data_3"],
            "batch_size": 1,
            "numb_btch":  3
        },
        "numb_steps": 1000000,
        "seed":       1,
        "disp_file":  "lcurve.out",
        "disp_freq":  100,
        "save_freq":  1000
    }
```

The sections {ref}`training_data <training/training_data>` and {ref}`validation_data <training/validation_data>` give the training dataset and validation dataset, respectively. Taking the training dataset for example, the keys are explained below:

- {ref}`systems <training/training_data/systems>` provide paths of the training data systems. DeePMD-kit allows you to provide multiple systems with different numbers of atoms. This key can be a `list` or a `str`.
  - `str`: {ref}`systems <training/training_data/systems>` should be a valid path. It can be a system directory path (containing 'type.raw'), a DeePMD HDF5 container or group, or a parent directory path to recursively search for all system subdirectories.
  - `list`: {ref}`systems <training/training_data/systems>` gives a list of paths. Each string item in the list is processed the same way as individual string inputs, i.e., each path can be a system directory or a parent directory to recursively search for all system subdirectories.
  - You can also supply LMDB paths, lists of LMDB paths, and parent directories containing LMDB datasets. An LMDB dataset is terminal: discovery does not inspect its contents as additional datasets. NPY and LMDB sources may appear in the same group.
- At each training step, DeePMD-kit randomly picks {ref}`batch_size <training/training_data/batch_size>` frame(s) from one of the systems. The probability of using a system is by default in proportion to the number of batches in the system. More options are available for automatically determining the probability of using systems. One can set the key {ref}`auto_prob <training/training_data/auto_prob>` to
  - `"prob_uniform"` each retained system supplies the same long-run share of sampled frames. Batch-selection probabilities account for the number of frames returned per batch.
  - `"prob_sys_size"` the probability of using a system is proportional to its number of batches.
  - `"prob_sys_size; sidx_0:eidx_0:w_0; sidx_1:eidx_1:w_1;..."` the `list` of systems is divided into blocks. Block `i` has systems ranging from `sidx_i` to `eidx_i`. The probability of using a system from block `i` is proportional to `w_i`. Within one block, the probability of using a system is proportional to its size.
- An example of using `"auto_prob"` is given below. The probability of using `systems[2]` is 0.4, and the sum of the probabilities of using `systems[0]` and `systems[1]` is 0.6. If the number of frames in `systems[1]` is twice of `system[0]`, then the probability of using `system[1]` is 0.4 and that of `system[0]` is 0.2.

```json
    "training_data": {
        "systems":    ["../data/data_0/", "../data/data_1/", "../data/data_2/"],
        "auto_prob":  "prob_sys_size; 0:2:0.6; 2:3:0.4",
        "batch_size": "auto"
    }
```

- The probability of using systems can also be specified explicitly with key {ref}`sys_probs <training/training_data/sys_probs>` which is a list having the length of the number of systems. For example

```json
    "training_data": {
        "systems":    ["../data/data_0/", "../data/data_1/", "../data/data_2/"],
        "sys_probs":  [0.5, 0.3, 0.2],
        "batch_size": "auto:32"
    }
```

- The key {ref}`batch_size <training/training_data/batch_size>` specifies the number of frames used to train or validate the model in a training step. It can be set to
  - `list`: the length of which is the same as the {ref}`systems <training/training_data/systems>`. The batch size of each system is given by the elements of the list.

  - `int`: all systems use the same batch size.

  - `"auto"`: the same as `"auto:32"`, see `"auto:N"`

  - `"auto:N"`: automatically determines the batch size so that the {ref}`batch_size <training/training_data/batch_size>` times the number of atoms in the system is **no less than** `N`.

  - `"max:N"`: automatically determines the batch size so that the {ref}`batch_size <training/training_data/batch_size>` times the number of atoms in the system is **no more than** `N`. The minimum batch size is 1.

  - `"filter:N"`: the same as `"max:N"` but removes the systems with the number of atoms larger than `N` from the data set. Throws an error if no system is left in a dataset.

  - `"mix:N"`: mixed-nloc batching for LMDB data sets. Frames of different atom counts share a batch, which is closed only when the next frame would push its atom axis past `N`. How that axis is laid out follows from the model and needs no configuration of its own:

    - For models that support **flat** batches, the loader concatenates frames in shuffled order. `N` counts real atoms, with no padding.

    - Other models use **rectangular** batches with shape `(nframes, nloc, ...)`. The loader sorts frames by atom count and pads each frame to the widest one in its batch. Here `N` counts all slots including padding, `nframes * max_nloc`. The neighbor search, model and loss skip padding atoms marked `atype = -1`. Sorting minimizes the number of batches under this budget.

    Either way, a lone frame with more than `N` atoms still forms a batch of its own. Every other rule keeps a batch uniform in atom count, which leaves batches under-filled wherever an atom-count group is small; `"mix:N"` keeps them all close to `N` atoms instead.

    Filling batches also makes the *sampling weight* more faithful. Per-atom loss terms (force, atomic energy) pool over a batch's real labels, so a frame already counts in proportion to its atom count there. Frame-level terms (energy, virial) weigh the frames of a batch equally, so a frame counts for `1 / nframes`, and an atom budget makes `nframes` follow the atom count. `"max:N"` distorts that wherever an atom-count group is too small to fill a batch — its few frames form a short batch and each is over-weighted many times over — while `"mix:N"` packs them with their neighbours and lands much closer to the intended weighting.
- The key {ref}`numb_btch <training/validation_data/numb_btch>` in {ref}`validation_data <training/validation_data>` gives the number of batches of model validation. Note that the batches may not be from the same system

### Reusing data statistics

Set `training.stat_file` to cache the statistics used to initialize a model. A `.h5` or `.hdf5` path selects an HDF5 file. Other paths select a directory of NumPy files. For example, `"stat_file": "water.h5"` reuses the statistics in later runs with the same data and model settings. By default, `stat_file_mode` is `"update"` and writes missing entries. Once the cache is complete, set `"stat_file_mode": "read"` to let several training processes read the same file concurrently. Missing entries then raise an error. For multi-task training, put the cache settings under `training.data_dict.<task>` for each task and use a separate cache path per task.

### Averaging model parameters

Set `training.enable_ema` to `true` to maintain an exponential moving average (EMA) of the parameters. EMA requires `zero_stage < 2`. Each update retains a fraction `ema_decay` of the previous average (default `0.999`). Periodic EMA checkpoints have `_ema` in their prefix. Select an EMA checkpoint as the input to `dp freeze` to export the averaged weights. See the checkpoint settings below for `ema_ckpt_keep` and `ckpt_keep_ratio`.

### Data groups

`training_data` accepts either the dictionary shown above or a nonempty list of dictionaries. Each dictionary defines a group with its own `systems`, `batch_size`, and within-group sampling options. The optional `prob` specifies the probability of drawing a training batch from the entire group, including every dataset found recursively under its paths:

```json
"training_data": [
    {
        "systems": "../data/collection_a",
        "batch_size": "auto:32",
        "prob": 0.6
    },
    {
        "systems": ["../data/collection_b", "../data/extra"],
        "batch_size": "auto:64",
        "prob": 0.4
    }
]
```

The first group's datasets together receive probability 0.6, regardless of how many datasets its path contains. The second group's datasets together receive probability 0.4. Batches do not combine frames from different groups.

`prob` is an absolute probability between 0 and 1. If every group specifies it, the probabilities must sum to 1. Groups without `prob` share the remaining probability in proportion to their batch counts. Omitting `prob` everywhere therefore preserves size-based sampling; it does not give equally sized shares to differently sized groups. Within each group, `auto_prob` determines the system sampling rule; explicit `sys_probs` specify batch-selection probabilities.

For a group containing exactly one LMDB, `auto_prob` addresses that LMDB's internal systems, independently of the group's `prob`:

```json
"training_data": [
    {
        "systems": "../data/first.lmdb",
        "batch_size": "filter:450",
        "auto_prob": "prob_sys_size;0:10:0.5;10:30:0.5",
        "prob": 0.6
    },
    {
        "systems": "../data/second.lmdb",
        "batch_size": "filter:450",
        "prob": 0.4
    }
]
```

If a group expands to multiple sources and includes LMDB, `auto_prob` can be `"prob_sys_size"` (the default) or `"prob_uniform"`, and `sys_probs` must be omitted. Custom block rules still require a single LMDB because their system indices are local to that dataset. To assign source weights or configure different block rules, put each LMDB in a separate group. Existing dictionary configurations, NPY `sys_probs`, and single-LMDB block rules remain supported.

For `"prob_uniform"`, each NPY/HDF5 system and each nonempty internal LMDB system counts once after `filter:N` is applied. An LMDB without internal system identifiers counts as one system. The rule is independent of how systems are split among LMDB files: systems containing 100 and 900 frames each supply half the sampled frames. LMDB sampling balances the internal frame counts before applying the native batch packing; `mix:N` continues to combine systems. Source-selection weights also correct for differing batch frame counts. Uniform frame shares do not imply equal contributions to each batch or to the loss, and subsequent geometric frame rejection can change the retained training shares.

For an LMDB containing `N` retained frames in `M` nonempty systems, a uniform sampling pass draws `ceil(N / M)` frames from each system. Before distributed batch padding, the pass therefore contains fewer than `N + M` frame indices, rather than scaling with the largest system. Larger systems contribute a random subset without replacement; smaller systems retain their frames and repeat them to fill their quota. A pass need not visit every frame of a larger system. Subsets change with the sampler epoch and remain reproducible from its seed. `numb_epoch` and omitted outer-group probabilities use the resulting native batch counts; an explicit outer `prob` is unchanged. Custom block rules retain their existing non-shrinking targets.

For example, systems returning batches of 1 and 10 frames receive batch probabilities of 10/11 and 1/11 under `prob_uniform`. The calculation includes short batches. Explicit `sys_probs` and outer group `prob` remain batch probabilities.

`validation_data` takes a dictionary. Its `systems` accepts the same recursive paths and multiple-LMDB inputs. `numb_btch` applies to the whole validation dataset.

### Mixed precision

On NVIDIA GPUs, set {ref}`enable_amp <training/enable_amp>` to `"bf16"` (compute capability 8.0 or higher) or `"fp16"` (7.0 or higher). FP16 uses automatic loss scaling. On CPU, training keeps full precision.

To use BF16 for the first 90% of training and finish with AMP and TF32 disabled, set the following options in `training`.

```json
{
  "enable_amp": "bf16:0.9",
  "enable_tf32": true
}
```

The fraction ranges from 0 to 1 and defaults to 1. Setting `enable_amp` overrides `descriptor.use_amp`. Omitting it or setting it to `null` preserves the descriptor setting. Validation uses the inference precision settings.

### Logging and checkpoints

- {ref}`numb_steps <training/numb_steps>` The number of training steps.
- {ref}`seed <training/seed>` The random seed for getting frames from the training data set.
- {ref}`disp_file <training/disp_file>` The file for printing learning curve.
- {ref}`disp_freq <training/disp_freq>` The frequency of printing learning curve. Set in the unit of training steps
- {ref}`save_freq <training/save_freq>` The frequency of saving checkpoint.
- {ref}`save_dir <training/save_dir>` The directory where periodic checkpoints are written. It is created recursively if missing, while the `model.ckpt.pt` symlinks and the `checkpoint` pointer file stay in the working directory. Defaults to the working directory.
- {ref}`max_ckpt_keep <training/max_ckpt_keep>` The number of recent periodic checkpoints retained for each checkpoint family. EMA checkpoints inherit this window by default; {ref}`ema_ckpt_keep <training/ema_ckpt_keep>` may override it when a different EMA window is required.
- {ref}`ckpt_keep_ratio <training/ckpt_keep_ratio>` An alternative to `max_ckpt_keep` that keeps a sliding window of `ceil(ckpt_keep_ratio * ceil(numb_steps / save_freq))` most recent checkpoints, i.e. the final `ckpt_keep_ratio` fraction of the run by step. It overrides `max_ckpt_keep` (and `ema_ckpt_keep`) when set, and works the same whether the run length is given by `numb_steps` or `numb_epoch`.

## CUDA training

On NVIDIA GPUs, enable CUDA operators for supported DPA4 and DPA4.5 configurations with {envvar}`DP_CUDA_TRAIN`. For example, run the [DPA4.5 water input](../../examples/water/dpa4/input_dpa45.json) from its directory.

```bash
DP_CUDA_TRAIN=1 dp train input_dpa45.json
```

To keep DPA4 and DPA4C training in FP32, set `descriptor.use_amp` to `false`, omit `training.enable_amp` and keep `training.enable_tf32` off. See [mixed precision](#mixed-precision) for BF16 and FP16 settings.

For [Hessian-vector products](../model/train-energy-hessian.md#hessian-vector-products), both `exact` and `finite_difference` disable AMP and TF32 for the Hessian calculation.

## Resume training

To continue an interrupted run, supply a checkpoint containing the training state.

```bash
dp train input.json --restart model.ckpt.pt
```

When checkpoint retention is enabled, writing the next periodic or EMA checkpoint at step `N` removes checkpoints from the same family numbered above `N`. This keeps files from a longer run out of the retention window.

Optimizer checkpoints retain each rank's position in the training data and the random-generator states for task and system selection. With unchanged data, paths, batching, `training.seed` and rank count, a restart continues from the next training batch. Statistics, compilation warmup and learning-curve evaluation do not advance this position. For grouped inputs, keep the group structure, probabilities and sampling policy unchanged.

- If the rank count changes, training resumes the model, optimizer and step with fresh sampling state. The trainer warns that batches may repeat.
- To relocate data or change sampling settings at the same rank count, set `training.reset_data_progress` to `true`. This resets sampling for all tasks while resuming the model, optimizer, learning-rate schedule and step. The default (`false`) requires compatible saved sampling state when present. Invalid progress records still raise an error.
- Use the same directory and HDF5 path spelling, including any HDF5 group. Paths identify sources but cannot detect all changes to the data in place. Even an unchanged copy at a different path requires a reset.

Checkpoints without data progress start sampling afresh. Resuming the data order alone does not guarantee bitwise-identical training.

## Start from existing weights

Use `--init-model` with a matching architecture to start a new run from trained weights. Neither initialization nor [fine-tuning](finetuning.md) restores the previous data position.

```bash
dp train input.json --init-model model.ckpt.pt
```

## Options and environment variables

```{program-output} dp train -h
```

See [thread settings](../troubleshooting/howtoset_num_nodes.md) and [runtime environment variables](../env.md) for control over CPU parallelism.
