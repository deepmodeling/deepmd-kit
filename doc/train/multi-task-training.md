# Train and select multiple tasks

Use separate tasks when datasets have different targets for the same geometry, for example energies computed with different density functionals. A shared descriptor learns from all tasks. Each task can have its own fitting network and energy reference.

## Train two water tasks

Work from the root of a fresh copy of `examples/` in the source repository. The DPA4C Nano example assigns `datasets/water/train/0` to `water_1` and `datasets/water/train/2` to `water_2`.

```bash
DEVICE=cpu dp train training/multitask/input.json -o multitask.out.json &&
dp show multitask/model.ckpt-4.pt model-branch --json &&
dp test -m multitask/model.ckpt-4.pt --task water_2 --train-data training/multitask/input.json
```

The four-step run saves the resolved input in `multitask.out.json` and writes `multitask/model.ckpt-2.pt` and `multitask/model.ckpt-4.pt`. Look for `water_1` and `water_2` in the inspection report. The test selects the second head and reads all 80 frames from its training system. To test that head on the first task's system, add `--data-task water_1`. With a single-head archive, use `--data-task` alone to choose data from a multi-task input.

The learning curve `multitask.out` adds a task name to each metric, for example `rmse_f_trn_water_2`. By default a task without an update at the displayed step has `nan` in its training columns. Set `training.disp_avg` to `true` to average the available step metrics over each display interval. An unsampled task still has no training metric for that interval.

## Define the tasks

Use the same keys in three dictionaries.

| Entry                                                                | What each task supplies                                          |
| -------------------------------------------------------------------- | ---------------------------------------------------------------- |
| {dargs:argument}`model.model_dict <multi-task/model/model_dict>`     | The model components or references to shared components          |
| {dargs:argument}`loss_dict <multi-task/loss_dict>`                   | The loss and label weights                                       |
| {dargs:argument}`training.data_dict <multi-task/training/data_dict>` | Training data, optional validation data and any statistics cache |

The {download}`example input <../../examples/training/multitask/input.json>` defines `elements`, the descriptor `environment` and the fitting network `energy` in {dargs:argument}`model.shared_dict <multi-task/model/shared_dict>`. Both tasks refer to all three entries. The `dpa4c-nano-v20261111` preset supplies their common architecture.

:::{dropdown} Two-task water input

```{literalinclude} ../../examples/training/multitask/input.json
:language: json
```
:::

Every task must use the same ordered `type_map`. A named `type_map`, `spin` or `preset_out_bias` reuses settings. A shared `descriptor`, `fitting_net` or supported `long_range` component ties trainable weights. Copying identical network settings into separate tasks creates separate parameters.

The preset beside `model_dict` supplies defaults for the shared descriptor and fitting network. A task's own preset applies to its local components. Set overrides for a shared network in `shared_dict`. Without a model-wide preset, specify the shared network there, including its `type` when tasks have different defaults.

For independent fitting networks, replace the `"energy"` reference in each branch with a `fitting_net` object, for example `{"seed": 2}` in the first branch and `{"seed": 3}` in the second. Remove the unused `energy` entry from `shared_dict`.

In the example, a step on `water_1` updates the shared descriptor and the shared fitting network. With separate fitting networks, the same step updates the shared descriptor and only the `water_1` fitting network.

The description of multi-task training is adapted from Zhang et al. {cite:p}`Zhang_npjComputMater_2024_v10_p293` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Share only part of the model

A descriptor reference such as `"environment"` shares the full descriptor (level 0). DPA-1, DPA-2, DPA-3 and [SE-T with type embeddings](../model/representations/se-e3-tebd.md) also accept `"environment:1"` to share only the type embedding. Use level 0 with DPA4 and DPA4C.

In a [hybrid descriptor](../model/representations/hybrid.md), use the same references in `descriptor.list`. For example, `"environment:0"` uses the same shared network and preset defaults as a direct reference to `"environment"`.

To share a fitting network, refer to one `shared_dict` entry from both tasks. Output biases and case embeddings remain task-specific. In a fresh model, set `dim_case_embd` to the number of tasks sharing that network to assign distinct one-hot task codes. The example uses two codes and provides `Water2` as an alias for `water_2`. Omitting the task during testing selects `water_1` through its `Default` alias.

For [latent-charge interactions](../model/interactions/long-range.md), reference a complete `long_range` entry in `shared_dict` to share the charge network and kernel together. To share just one, give each task its own `long_range` object with `"type": "latent_charge"`. Set `charge_net` or `kernel` to the name of a component in `shared_dict` and define the other component inline. You can also reference two different shared entries.

A shared charge network uses common input statistics. Each network assigns its own task codes, so a charge network and a fitting network can serve different groups of tasks. Input conditions, output biases and reciprocal grids remain specific to each task.

## Allocate the training steps

With a fixed `training.numb_steps`, choose how to sample a task before selecting a [batch within that task](sampling.md#choose-batches).

- For fixed proportions, set {dargs:argument}`training.model_prob <multi-task/training/model_prob>` to a weight for every task. Weights must be nonnegative with a positive sum. The example gives both tasks equal probability. A short run can still select them an unequal number of times.
- For the same expected number of [nominal epochs](sampling.md#choose-batches), omit `model_prob` and set `model_prob_policy` to `"epoch_length"`. The per-process batch counts, filtering and within-task sampling probabilities determine the nominal epoch lengths.
- With neither setting, task weights count NPY systems and retained LMDB frames. Group sizes add without weighting by group probability.

To set a different target number of epochs for each task, use {dargs:argument}`training.num_epoch_dict <multi-task/training/num_epoch_dict>` in place of `numb_steps` and `model_prob`. For task $t$ let $e_t$ be its positive epoch target and $b_t$ its nominal batches per epoch. The total run length is $\lceil\sum_t e_t b_t\rceil$ steps and the sampling probability is $e_t b_t/\sum_j e_j b_j$.

For synchronized or independent task selection across processes, see [distributed training](/skills/deepmd-train/references/distributed.md).

## Resume the run or take one head

To replay steps 3 and 4, keep `DEVICE=cpu` and stay at the example root so the
data paths still point to the original systems. Follow **Replay a water
update** in `dp skills read deepmd-train references/restart.md`. Read
`multitask.out.json` in place of `out.json` in the Python block and
pass `--restart multitask/model.ckpt-2.pt` to `dp train`. Compare
`replay/lcurve.out` with the final two rows of `multitask.out`,
including the sampled tasks.

[Restart all tasks](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples) in their original `model_dict` order. Preserve their sharing and sampling choices. For a single output, select the task by name or alias when [fine-tuning](finetuning.md#fine-tuning-from-a-multi-task-pre-trained-model) or [freezing](../freeze/freeze.md). A frozen single-head model already identifies the selected weights.

## Multi-task input reference

See the [single-task fields](train-input.rst) for settings shared with an ordinary run.

```{eval-rst}
.. dargs::
   :module: deepmd.cli.doc
   :func: gen_args_multi_task
```
