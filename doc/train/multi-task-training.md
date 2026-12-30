# Multi-task training

## Theory

The multi-task training process can simultaneously handle different datasets with properties that cannot be fitted in one network (e.g. properties from DFT calculations under different exchange-correlation functionals or different basis sets).
These datasets are denoted by $\boldsymbol x^{(1)}, \dots, \boldsymbol x^{(n_t)}$.
For each dataset, a training task is defined as

```math
    \min_{\boldsymbol \theta}   L^{(t)} (\boldsymbol x^{(t)}; \boldsymbol  \theta^{(t)}, \tau), \quad t=1, \dots, n_t.
```

Tasks can share a descriptor with trainable parameters $\boldsymbol{\theta}_ {d}$, while each has its own fitting network with trainable parameters $\boldsymbol{\theta}_ f^{(t)}$, thus
$\boldsymbol{\theta}^{(t)} = \{ \boldsymbol{\theta}_ {d} , \boldsymbol{\theta}_ {f}^{(t)} \}$.
At each step the optimizer updates the parameters of the selected task, including shared parameters. DPA-2 uses this approach.[^1]

## Configure the tasks

Give each task a name. Use the same names in {ref}`model.model_dict <model/model_dict>`, {ref}`loss_dict <loss_dict>` and {ref}`training.data_dict <training/data_dict>`. Each task has its own model definition, loss and data settings. The fields within each branch follow the corresponding single-task definitions.

### Share model components

Define common entries in {ref}`model.shared_dict <model/shared_dict>`. Refer to them by name in each branch. For example, `"descriptor": "my_descriptor"` shares the full descriptor. Type maps, `spin` and `preset_out_bias` can also be defined once and reused by name.

- A shared descriptor defaults to level 0, which shares all parameters. With DPA-1, DPA-2 or DPA3, `"descriptor": "my_descriptor:1"` shares only the type embedding. DPA4 and DPA4C support level 0.
- A shared fitting network uses level 0. Output biases and case embeddings remain task-specific. To distinguish tasks with a one-hot embedding in a fresh model, set {ref}`dim_case_embd <model[standard]/fitting_net[ener]/dim_case_embd>` to the number of tasks in each fitting network.

The two water examples share [only the descriptor](../../examples/water_multi_task/pytorch_example/input_torch.json) or [both descriptor and fitting network](../../examples/water_multi_task/pytorch_example/input_torch_sharefit.json).

### Sample tasks

- Set {ref}`training/model_prob_policy <training/model_prob_policy>` to `epoch_length` with a fixed step budget to give each task the same expected number of nominal epochs. The trainer uses per-rank epoch batch counts, including filtering, batching and group probabilities, and applies rank zero's counts to every rank. Changing a system or group probability can therefore change task weights even at fixed frame counts. Set explicit `model_prob` to hold them fixed. This selects the task; sampling groups and systems within that task follows the data configuration. Omit the option to keep native-size weighting. Explicit `model_prob` or `num_epoch_dict` retains precedence.

- (Optional) {ref}`training/model_prob <training/model_prob>`: The sampling weight settings corresponding to each `model_key`, i.e., the probability weight in the training step.
  You can specify any positive real number weight for each task. The higher the weight, the higher the probability of being sampled in each training.
  This setting is optional and is only used when `num_epoch_dict` is not set. The default weights use each task's native data size: the number of NPY/HDF5 systems, or the number of retained LMDB frames. Grouped inputs add these native sizes, without applying within-task group probabilities. Default task weights do not depend on batch size or nominal epoch length.

- (Optional) {ref}`training/num_epoch_dict <training/num_epoch_dict>`: The number of training epochs for each model branch, specified as a dictionary mapping `model_key` to epoch values (can be fractional).
  This allows different tasks to train for different numbers of epochs, which is particularly useful for multi-task fine-tuning scenarios
  where a data-rich pretrained model is jointly trained with a data-scarce downstream task.
  When set, `model_prob` is derived from the epoch targets and per-task totals:
  `model_prob[i] = num_epoch_dict[i] * per_task_total[i] / sum_j(num_epoch_dict[j] * per_task_total[j])`.
  The total training steps are computed as `ceil(sum_i(num_epoch_dict[i] * per_task_total[i]))`.
  This parameter is mutually exclusive with `training/model_prob` and `training/numb_steps`.

- (Optional) {ref}`training/task_sampling <training/task_sampling>` controls task selection across distributed ranks.
  This option requires at least two tasks; omit it for single-task training.
  The default, `"synchronized"`, selects the same task on every rank at each step.
  With `"independent"`, each rank samples its own task using the same task probabilities; one distributed update can therefore combine gradients from different tasks.
  Task probabilities and within-task data sampling are unchanged. These modes have the same expected task proportions but need not produce equivalent optimizer updates.
  Independent task random streams are derived from `training/seed` and the rank, and each rank's stream is saved in checkpoints for restart.
  Changing the mode when restarting requires `training/reset_data_progress: true`, which resets data progress as well as task selection.

The water example trains two tasks with a shared descriptor.

```{literalinclude} ../../examples/water_multi_task/pytorch_example/input_torch.json
---
language: json
linenos:
---
```

To reuse the trained checkpoint, see [fine-tuning from a multi-task model](./finetuning.md#fine-tuning-from-a-multi-task-pre-trained-model).

## Multi-task specific parameters

> [!NOTE]
> Details of some parameters that are the same as [the regular parameters](./train-input.rst) are not shown below.

```{eval-rst}
.. dargs::
   :module: deepmd.utils.argcheck
   :func: gen_args_multi_task
```

[^1]: Duo Zhang, Xinzijian Liu, Xiangyu Zhang, Chengqian Zhang, Chun Cai, Hangrui Bi, Yiming Du, Xuejian Qin, Anyang Peng, Jiameng Huang, Bowen Li, Yifan Shan, Jinzhe Zeng, Yuzhi Zhang, Siyuan Liu, Yifan Li, Junhan Chang, Xinyan Wang, Shuo Zhou, Jianchuan Liu, Xiaoshan Luo, Zhenyu Wang, Wanrun Jiang, Jing Wu, Yudi Yang, Jiyuan Yang, Manyi Yang, Fu-Qiang Gong, Linshuang Zhang, Mengchao Shi, Fu-Zhi Dai, Darrin M. York, Shi Liu, Tong Zhu, Zhicheng Zhong, Jian Lv, Jun Cheng, Weile Jia, Mohan Chen, Guolin Ke, Weinan E, Linfeng Zhang, Han Wang, DPA-2: a large atomic model as a multi-task learner. npj Comput Mater 10, 293 (2024). [DOI: 10.1038/s41524-024-01493-2](https://doi.org/10.1038/s41524-024-01493-2) licensed under a [Creative Commons Attribution (CC BY) license](http://creativecommons.org/licenses/by/4.0/).
