# Multi-task training {{ pytorch_icon }}

> [!NOTE]
> **Supported backends**: PyTorch {{ pytorch_icon }}

> [!WARNING]
> We have deprecated TensorFlow backend multi-task training, please use the PyTorch one.

## Theory

The multi-task training process can simultaneously handle different datasets with properties that cannot be fitted in one network (e.g. properties from DFT calculations under different exchange-correlation functionals or different basis sets).
These datasets are denoted by $\boldsymbol x^{(1)}, \dots, \boldsymbol x^{(n_t)}$.
For each dataset, a training task is defined as

```math
    \min_{\boldsymbol \theta}   L^{(t)} (\boldsymbol x^{(t)}; \boldsymbol  \theta^{(t)}, \tau), \quad t=1, \dots, n_t.
```

In the PyTorch implementation, during the multi-task training process, all tasks can share any portion of the model parameters.
A typical scenario is that each task shares the same descriptor with trainable parameters $\boldsymbol{\theta}_ {d}$, while each has its own fitting network with trainable parameters $\boldsymbol{\theta}_ f^{(t)}$, thus
$\boldsymbol{\theta}^{(t)} = \{ \boldsymbol{\theta}_ {d} , \boldsymbol{\theta}_ {f}^{(t)} \}$.
At each training step, a task will be randomly selected from ${1, \dots, n_t}$ according to the user-specified probability,
and the Adam optimizer is executed to minimize $L^{(t)}$ for one step to update the parameter $\boldsymbol \theta^{(t)}$.
In the case of multi-GPU parallel training, different GPUs will independently select their tasks.
In the DPA-2 model, this multi-task training framework is adopted.[^1]

Compared with the previous TensorFlow implementation, the new support in PyTorch is more flexible and efficient.
In particular, it makes multi-GPU parallel training and even tasks beyond DFT possible,
enabling larger-scale and more general multi-task training to obtain more general pre-trained models.

## Perform the multi-task training using PyTorch

Training on multiple data sets (each data set contains several data systems) can be performed in multi-task mode,
typically with one common descriptor and multiple specific fitting nets for each data set.
To proceed, one need to change the representation of the model definition in the input script.
The core idea is to replace the previous single model definition {ref}`model <model>` with multiple model definitions {ref}`model/model_dict/model_key <model/model_dict/model_key>`,
define the shared parameters of the model part {ref}`shared_dict <model/shared_dict>`, and then expand other parts for multi-model settings.
Specifically, there are several parts that need to be modified:

- {ref}`model/shared_dict <model/shared_dict>`: The parameter definition of the shared part, including various descriptors,
  type maps (or even fitting nets can be shared). Each module can be defined with a user-defined `part_key`, such as `my_descriptor`.
  The content needs to align with the corresponding definition in the single-task training model component, such as the definition of the descriptor.
  The {ref}`spin <model/spin>` and `preset_out_bias` settings can be defined here as well, so that branches with the same magnetic elements or the same reference energies write them once.

- {ref}`model/model_dict <model/model_dict>`: The core definition of the model part and the explanation of sharing rules,
  starting with user-defined model name keys `model_key`, such as `my_model_1`.
  Each model part needs to align with the components of the single-task training {ref}`model <model>`, but with the following sharing rules:

  - If you want to share the current model component with other tasks, which should be part of the {ref}`model/shared_dict <model/shared_dict>`,
    you can directly fill in the corresponding `part_key`, such as
    `"descriptor": "my_descriptor", `
    to replace the previous detailed parameters. Here, you can also specify the shared_level, such as
    `"descriptor": "my_descriptor:shared_level", `
    and use the user-defined integer `shared_level` in the code to share the corresponding module to varying degrees.
  - For descriptors, `shared_level` can be set as follows:
    - Valid `shared_level` values are 0-1, depending on the descriptor type
    - Each level enables different sharing behaviors:
      - Level 0: Shares all parameters (default)
      - Level 1: Shares type embedding only
    - Not all descriptors support all levels (e.g., se_a only supports level 0)
  - For fitting nets, we only support the default `shared_level`=0, where all parameters will be shared except for `bias_atom_e` and `case_embd`.
  - `spin` and `preset_out_bias` are filled in the same way, such as `"spin": "my_spin"`. Each branch that names the entry uses it as if it were written in the branch; a branch that does not name it is unaffected.
  - To conduct multitask training, there are two typical approaches:
    1. **Descriptor sharing only**: Share the descriptor with `shared_level`=0. See [here](../../examples/water_multi_task/pytorch_example/input_torch.json) for an example.
    1. **Descriptor and fitting network sharing with data identification**:
       - Share the descriptor and the fitting network with `shared_level`=0.
       - {ref}`dim_case_embd <model[standard]/fitting_net[ener]/dim_case_embd>` must be set to the number of model branches, which will distinguish different data tasks using a one-hot embedding.
       - See [here](../../examples/water_multi_task/pytorch_example/input_torch_sharefit.json) for an example.
  - The parts that are exclusive to each model can be written following the previous definition.

- {ref}`loss_dict <loss_dict>`: The loss settings corresponding to each task model, specified by the `model_key`.
  Each {ref}`loss_dict/model_key <loss_dict/model_key>` contains the corresponding loss settings,
  which are the same as the definition in single-task training {ref}`<loss>`.

- {ref}`training/data_dict <training/data_dict>`: The data settings corresponding to each task model, specified by the `model_key`.
  Each `training/data_dict/model_key` contains the corresponding `training_data` and `validation_data` settings,
  which are the same as the definition in single-task training {ref}`training_data <training/training_data>` and {ref}`validation_data <training/validation_data>`.

- (Optional) {ref}`training/model_prob <training/model_prob>`: The sampling weight settings corresponding to each `model_key`, i.e., the probability weight in the training step.
  You can specify any positive real number weight for each task. The higher the weight, the higher the probability of being sampled in each training.
  This setting is optional and is only used when `num_epoch_dict` is not set. The default weights use each task's native data size: the number of NPY/HDF5 systems, or the number of retained LMDB frames on the PyTorch and PyTorch Exportable backends. Grouped inputs add these native sizes, without applying within-task group probabilities. Both PyTorch backends follow the established PyTorch rule; default task weights do not depend on batch size or nominal epoch length.

- (Optional) {ref}`training/num_epoch_dict <training/num_epoch_dict>`: The number of training epochs for each model branch, specified as a dictionary mapping `model_key` to epoch values (can be fractional).
  This allows different tasks to train for different numbers of epochs, which is particularly useful for multi-task fine-tuning scenarios
  where a data-rich pretrained model is jointly trained with a data-scarce downstream task.
  When set, `model_prob` is derived from the epoch targets and per-task totals:
  `model_prob[i] = num_epoch_dict[i] * per_task_total[i] / sum_j(num_epoch_dict[j] * per_task_total[j])`.
  The total training steps are computed as `ceil(sum_i(num_epoch_dict[i] * per_task_total[i]))`.
  This parameter is mutually exclusive with `training/model_prob` and `training/num_steps`.

- (Optional, PyTorch Exportable only) {ref}`training/task_sampling <training/task_sampling>` controls task selection across distributed ranks.
  This option requires at least two tasks; omit it for single-task training.
  The default, `"synchronized"`, selects the same task on every rank at each step.
  With `"independent"`, each rank samples its own task using the same task probabilities; one distributed update can therefore combine gradients from different tasks.
  Task probabilities and within-task data sampling are unchanged. These modes have the same expected task proportions but need not produce equivalent optimizer updates.
  Independent task random streams are derived from `training/seed` and the rank, and each rank's stream is saved in checkpoints for restart.
  Changing the mode when restarting requires `training/reset_data_progress: true`, which resets data progress as well as task selection.
  Independent-mode checkpoints identify their data-progress layout with `format: "per_rank_task_rng"` and store the authoritative selection RNG state for each rank.
  The default mode retains the existing `version: 1` data-progress format. Independent-mode checkpoints require a reader that supports the new format tag.

An example input for multi-task training two models in water system is shown as following:

```{literalinclude} ../../examples/water_multi_task/pytorch_example/input_torch.json
---
language: json
linenos:
---
```

## Finetune from the pre-trained multi-task model

To finetune based on the checkpoint `model.pt` after the multi-task pre-training is completed,
users can refer to [this section](./finetuning.md#fine-tuning-from-a-multi-task-pre-trained-model).

## Multi-task specific parameters

> [!NOTE]
> Details of some parameters that are the same as [the regular parameters](./train-input.rst) are not shown below.

```{eval-rst}
.. dargs::
   :module: deepmd.utils.argcheck
   :func: gen_args_multi_task
```

## Task conditioning for DPA4 fitting

For `dpa4_ener` / `sezm_ener`, select the representation through the shared
`task_embedding` interface. `type: "one-hot"` selects a fixed one-hot vector
on the PyTorch and PyTorch Exportable backends. `type: "embedding"` selects a
learned row and shared two-layer MLP on PyTorch Exportable (`--pt-expt`).
Both modes require an explicit positive `dim`; there is no default width.
For example, a learned width of 16 is configured as:

```json
{
  "type": "dpa4_ener",
  "neuron": [
    352
  ],
  "task_embedding": {
    "type": "embedding",
    "dim": 16
  }
}
```

The one-hot alternative for two tasks is
`"task_embedding": {"type": "one-hot", "dim": 2}`. Its width must cover the
task indices. The existing `dim_case_embd` spelling remains available for
one-hot configurations; specify only one of these two fields.

In learned mode, the existing task index selects a branch and its trainable
embedding row. Two shared affine layers, each followed by `tanh`, encode it before
concatenation with the descriptor. Both layers have input and output width
`dim`, with no residual connection. The fitting weights and MLP are shared,
while the embedding rows and atomic-energy biases are private. The
width does not depend on the number or ordering of branches: four tasks can
use three-dimensional task vectors. Single-task training also trains and saves
a vector, so a new-format single-task checkpoint can initialize multiple tasks.
Vectors use Adam's vector route under HybridMuon.

Initial vectors are seeded by the fitting seed and canonical branch name (the
configured `task` or `Default` for a single-task model), independently of branch
ordering. During fine-tuning, explicitly set `finetune_head` in every new branch
to select its parent. Each new vector copies that parent's value into independent
storage. Continue using the same embedding width and fitting architecture;
additional branches do not resize the shared network. A task must be registered
in the next training configuration before use. Training does not add heads to a
running optimizer or distributed wrapper.

For a fair comparison with one-hot conditioning, specify the same resolved
`neuron` widths rather than allowing a changed input width to change automatic
hidden widths. Learned vectors cannot be combined with `dim_case_embd`,
`case_film_embd`, or fitting MoE. Other training backends reject this option.
Legacy one-hot checkpoints are not automatically converted to learned vectors.
Initialization and restart reject a changed conditioning mode or embedding
width, even if the checkpoint tensors have matching shapes. These checks and
the backend restriction also apply to fittings nested in composed models.

Training checkpoints retain the embedding rows and both MLP layers. Freezing a
selected branch evaluates its MLP once and absorbs the resulting fixed code
into the first fitting affine layer, preserving that branch's outputs
within floating-point precision. Adding a head preserves existing weights;
subsequent updates of shared parameters can change predictions of old heads.
Freezing the shared fitting and MLP while training only new embedding rows is
a separate policy.

[^1]: Duo Zhang, Xinzijian Liu, Xiangyu Zhang, Chengqian Zhang, Chun Cai, Hangrui Bi, Yiming Du, Xuejian Qin, Anyang Peng, Jiameng Huang, Bowen Li, Yifan Shan, Jinzhe Zeng, Yuzhi Zhang, Siyuan Liu, Yifan Li, Junhan Chang, Xinyan Wang, Shuo Zhou, Jianchuan Liu, Xiaoshan Luo, Zhenyu Wang, Wanrun Jiang, Jing Wu, Yudi Yang, Jiyuan Yang, Manyi Yang, Fu-Qiang Gong, Linshuang Zhang, Mengchao Shi, Fu-Zhi Dai, Darrin M. York, Shi Liu, Tong Zhu, Zhicheng Zhong, Jian Lv, Jun Cheng, Weile Jia, Mohan Chen, Guolin Ke, Weinan E, Linfeng Zhang, Han Wang, DPA-2: a large atomic model as a multi-task learner. npj Comput Mater 10, 293 (2024). [DOI: 10.1038/s41524-024-01493-2](https://doi.org/10.1038/s41524-024-01493-2) licensed under a [Creative Commons Attribution (CC BY) license](http://creativecommons.org/licenses/by/4.0/).
