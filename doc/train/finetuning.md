# Finetune the pre-trained model {{ tensorflow_icon }} {{ pytorch_icon }} {{ paddle_icon }}

> [!NOTE]
> **Supported backends**: TensorFlow {{ tensorflow_icon }}, TensorFlow 2
> {{ tensorflow_icon }}, PyTorch {{ pytorch_icon }}, Paddle {{ paddle_icon }}

Pretraining-and-finetuning is a widely used approach in other fields such as Computer Vision (CV) or Natural Language Processing (NLP)
to vastly reduce the training cost, while it's not trivial in potential models.
Compositions and configurations of data samples or even computational parameters in upstream software (such as VASP)
may be different between the pre-trained and target datasets, leading to energy shifts or other diversities of training data.

Recently the emerging of methods such as [DPA-1](https://www.nature.com/articles/s41524-024-01278-7) has brought us to a new stage where we can
perform similar pretraining-finetuning approaches.
They can hopefully learn the common knowledge in the pre-trained dataset (especially the `force` information)
and thus reduce the computational cost in downstream training tasks.

## TensorFlow Implementation {{ tensorflow_icon }}

If you have a pre-trained model `pretrained.pb`
(here we support models using [`se_atten`](../model/train-se-atten.md) descriptor and [`ener`](../model/train-energy.md) fitting net)
on a large dataset (for example, [OC2M](https://github.com/Open-Catalyst-Project/ocp/blob/main/DATASET.md) in
DPA-1 [paper](https://www.nature.com/articles/s41524-024-01278-7)), a finetuning strategy can be performed by simply running:

```bash
$ dp train input.json --finetune pretrained.pb
```

The command above will change the energy bias in the last layer of the fitting net in `pretrained.pb`,
according to the training dataset in input.json.

> [!WARNING]
> Note that in TensorFlow, model parameters including the `type_map` will be overwritten based on those in the pre-trained model.
> Please ensure you are familiar with the configurations in the pre-trained model, especially `type_map`, before starting the fine-tuning process.
> The elements in the training dataset must be contained in the pre-trained dataset.

The finetune procedure will inherit the model structures in `pretrained.pb`,
and thus it will ignore the model parameters in `input.json`,
such as {ref}`descriptor <model[standard]/descriptor>`, {ref}`fitting_net <model[standard]/fitting_net>`,
{ref}`type_embedding <model/type_embedding>` and {ref}`type_map <model/type_map>`.
However, you can still set the `trainable` parameters in each part of `input.json` to control the training procedure.

To obtain a more simplified script, for example, you can change the {ref}`model <model>` part in `input.json` to perform finetuning:

```json
    "model": {
        "type_map":     ["O", "H"],
        "type_embedding": {"trainable":  true},
        "descriptor" :  {},
        "fitting_net" : {}
    }
```

## PyTorch Implementation {{ pytorch_icon }}

In PyTorch version, we have introduced an updated, more adaptable approach to fine-tuning. This methodology encompasses two primary variations:

### Single-task fine-tuning

#### Fine-tuning from a single-task pre-trained model

By saying "single-task pre-trained", we refer to a model pre-trained on one single dataset.
This fine-tuning method is similar to the fine-tune approach supported by TensorFlow.
It utilizes a single-task pre-trained model (`pretrained.pt`) and modifies the energy bias within its fitting net before continuing with training.
The command for this operation is:

```bash
$ dp --pt train input.json --finetune pretrained.pt
```

In this case, it is important to note that the fitting net weights, except the energy bias, will be automatically set to those in the pre-trained model. This default setting is consistent with the implementations in TensorFlow.
If you wish to conduct fine-tuning using a randomly initialized fitting net in this scenario, you can manually adjust the `--task` parameter (aliases: `--head`, `--model-branch`) to "RANDOM":

```bash
$ dp --pt train input.json --finetune pretrained.pt --task RANDOM
```

The model section in input.json **must be the same as that in the pretrained model**,
apart from the native-spin initialization described below.
If you do not know the model params in the pretrained model, you can add `--use-pretrain-script` in the fine-tuning command:

```bash
$ dp --pt train input.json --finetune pretrained.pt --use-pretrain-script
```

The model section will be overwritten (except the `type_map` subsection) by that in the pretrained model and then the input.json can be simplified as follows:

```json
    "model": {
        "type_map":     ["O", "H"],
        "descriptor" :  {},
        "fitting_net" : {}
    }
```

With or without `--use-pretrain-script`, a descriptor with `add_chg_spin_ebd`
uses the `default_chg_spin` set in input.json; an unset one takes the value of
the pretrained model.

#### Initializing native spin from a spin-free checkpoint

PyTorch DPA4/SeZM and PyTorch Exportable DPA4/DPA4C models support spin-free
pretraining with a native-spin target. The source and target must use the same
descriptor family and identical ordered `type_map` values. Set the target's
`spin.scheme` to `native` and configure `use_spin`; these settings are retained
even with `--use-pretrain-script`. The same rule applies to each selected branch
in multi-task fine-tuning.

For DPA4C with `dpa4_ener` or `sezm_ener`, automatic hidden widths
(an omitted `neuron` or zero entries) inherit the pretrained widths.
Explicit widths must match the pretrained network.

Adding spin channels widens the input to the first fitting layer. Transferring
the fitting weights requires that this layer have no residual connection in
either model. For a layer with residuals enabled, the output width must differ
from both the input width and twice the input width, before and after widening.
Otherwise, use `--task RANDOM` or set `"finetune_head": "RANDOM"` on the
target branch to initialize a fresh fitting network.

Fine-tuning preserves geometric statistics. DPA4C calibrates magnetic inputs
from the fine-tuning data before adjusting each task's energy bias. Tasks that
share a descriptor use a common calibration. When restarting, keep the same
magnetic elements in `use_spin`.

#### Fine-tuning from a multi-task pre-trained model

Additionally, within the PyTorch implementation and leveraging the flexibility offered by the framework and the multi-task training process proposed in DPA2 [paper](https://doi.org/10.1038/s41524-024-01493-2),
we also support more general multitask pre-trained models, which includes multiple datasets for pre-training. These pre-training datasets share a common descriptor while maintaining their individual fitting nets,
as detailed in the paper above.

For fine-tuning using this multitask pre-trained model (`multitask_pretrained.pt`),
one can select a specific branch (e.g., `CHOOSEN_BRANCH`) included in `multitask_pretrained.pt` for fine-tuning with the following command:

```bash
$ dp --pt train input.json --finetune multitask_pretrained.pt --task CHOOSEN_BRANCH
```

> [!NOTE]
> One can check the available model branches in multi-task pre-trained model by referring to the documentation of the pre-trained model or by using the following command:
>
> ```bash
> dp --pt show multitask_pretrained.pt model-branch
> ```

This command will start fine-tuning based on the pre-trained model's descriptor and the selected branch's fitting net.
If `--task` is not set or set to "RANDOM", a randomly initialized fitting net will be used.

### Multi-task fine-tuning

In typical scenarios, relying solely on single-task fine-tuning might gradually lead to the forgetting of information from the pre-trained datasets.
In more advanced scenarios, it is desirable for the model to explicitly retain information from the pre-trained data during fine-tuning to prevent forgetting,
which could be more beneficial for fine-tuning.

To achieve this, it is first necessary to clearly identify the datasets from which the pre-trained model originates and to download the corresponding datasets
that need to be retained for subsequent multitask fine-tuning.
Then, prepare a suitable input script for multitask fine-tuning `multi_input.json` as the following steps.

- Suppose the new dataset for fine-tuning is named `DOWNSTREAM_DATA`, and the datasets to be retained from multitask pre-trained model are `PRE_DATA1` and `PRE_DATA2`. One can:

1. Refer to the [`multi-task-training`](./multi-task-training) document to prepare a multitask training script for two systems,
   ideally extracting parts (i.e. {ref}`model_dict <model/model_dict>`, {ref}`loss_dict <loss_dict>`, {ref}`data_dict <training/data_dict>` and {ref}`model_prob <training/model_prob>` parts) corresponding to `PRE_DATA1` and `PRE_DATA2` directly from the training script of the pre-trained model.
1. For `DOWNSTREAM_DATA`, select a desired branch to fine-tune from (e.g., `PRE_DATA1`), copy the configurations of `PRE_DATA1` as the configuration for `DOWNSTREAM_DATA` and insert the corresponding data path into the {ref}`data_dict <training/data_dict>`,
   thereby generating a three-system multitask training script.
1. In the {ref}`model_dict <model/model_dict>` for `DOWNSTREAM_DATA`, specify the branch from which `DOWNSTREAM_DATA` is to fine-tune using:
   `"finetune_head": "PRE_DATA1"`.

The complete `multi_input.json` should appear as follows ("..." means copied from input script of pre-trained model):

```json
  "model": {
    "shared_dict": {
      ...
    },
    "model_dict": {
      "PRE_DATA1": {
        "type_map": ...,
        "descriptor": ...,
        "fitting_net": ...
      },
      "PRE_DATA2": {
        "type_map": ...,
        "descriptor": ...,
        "fitting_net": ...
      },
      "DOWNSTREAM_DATA": {
        "finetune_head": "PRE_DATA1",
        "type_map": ...,
        "descriptor": ...,
        "fitting_net": ...
      },
    }
  },
  "learning_rate": ...,
  "loss_dict": {
      "PRE_DATA1": ...,
      "PRE_DATA2": ...,
      "DOWNSTREAM_DATA": ...
  },
  "training": {
    "model_prob": {
      "PRE_DATA1": 0.5,
      "PRE_DATA2": 0.5,
      "DOWNSTREAM_DATA": 1.0
    },
    "data_dict": {
      "PRE_DATA1": ...,
      "PRE_DATA2": ...,
      "DOWNSTREAM_DATA": {
        "training_data": "training_data_config_for_DOWNSTREAM_DATA",
        "validation_data": "validation_data_config_for_DOWNSTREAM_DATA"
      }
    },
    ...
  }
```

Subsequently, run the command:

```bash
dp --pt train multi_input.json --finetune multitask_pretrained.pt
```

This will initiate multitask fine-tuning, where for branches `PRE_DATA1` and `PRE_DATA2`,
it is akin to continuing training in `init-model` mode, whereas for `DOWNSTREAM_DATA`,
fine-tuning will be based on the fitting net from `PRE_DATA1`.
You can set `model_prob` for each dataset just the same as that in normal multitask training.

## Paddle Implementation {{ paddle_icon }}

In Paddle version, we have introduced an updated, more adaptable approach to fine-tuning. This methodology encompasses two primary variations:

### Single-task fine-tuning

#### Fine-tuning from a single-task pre-trained model

By saying "single-task pre-trained", we refer to a model pre-trained on one single dataset.
This fine-tuning method is similar to the fine-tune approach supported by TensorFlow.
It utilizes a single-task pre-trained model (`pretrained.pd`) and modifies the energy bias within its fitting net before continuing with training.
The command for this operation is:

```bash
$ dp --pd train input.json --finetune pretrained.pd
```

In this case, it is important to note that the fitting net weights, except the energy bias, will be automatically set to those in the pre-trained model. This default setting is consistent with the implementations in TensorFlow.
If you wish to conduct fine-tuning using a randomly initialized fitting net in this scenario, you can manually adjust the `--task` parameter (aliases: `--head`, `--model-branch`) to "RANDOM":

```bash
$ dp --pd train input.json --finetune pretrained.pd --task RANDOM
```

The model section in input.json **must be the same as that in the pretrained model**.
If you do not know the model params in the pretrained model, you can add `--use-pretrain-script` in the fine-tuning command:

```bash
$ dp --pd train input.json --finetune pretrained.pd --use-pretrain-script
```

The model section will be overwritten (except the `type_map` subsection) by that in the pretrained model and then the input.json can be simplified as follows:

```json
    "model": {
        "type_map":     ["O", "H"],
        "descriptor" :  {},
        "fitting_net" : {}
    }
```

#### Fine-tuning from a multi-task pre-trained model

Additionally, within the Paddle implementation and leveraging the flexibility offered by the framework and the multi-task training process proposed in DPA2 [paper](https://arxiv.org/abs/2312.15492),
we also support more general multitask pre-trained models, which includes multiple datasets for pre-training. These pre-training datasets share a common descriptor while maintaining their individual fitting nets,
as detailed in the paper above.

For fine-tuning using this multitask pre-trained model (`multitask_pretrained.pd`),
one can select a specific branch (e.g., `CHOOSEN_BRANCH`) included in `multitask_pretrained.pd` for fine-tuning with the following command:

```bash
$ dp --pd train input.json --finetune multitask_pretrained.pd --task CHOOSEN_BRANCH
```

> [!NOTE]
> One can check the available model branches in multi-task pre-trained model by referring to the documentation of the pre-trained model or by using the following command:
>
> ```bash
> dp --pd show multitask_pretrained.pd model-branch
> ```

This command will start fine-tuning based on the pre-trained model's descriptor and the selected branch's fitting net.
If `--task` is not set or set to "RANDOM", a randomly initialized fitting net will be used.

## TensorFlow 2 Implementation {{ tensorflow_icon }}

TensorFlow 2 fine-tuning reuses the same `--finetune` flag as the legacy
TensorFlow backend:

```bash
dp --tf2 train input.json --finetune pretrained.tf2
```

The pre-trained model is a `.tf2` training checkpoint directory (or its
checkpoint prefix). A frozen `.savedmodeltf` export cannot be fine-tuned,
because it does not carry the structured variable metadata required to restore
the model. The same command-line options as the legacy TensorFlow backend apply:
`--task` (aliases: `--head`, `--model-branch`) selects a branch in a multi-task pre-trained model, and
`--use-pretrain-script` copies the descriptor/fitting parameters from the
pre-trained model.

## PyTorch-Exportable Implementation {{ pytorch_icon }}

The PyTorch-Exportable backend implements fine-tuning with `--finetune`, and a
pre-trained model can be either a `.pt` training checkpoint or a frozen `.pte`
/ `.pt2` model:

```bash
dp --pt-expt train input.json --finetune pretrained.pt
dp --pt-expt train input.json --finetune frozen_model.pte
```

Both single-task and multi-task fine-tuning are supported; multi-task
fine-tuning uses the `finetune_head` field in each {ref}`model_dict <model/model_dict>` branch. Distributed fine-tuning works under
[`torchrun`](parallel-training.md#pytorch-exportable-implementation) like
regular PyTorch-Exportable training. `--use-pretrain-script` requires the
pre-trained model to embed full model parameters: a `.pte` file frozen with
older code that lacks `model_def_script` must be re-frozen before it can be
used with that option.

### Continuing a single-task model in a multi-task fine-tuning

Set `model.task` in the input of a single-task model to name its task. When
that model is the pretrained model of a multi-task fine-tuning, the branch of
`model_dict` whose key is that name continues it, and every other branch can
start from it by setting `finetune_head` to the name. The new model does not
need a branch with that name. Without `model.task` the task is named
`Default`.

### New tasks of an MoE model

A branch whose key is no pretrained task and that sets no `finetune_head`, or
sets it to `RANDOM`, is a new task. In an
[MoE model](../model/dpa4.md#mixture-of-experts-moe), a new task starts from
the weights shared by the pretrained tasks, with no weights of a task of its
own yet. An MoE fitting network (`fitting_net.moe`) is shared by the tasks, so
the new task takes it from the pretrained model; a fitting network without MoE
is initialized anew, as for any new branch.

The elements with weights of their own are those of the pretrained model, so
`moe.element` of the fine-tuned model names the same elements in the same
order.

### Adding MoE to a model trained without it

A model trained without MoE, or a model merged from an MoE model, has no
weights of a task or of an element. Writing a `moe` section in the input of a
fine-tuning or an initialization adds them, and every one of them starts at
zero, so the training begins at the model it started from:

```json
{
  "model": {
    "preset": "dpa4.5-mini-v20261111",
    "type_map": [
      "O",
      "H"
    ],
    "descriptor": {
      "moe": {}
    },
    "fitting_net": {
      "moe": {}
    }
  }
}
```

The same holds for a model that already has MoE: adding `element` or more
experts gives the new weights the same zero start. Wherever both models have a
weight of the same name, the expert count and the elements have to agree,
since MoE adds weights to a model and never removes them.

`--init-model` takes a checkpoint without MoE as the start of an MoE model,
which keeps the function of the checkpoint at the first step. `--finetune`
does the same and adjusts the output bias to the new data. With
`--use-pretrain-script`, a `moe` section written in the input is kept when the
pretrained model has none; a pretrained model that has MoE keeps its own.
