# Fine-tune a pretrained model

Fine-tuning transfers learned weights to a new training run. For an energy model, it adjusts the output bias to the target data. Choose [`--restart`](training-advanced.md#resume-training) to resume the optimizer and step count of an interrupted run.

## Single-task fine-tuning

Supply a `.pt` checkpoint or a frozen `.pte` or `.pt2` model with compatible weights. Choose one of the following commands, depending on your input file.

```bash
dp train input.json --finetune pretrained.pt
dp train input.json --finetune frozen_model.pte
```

Keep the descriptor and fitting network compatible with the pretrained model. To reuse its recorded model definition, pass `--use-pretrain-script`. This option requires a model containing the full `model_def_script`. If the frozen file lacks this metadata, use the original checkpoint.

```bash
dp train input.json --finetune pretrained.pt --use-pretrain-script
```

With or without `--use-pretrain-script`, a descriptor with `add_chg_spin_ebd`
uses the `default_chg_spin` set in input.json; an unset one takes the value of
the pretrained model.

To initialize a new fitting network while reusing the descriptor, pass `--task RANDOM`.

```bash
dp train input.json --finetune pretrained.pt --task RANDOM
```

## Fine-tuning from a multi-task pre-trained model

List the available branches, then choose the source task with `--task`. Replace `PRE_DATA1` with a name from the model.

```bash
dp show multitask_pretrained.pt model-branch
dp train input.json --finetune multitask_pretrained.pt --task PRE_DATA1
```

## Initializing native spin from a spin-free checkpoint

For a native-spin target, start from a spin-free [DPA4 or DPA4.5
model](../model/dpa4.md#spin) or [DPA4C model](../model/dpa4c.md#native-spin).
The source and target must use the same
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

## Multi-task fine-tuning

Prepare a [multi-task input](multi-task-training.md). For each target branch, set `finetune_head` to the name of the pretrained task supplying its weights. A branch with the same name as a source task can omit `finetune_head`. Use `"RANDOM"` for a new task.

For example, to train on two original tasks and a downstream task, keep `PRE_DATA1` and `PRE_DATA2` in `model.model_dict`, `loss_dict` and `training.data_dict`. Add `DOWNSTREAM_DATA` to each dictionary and set `"finetune_head": "PRE_DATA1"` in its model definition to start with the first task's weights. Control the sampling weights with `training.model_prob`.

```bash
dp train multi_input.json --finetune multitask_pretrained.pt
```

For distributed fine-tuning, launch the same command with [`torchrun`](parallel-training.md).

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
