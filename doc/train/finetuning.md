# Fine-tune a pretrained model

Start from a v4 or supported v3 `pt-expt` source checkpoint (`.pt`). Use its saved model definition, statistics and weights directly for [prediction](/skills/deepmd-predict/references/model-artifacts.md) or fine-tuning. Only a full v4 training checkpoint can restore the original optimization.

| Goal                                                        | Option                                                                                 | Input                                              |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Continue the original run, including its optimizer and step | [`--restart`](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples) | Full training checkpoint (`.pt`)                   |
| Start a new run with the same model weights                 | `--init-model`                                                                         | Compatible `.pt` weights, including EMA weights    |
| Transfer weights to another dataset or task                 | `--finetune`                                                                           | A `.pt` file with its model definition and weights |

Use one option per run. Initialization and fine-tuning start with a fresh optimizer, schedule and sampling sequence.

For `--init-model` or `--finetune`, start in a separate run directory. Check that the [checkpoint paths](/skills/deepmd-train/references/restart.md#keep-the-right-files) chosen by `save_ckpt` and `save_dir`, including numbered files, the latest link and the `checkpoint` pointer, cannot replace the source weights. Keep logs and the resolved input separate as well. Use `--restart` to continue writing the original run's checkpoints.

## Single-task fine-tuning

First [train the water example](training.md). Run the following commands from `water/`.

```bash
mkdir finetune &&
cp -R quickstart datasets finetune/ &&
cd finetune &&
dp train quickstart/dpa4c.json --finetune ../model.ckpt-2.pt
```

The log should report the energy bias adjustment and start at batch 1. Check for `finetune/model.ckpt-2.pt` under the original water directory. Reusing two training frames demonstrates weight transfer only.

For a target dataset, set the system paths relative to the target directory. Supply the target `type_map` and verify each element name. A transferred energy head adjusts its per-element output biases using prediction errors on the target data.

The descriptor and fitting network must support the requested element mapping. DPA4, DPA4.5 and DPA4C descriptors can reorder the source elements or select a subset. They cannot add elements missing from the source `type_map`. Check the resolved model in `out.json`.

- To inherit the pretrained descriptor and fitting settings, add `--use-pretrain-script`. An inherited fitting also carries its `long_range` settings. The target supplies the data, loss and training schedule.
- To train a fresh conventional fitting network on the transferred descriptor, add `--task RANDOM`. Configure the target fitting network in the input. Its energy bias is estimated from target labels.
- To keep the original bias with a matching architecture, use `--init-model ../model.ckpt-2.pt` in place of `--finetune ../model.ckpt-2.pt`. With `--init-model`, the optional `--use-pretrain-script` takes the model definition from the checkpoint.

For a [pair table](../model/interactions/pairtab.md), supply the table for the target potential and check its element order. To change `default_fparam`, the polarizability fitting's `scale` or explicit [fixed grid bounds](../model/interactions/long-range.md#periodic-systems), specify the target architecture and omit `--use-pretrain-script`. A fixed grid with no explicit bounds can inherit the source bounds. Check the largest target cells for truncation.

For a descriptor with `add_chg_spin_ebd`, check `default_chg_spin` in `out.json`. A target value takes precedence over the pretrained default. Omitting this field in a DPA4.5 preset selects `[0, 1]`. Set it to `null` to inherit the source default when available.

## Fine-tuning from a multi-task pre-trained model

For a single target, list the available heads, then select one with `--task`. A task name or its recorded alias selects the corresponding source weights. Without a selection, a multi-task source supplies its first descriptor and initializes a fresh conventional fitting network.

Start at the source example root after [training the two water tasks](multi-task-training.md). Copy the offline example to a fresh `water/` directory as the target. This run takes the DPA4C weights and task code from `water_2`.

```bash
dp show multitask/model.ckpt-4.pt model-branch --json
dp skills example water &&
cd water &&
dp train quickstart/dpa4c.json --finetune ../multitask/model.ckpt-4.pt --task water_2 --use-pretrain-script
```

Check the log for the selected task and the first training batch. The inherited fitting network uses `dim_case_embd` equal to 2 in `out.json`.

## Multi-task fine-tuning

For a target using `model.model_dict`, even with one named task, omit the command-line `--task` and choose a source in each `model.model_dict` entry. Keep matching entries in `loss_dict` and `training.data_dict`.

| Target branch                                                            | Initial weights and energy bias                                      |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| Exact source task name, no `finetune_head`                               | Keep the bias of shared elements unless the target adds native spin. |
| Explicit `finetune_head`, such as `"water_2"` or its alias `"Water2"`    | Transfer the selected head and adjust its bias to this task's data.  |
| `"finetune_head": "RANDOM"` or an unmatched name without `finetune_head` | Initialize an ordinary fitting network without a source head.        |

When tasks share the entire descriptor, a fresh head uses the descriptor inherited by a retained task in that group. Without such a source, use the first source descriptor. Joining an inherited fitting network keeps its shared weights and allocates a task code and calibration for the new task. To train an independent head, give the task a separate `fitting_net` object.

For models that allow new elements, check each new element's [energy reference](../model/outputs/energy.md#isolated-atom-energy-reference). Verify each new task's code and energy bias. When assigning one-hot codes, reserve enough columns in `fitting_net.dim_case_embd` for the inherited and new codes on each shared network. The energy fitting and charge network can serve different groups of tasks.

To select a source by alias, set `finetune_head` explicitly. A single-task source offers `Default` as its name. If its input specified `model.task`, that name also identifies the source. The target can name the branch differently and select the source with `finetune_head`. Task names and aliases reserve `RANDOM` in every capitalization. If an older checkpoint uses that alias, select the source by its task name.

Choose [task probabilities](multi-task-training.md#allocate-the-training-steps) to control how often each target contributes. To keep the original optimizer and training progress, resume the complete multi-task run.

## New tasks of an MoE model

A [mixture-of-experts model](../model/representations/dpa4.md#mixture-of-experts-moe) shares some weights across tasks. A new task inherits those weights and starts without pretrained task-specific increments. With `fitting_net.moe` the fitting network is also shared and inherited. Keep the expert count, `moe.element` order, router layout and conditioning inputs of each inherited expert network. With `--use-pretrain-script`, the source network supplies its `moe` settings.

To transfer ordinary weights from an expert network, run [`dp moe-merge`](../model/representations/dpa4.md#mixture-of-experts-moe) for the intended task and state without `--elements`. If `mat_prob` is zero and the model has element weights, you must retain element weights. The merged component then has `n_experts=0` and needs a matching target layout.

A plain network can initialize a compatible model with `moe` enabled on the descriptor or fitting network. The added task, element and expert contributions start at zero.

## Initializing native spin from a spin-free checkpoint

For a [DPA4 or DPA4.5](../model/representations/dpa4.md#spin) or [DPA4C](../model/representations/dpa4c.md#native-spin) native-spin target, use a spin-free model of the same descriptor family and an identical ordered `type_map`. Set `model.spin.use_spin` for the magnetic elements.

Match the [spin representation](../model/outputs/spin.md#choose-the-spin-representation) to the reference calculations. Set `model.spin.scheme` to `"native:soc"` with spin–orbit coupling or `"native:nonsoc"` without it. These target settings also apply with `--use-pretrain-script`. In a multi-task input, check each source and target pair.

For DPA4 and DPA4.5 (`dpa4`), keep `descriptor.use_env_seed` enabled and match the source geometry settings, including the block count, activation and per-block mixing schedule. The fitting network transfers directly because its input width stays the same. Native spin always uses spatial inversion symmetry (`parity: true`). A DPA4.5 source already uses this symmetry, preserving its spin-free geometric weights at zero magnetic moments. For a DPA4 source with `parity: false`, conversion removes reflection-odd couplings from the SO(2) weights and applies the target parity constants. This can change the geometric energy.

For DPA4C (`dpa4c`), magnetic channels widen the first fitting layer's input. If that layer supports a skip connection, avoid output widths equal to either model's input width or twice that width. Check `ener` layers even when `resnet_dt` is `false`.

If the widths are incompatible, configure a fresh fitting network without `fitting_net.moe` and select `--task RANDOM` or set `finetune_head` to `"RANDOM"` for that task. With an expert fitting, `RANDOM` retains the shared weights, so the same width restrictions apply.

With `dpa4_ener` or `sezm_ener`, automatic hidden widths (omitted `neuron` or zero entries) inherit the pretrained widths. Explicit widths and layer counts must match.

Fine-tuning retains geometric statistics. DPA4C calibrates magnetic inputs from target data before adjusting each task's energy bias. Tasks sharing a descriptor use a common calibration.

## Fine-tuning a native-spin checkpoint

If the source already specifies a nonempty set of magnetic elements, keep that set unchanged. To continue the original task with its optimizer and training progress, use [`--restart`](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples).
