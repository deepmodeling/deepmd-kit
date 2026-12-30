# Train and check a water potential

Use the [standard installation](../install/easy-install.md). Start in a writable directory without a `water` subdirectory. The example ships with the package and runs offline on a CPU.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-get -->
end-before: <!-- /water-get -->
---
```

Alternatively, start from a fresh copy of `examples/` in a source checkout. Keep the directory containing `quickstart/`, `datasets/` and `deployment/` as the working directory. Training paths are relative to this root. If you have already trained the model here, [resume from step 1](training-advanced.md#resume-training) or check the saved run below.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-train -->
end-before: <!-- /water-train -->
---
```

## Check the run

The `dpa4c-nano-v20261111` {ref}`preset <model-presets>` defines a [DPA4C](../model/representations/dpa4c.md) energy model. It fits the energies and forces in `datasets/water/tiny`. The data summary should show one periodic system, 192 atoms per frame and two batches of one frame each. The type map assigns index 0 to oxygen and 1 to hydrogen.

| File                                    | What to check                                                                                                            |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `out.json`                              | The resolved input, including defaults and the type map. Keep the original `quickstart/dpa4c.json` for resuming the run. |
| `lcurve.out`                            | Rows for steps 1 and 2. The `lr` column shows the [learning rate](learning-rate.md) used at each step.                   |
| `model.ckpt-1.pt` and `model.ckpt-2.pt` | The training checkpoints. The link `model.ckpt.pt` points to the latest one.                                             |

In `lcurve.out`, `rmse_e_trn` is the root mean square error in energy per atom in eV. `rmse_f_trn` measures the error in force components in eV/Å. The combined `rmse_trn` depends on the loss weights. The example has no validation set. See [monitoring](tensorboard.md) for validation errors and checkpoint selection.

Check the element order and evaluate the checkpoint on the first training frame.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-test -->
end-before: <!-- /water-test -->
---
```

Look for `['O', 'H']` and compare the energy and force errors with the {ref}`CPU example <water-rmse>`. The learning curve measures training batches before the parameter update. The test uses the saved parameters.

This frame belongs to the training set. Two updates check the workflow only. Use independent configurations to measure accuracy before using a potential for simulation.

## Compare the other inputs

The package includes two more inputs for the same frames. Run each command from the example root. Use `-o` to give each resolved input its own filename. Keep this file distinct from the original input, model weights, logs and other outputs.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-compare -->
end-before: <!-- /water-compare -->
---
```

The explicit DPA4C input lists the descriptor and fitting network settings supplied by the preset. The `model.descriptor`, `model.fitting_net` and `model.type_map` entries in `dpa4c_explicit.out.json` and `out.json` should agree.

The [DPA4.5](../model/representations/dpa4.md) input selects `dpa4.5-nano-v20261111` and keeps the same element order. The two runs write their learning curves to `dpa4c_explicit.out` and `dpa4.5.out` and their checkpoints under `dpa4c_explicit/` and `dpa4.5/`, respectively.

## Train on your own systems

Work in a separate run directory. Copy `quickstart/dpa4c.json` to `input.json` there and change the following entries together.

1. Set `model.type_map` to the ordered list of element names. Check the mapping against each [data system](../data/system.md). DPA4C uses all neighbors within its cutoff. For a model with a bounded neighborhood, check the [neighbor counts](../model/selection/neighbors.md).
1. Set {ref}`training_data.systems <training/training_data/systems>` to your training paths. Put held-out systems in {ref}`validation_data.systems <training/validation_data/systems>`. Check the [batch sizes and sampling probabilities](training-advanced.md#choose-batches) in the startup summary.
1. Choose the [outputs and loss](../model/outputs/energy.md) for the available labels. A recorded zero is a target value. Leave unavailable labels out of the data.
1. Set `training.numb_steps` to the total number of steps, `disp_freq` to the reporting interval and `save_freq` to the checkpoint interval. Check the [input reference](train-input.rst) for the remaining fields.

Use `dp train input.json` in your run directory. To start a run from Python, pass the same input path to `train`. For example, in a fresh copy of the offline example, run

```python
from deepmd.train.workflow import train

train("quickstart/dpa4c.json")
```

See [resume training](training-advanced.md#resume-training) to repeat the second water step, [fine-tuning](finetuning.md) to adapt the weights, or [freezing](../freeze/freeze.md) to export `model.ckpt-2.pt` for deployment.
