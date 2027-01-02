# Train and check a water potential

With the [standard installation](/skills/deepmd-install/SKILL.md), follow
the {doc}`water example </examples/quickstart/README>` through the two CPU updates.
Keep `water/` as the working directory. The same relative paths work
from a fresh copy of `examples/` in the source checkout.

## Check the run

The `dpa4c-nano-v20261111` {ref}`preset <model-presets>` defines a [DPA4C](../model/representations/dpa4c.md) energy model. It fits the energies and forces in `datasets/water/tiny`. The data summary should show one periodic system, 192 atoms per frame and two batches of one frame each. The type map assigns index 0 to oxygen and 1 to hydrogen.

| File                                    | What to check                                                                                                            |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `out.json`                              | The resolved input, including defaults and the type map. Keep the original `quickstart/dpa4c.json` for resuming the run. |
| `lcurve.out`                            | Rows for steps 1 and 2. The `lr` column shows the [learning rate](learning-rate.md) used at each step.                   |
| `model.ckpt-1.pt` and `model.ckpt-2.pt` | The training checkpoints. The link `model.ckpt.pt` points to the latest one.                                             |

In `lcurve.out`, `rmse_e_trn` is the root mean square error in energy per atom in eV. `rmse_f_trn` measures the error in force components in eV/Å. The combined `rmse_trn` depends on the loss weights. The example has no validation set. See [monitoring](monitoring.md) for validation errors and checkpoint selection.

Check for type order O, H and [test the checkpoint](/skills/deepmd-predict/references/held-out-evaluation.md)
on both training frames. The learning curve measures each batch before
the update. The independent test reads weights saved after step 2.
The two values can differ even with identical data and precision.

## Compare the other inputs

In the {doc}`water example </examples/quickstart/README>`, run the Nano preset and
explicit input for [DPA4C](../model/representations/dpa4c.md) and
[DPA4.5](../model/representations/dpa4.md) in separate copies.
Each run creates `out.json`, `lcurve.out` and two numbered checkpoints.
Within each family, compare the resolved `model.type_map`,
`model.descriptor` and `model.fitting_net`. Compare the two learning
curves at equal steps and check both frames using the same device and
precision.

## Train on your own systems

Work in a separate run directory. Copy `quickstart/dpa4c.json` to `input.json` there and change the following entries together.

1. Set `model.type_map` to the ordered list of element names. Check the mapping against each [data system](../data/system.md). DPA4C uses all neighbors within its cutoff. For a model with a bounded neighborhood, check the [neighbor counts](../model/selection/neighbors.md).
1. Set {ref}`training_data.systems <training/training_data/systems>` to your training paths. Put held-out systems in {ref}`validation_data.systems <training/validation_data/systems>`. Check the [batch sizes and sampling probabilities](sampling.md#choose-batches) in the startup summary.
1. Choose the [outputs and loss](../model/outputs/energy.md) for the available labels. A recorded zero is a target value. Leave unavailable labels out of the data.
1. Set `training.numb_steps` to the total number of steps, `disp_freq` to the reporting interval and `save_freq` to the checkpoint interval. Check the [input reference](train-input.rst) for the remaining fields.

Use `dp train input.json` in your run directory or start training there from Python with the same input.

```python
from deepmd import train

result = train.run("input.json", output="out.json")
print(result.batches_consumed, result.updates_applied)
```

See [resume training](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples) to repeat the second water step, [fine-tuning](finetuning.md) to adapt the weights, or [freezing](../freeze/freeze.md) to export `model.ckpt-2.pt` for deployment.
