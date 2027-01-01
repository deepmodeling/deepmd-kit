# Choose a model file

Keep the training input, the original checkpoint and its element order together.

| File   | Supported operations                                                                            |
| ------ | ----------------------------------------------------------------------------------------------- |
| `.pt`  | Predict, test, initialize, fine-tune or freeze. Restart requires a full v4 training checkpoint. |
| `.pt2` | Run the declared deployment entries in a compatible environment.                                |

## Open a training checkpoint

DeePMD-kit restores the saved definition, parameters and statistics of
a supported v3 `pt-expt` or v4 source checkpoint (`.pt`). Use the same
file directly for [prediction](/skills/deepmd-predict/references/model-artifacts.md), [testing](/skills/deepmd-predict/references/held-out-evaluation.md),
[fine-tuning](../train/finetuning.md) or [freezing](../freeze/freeze.md).
Check which training backend produced a v3 file. Other PyTorch checkpoints
can have the same suffix.

In the {doc}`water example </examples/quickstart/README>`, check the element order
before assigning integer types.

```bash
dp show model.ckpt-2.pt type-map
```

For a multi-task checkpoint, [list the task names and aliases](../model/selection/inspect.md#select-a-task)
and pass the chosen name to `dp test --task`. For example, from `examples/`
after training the two water tasks, run

```bash
dp show multitask/model.ckpt-4.pt model-branch --json
dp test -m multitask/model.ckpt-4.pt --task water_2 -s datasets/water/validation
```

To [resume an interrupted run](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples),
use the training input and a full v4 checkpoint
with the optimizer state, its parameter table and the completed step.
Reproducing the next update also depends on the
[sampling and random state](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples).

## Reproduce an earlier prediction

Compare energies, forces and virials on the same frames using the
original weights, task, atom order, cell and physical conditions.
Keep the recorded element features and statistics with the weights.
Include sparse environments and, for models with `vacuum_ref`, isolated
atoms in their reference states.

In bounded [DPA-1](../model/representations/dpa1.md#neighbor-selection),
DPA-2's `repinit` and `se_e3_tebd`, vacant neighbor slots can carry the
type of the first atom in each frame. When normalization gives a vacancy
a nonzero contribution, changing the first atom's type can change the
prediction. This affects `concat` regardless of smoothing, and `strip`
when smoothing is off.

For a bounded model, check centers with more candidates than the
neighbor limit, especially at equal distances. When selecting new
neighbors, exact distance ties use a stable order based on periodic
image and atom identity. A tie at the limit can give a different
selection from an earlier version.

For periodic long-range models, check each cell separately and in
a batch. A particle-mesh Ewald grid is chosen for each physical cell.
Results can differ from earlier runs that used the largest grid in
the batch for every frame.

For a bounded [hybrid descriptor](../model/representations/hybrid.md)
with different cutoffs, include a pair whose distance lies between the
two cutoffs. Earlier models select neighbors up to the largest cutoff.
A neighbor beyond one component's cutoff can still occupy a slot. Its
type can affect the prediction when the normalized slot contributes.
New bounded hybrids treat that slot as vacant for the shorter-range
component and save this rule with the weights. When the checkpoint omits
this rule, DeePMD-kit uses the earlier convention. Check predictions
against the original run before reusing those weights.

## Check an exported model

A deployment package has no cross-version compatibility guarantee.
[Freeze the original checkpoint](../freeze/freeze.md) for the target
environment when changing DeePMD-kit, PyTorch or the execution device.

In the [water quick start](../examples/quickstart/README.md) directory,
check the target and graph layout before comparing predictions on both frames.

```bash
dp show model.pt2 deployment
dp test -m model.ckpt-2.pt -s datasets/water/tiny
dp test -m model.pt2 -s datasets/water/tiny
```

The energy and force errors should agree within the expected numerical
precision. Use the [Python comparison](/skills/deepmd-predict/references/model-artifacts.md) to check
the full force array and virial, including outputs without labels.

If the compiled model cannot load on a different device or with a
different PyTorch runtime, [freeze the original checkpoint](../freeze/freeze.md)
for the target environment. Recheck the element order, device and
[native libraries](/skills/deepmd-simulation/references/sdk.md#model-runtime) before simulation.
