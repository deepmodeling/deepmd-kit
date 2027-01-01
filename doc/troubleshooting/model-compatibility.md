# Choose a model file

Keep the training input, the original checkpoint and its element order together.

| File   | What you can do with it                                                                                                     |
| ------ | --------------------------------------------------------------------------------------------------------------------------- |
| `.pt`  | Evaluate, fine-tune or freeze a training checkpoint. A complete training state also allows restart.                         |
| `.dp`  | Read a portable model definition and weights with the [NumPy reference](../install/install-from-source.md#numpy-reference). |
| `.pte` | Evaluate an exported PyTorch program in Python.                                                                             |
| `.pt2` | Evaluate a compiled model on a compatible device in Python, the native SDK or a simulator.                                  |

## Open a training checkpoint

A DeePMD-kit PyTorch checkpoint (`.pt`) stores the model definition
and weights. For a supported model, use an existing checkpoint directly
for [prediction](../inference/python.md) or
[fine-tuning](../train/finetuning.md) with `dp train input.json --finetune model.pt`.
In the {ref}`water example <water-example>`, check the element order
before assigning integer types.

```bash
dp show model.ckpt-2.pt type-map
```

For a multi-task checkpoint, [list the task names and aliases](../model/selection/inspect.md#select-a-task)
and pass the chosen name to `dp test --task`. For example, from `examples/`
after training the two water tasks, run

```bash
dp show multitask/model.ckpt-4.pt model-branch --json
dp test -m multitask/model.ckpt-4.pt --task water_2 -s datasets/water/validation -n 1
```

To [resume an interrupted run](../train/training-advanced.md#resume-training),
use the same version of DeePMD-kit, the training input and a full checkpoint
with the optimizer state, its parameter table and the completed step.
Reproducing the next update also depends on the
[sampling and random state](../train/training-advanced.md#continue-the-sampling-sequence).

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

For a bounded model with `pair_exclude_types`, check a center whose
neighbor count reaches the selection limit. The default Python search
selects the closest images first, then masks excluded pairs. The native
SDK ranks the remaining candidates after excluding physical pairs.
A virtual spin site retains its rank when masked. These rules can select
different atoms at the limit. Compare a Python prediction with a
Python reference and an SDK prediction with an SDK reference.

For a bounded [hybrid descriptor](../model/representations/hybrid.md)
with different cutoffs, include a pair whose distance lies between the
two cutoffs. Earlier models select neighbors up to the largest cutoff.
A neighbor beyond one component's cutoff can still occupy a slot. Its
type can affect the prediction when the normalized slot contributes.
New bounded hybrids treat that slot as vacant for the shorter-range
component and save this rule with the weights. When the checkpoint omits
this rule, DeePMD-kit uses the earlier convention. Check predictions
against the original run before reusing those weights.

For a portable `.dp` or YAML model, keep the saved neighborhood settings
with the weights. If the file does not specify a neighborhood, models
that support a neighbor limit use the stored capacities. Models that
require all eligible neighbors, such as DPA4 and DPA4C, retain them all.
The same selection applies when loading the record as a dictionary.
Portable DPA4 and DPA4C records with an active legacy bridging window
require retraining. Removing the window changes the learned potential.

## Check an exported model

For a `.pt2` package from before DeePMD-kit 4, [freeze the original
checkpoint](../freeze/freeze.md) with DeePMD-kit 4 on the
target device type. This also applies when the device and PyTorch
version are unchanged.

In the [water quick start](../getting-started/quick_start.rst) directory,
check the target and graph layout before comparing predictions on the same frame.

```bash
dp show model.pt2 deployment
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
dp test -m model.pt2 -s datasets/water/tiny -n 1
```

The energy and force errors should agree within the expected numerical
precision. Use the [Python comparison](../inference/python.md) to check
the full force array and virial, including outputs without labels.

If the compiled model cannot load on a different device or with a
different PyTorch runtime, [freeze the original checkpoint](../freeze/freeze.md)
for the target environment. Recheck the element order, device and
[native libraries](../inference/cxx.md#model-runtime) before simulation.
