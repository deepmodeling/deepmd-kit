# Choose a compatible model file

Check the program that wrote the file and the state it saved. Keep the
training input, the original checkpoint and its element order together.

| File   | What you can do with it                                                                                                     |
| ------ | --------------------------------------------------------------------------------------------------------------------------- |
| `.pt`  | Evaluate, fine-tune or freeze a training checkpoint. A complete training state also allows restart.                         |
| `.dp`  | Read a portable model definition and weights with the [NumPy reference](../install/install-from-source.md#numpy-reference). |
| `.pte` | Evaluate an exported PyTorch program in Python.                                                                             |
| `.pt2` | Evaluate a compiled model on a compatible device in Python, the native SDK or a simulator.                                  |

## Open a training checkpoint

DeePMD-kit 4 accepts checkpoints produced by `pt_expt` directly. A file
from another implementation may use the same `.pt` suffix and store a
different model. In the {ref}`water example <water-example>`, check the
element order in the training checkpoint.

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

To resume training, use a checkpoint containing the optimizer and
training state. Portable weights and frozen programs alone cannot restore
a training run. An export that includes model records can support
fine-tuning when the required weights are present.

For bounded DPA-1 (`dpa1`, `se_atten`, `se_atten_v2`) and `se_e3_tebd`
descriptors, empty and excluded neighbor slots use a dedicated fixed
padding representation (a zero type embedding in `concat` mode and the
padding row in `strip` mode) instead of borrowing atom 0's type. This
preserves atom-permutation invariance. When reloading an earlier
`pt_expt` checkpoint for these descriptors (or a hybrid containing one),
predictions on structures with empty or excluded neighbor slots and
isolated-atom (`vacuum_ref`) references—where every slot is empty—can
differ from the earlier implementation. Recheck energies, forces,
virials and isolated-atom references on representative frames before
reusing an older checkpoint.

## Check an exported model

For a `.pt2` package from before DeePMD-kit 4, [freeze the original
`pt_expt` checkpoint](../freeze/freeze.md) with DeePMD-kit 4 on the
target device type. This also applies when the device and PyTorch
version are unchanged.

In the [water quick start](../getting-started/quick_start.rst) directory,
compare the original checkpoint and the frozen model on the same frame.

```bash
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
