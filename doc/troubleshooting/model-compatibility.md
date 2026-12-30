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
different model. For a multi-task checkpoint, inspect the task names
and choose the intended task before comparing predictions.

```bash
dp show model.ckpt-2.pt --json
```

To resume training, use a checkpoint containing the optimizer and
training state. Portable weights and frozen programs alone cannot restore
a training run. An export that includes model records can support
fine-tuning when the required weights are present.

## Check an exported model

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
