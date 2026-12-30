# Model compatibility

DeePMD-kit 4 loads existing `pt_expt` checkpoints directly. Check how the
file was produced. The `.pt` suffix alone does not identify the checkpoint
format. Checkpoints from the legacy PT implementation are incompatible.
For deployment, freeze the original checkpoint with the target installation.
Compiled `.pt2` packages must record their target device.

| File   | Purpose                                                                                                                          |
| ------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `.pt`  | Evaluate, fine-tune or freeze a compatible PyTorch checkpoint. Restart training from a checkpoint containing the training state. |
| `.dp`  | Store a portable model definition and weights for the NumPy reference implementation.                                            |
| `.pte` | Run an exported PyTorch program in Python.                                                                                       |
| `.pt2` | Run a compiled AOTInductor package on a compatible target through Python or the native interfaces.                               |

Keep the original training checkpoint and input together. A portable model
or an exported program cannot replace the optimizer and sampling state
needed for a restart. For a multi-task model, select the intended task
before comparing outputs.

## Check a deployment

Test a single-task checkpoint on a known system. Freeze it for the target
environment and repeat the evaluation with identical input.

```bash
dp test -m model.pt -s system
dp freeze -c model.pt -o model.pt2
dp test -m model.pt2 -s system
```

If the compiled package fails to load after a change of device, PyTorch
version or native libraries, check the installed runtime and freeze again
from the checkpoint. Verify the element order, precision and reported
errors before running molecular dynamics.

See [freezing](../freeze/freeze.md) for export options and the
[native interface](../inference/cxx.md) for runtime dependencies.
