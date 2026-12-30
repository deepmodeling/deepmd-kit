# Freeze a model

Use `dp freeze` to export one trained model for inference. Keep the original
`.pt` checkpoint if you need to resume training, fine-tune the model or
export it for another device. When upgrading to DeePMD-kit 4, regenerate
`.pt2` packages from the checkpoint on the target installation.

```bash
dp freeze -c model.pt -o model.pt2
```

Replace `model.pt` with your checkpoint path. If `-c` names a directory,
DeePMD-kit reads `model.ckpt.pt` in that directory.
For a [multi-task checkpoint](../train/multi-task-training.md), select a
branch with `--task` (also accepted as `--head` or `--model-branch`).

```bash
dp freeze -c multitask.pt --task water -o water.pt2
```

In Python, use `head` to select the same task. The function writes the
model and returns the citation keys for that task.

```python
from deepmd.export.checkpoint import export_checkpoint

citations = export_checkpoint("multitask.pt", "water.pt2", head="water")
```

For a mixture-of-experts model with an active router, [merge the experts](../model/dpa4.md#merging-an-moe-model)
for the intended scenario before freezing the merged checkpoint.

## Choose the output

- `.pt2` is a compiled model for [Python](../inference/python.md),
  [C/C++](../inference/cxx.md) and [LAMMPS](../third-party/lammps-command.md).
  Freeze on the device type used for inference. Set `DEVICE=cpu` to target
  the CPU on a machine with GPUs.
- `.pte` is an exported program for Python inference.
- With an output prefix such as `-o model`, the default filename is
  `model.pt2` for a full neighborhood and `model.pte` for a bounded neighborhood.

For single-rank inference, `--single-rank` (alias `--no-comm-artifact`)
omits the separate MPI communication program when the model uses one.
Leave this option off for multi-rank runs.

The freeze log includes BibTeX entries for DeePMD-kit and the methods used
by the selected model. LAMMPS reports the available references when it
loads the frozen model. Use `-nocite` to suppress LAMMPS citations.

## Choose the neighborhood

All models use graphs. The default `--lower-kind auto` preserves the
selected head's neighborhood and chooses the graph layout for the target
device. Use `--lower-kind graph` for the standard layout with the same
neighborhood.

- A full neighborhood includes every eligible neighbor within the cutoff.
  [DPA4](../model/dpa4.md) and [DPA4C](../model/dpa4c.md) require this
  choice, including their native-spin models.
- A bounded neighborhood limits the number of neighbors. For example,
  [SE-R](../model/train-se-e2-r.md) keeps its `sel` limits in both formats.
  Virtual-atom spin models also use bounded neighborhoods.

For [DPA-1](../model/train-se-atten.md#neighbor-selection) and
[DPA-2](../model/dpa2.md#neighbor-selection), `--lower-kind nlist` requests
a bounded graph. Changing the neighborhood can change predictions.
For [Uni-Mol](../model/unimol.md), supply a complete nonperiodic molecule.

Frozen energy models include per-atom virials for both neighborhoods.

See [Compress a model](compress.md) for tabulated inference and
[Test a model](../test/test.md) to check predictions after export.
