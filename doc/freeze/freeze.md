# Freeze a model

Use `dp freeze` to export one trained model for inference. Keep the original
`.pt` checkpoint if you need to resume training, fine-tune the model or
export it for another device.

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

For a mixture-of-experts model with an active router, [merge the experts](../model/dpa4.md#merging-an-moe-model)
for the intended scenario before freezing the merged checkpoint.

## Choose the output

- `.pt2` is a compiled model for [Python](../inference/python.md),
  [C/C++](../inference/cxx.md) and [LAMMPS](../third-party/lammps-command.md).
  Freeze on the device type used for inference. Set `DEVICE=cpu` to target
  the CPU on a machine with GPUs.
- `.pte` is an exported program for Python inference.
- With an output prefix such as `-o model`, the default filename is
  `model.pt2` for a graph and `model.pte` for a fixed-size neighbor list.

For single-rank inference, `--single-rank` (alias `--no-comm-artifact`)
omits the separate MPI communication program when the model uses one.
Leave this option off for multi-rank runs.

The freeze log includes BibTeX entries for DeePMD-kit and the methods used
by the selected model. LAMMPS reports the available references when it
loads the frozen model. Use `-nocite` to suppress LAMMPS citations.

## Choose the neighborhood

The default `--lower-kind auto` uses a graph when the model supports it.
Use `--lower-kind graph` to require all neighbors within the cutoff.
[DPA-1](../model/train-se-atten.md) and [DPA-2](../model/dpa2.md) also
accept `--lower-kind nlist` to limit the neighbor count.
DPA4/SeZM, DPA4.5 and DPA4C require a graph. Native-spin models use a
graph and virtual-atom spin models require a fixed-size list.

Graph models include per-atom virials automatically. For a fixed-size
neighbor list, include `--atomic-virial` when requesting per-atom outputs
from the native interface. Total energy, forces and the total virial do
not require this option.

```bash
dp freeze -c model.pt -o model.pt2 --atomic-virial
```

See [Compress a model](compress.md) for tabulated inference and
[Test a model](../test/test.md) to check predictions after export.
