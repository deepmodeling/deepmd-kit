# Freeze a model for deployment

Use `dp freeze` to export one task from a training checkpoint. Keep the original `.pt` for [restart](../train/training-advanced.md), [fine-tuning](../train/finetuning.md) and future exports. For [Python inference](../inference/python.md) or [testing](../test/test.md) you can also load the checkpoint directly.

## Choose the output

| Output | Use it for                                                                                                                                      | Requirements                                                                |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `.pt2` | Compiled inference in Python, [C and C++](../inference/cxx.md), [Node.js](../inference/nodejs.md) or [LAMMPS](../third-party/lammps-command.md) | A C++ compiler at export time and a compatible runtime on the target device |
| `.pte` | An exported PyTorch program for Python inference                                                                                                | Python with the corresponding PyTorch and DeePMD-kit operators              |

Specify the suffix explicitly. With a bare output prefix, the default is `.pte` for a bounded neighborhood and `.pt2` for a full neighborhood. Export a compiled package on the intended device type. When changing the deployment environment, check [model compatibility](../troubleshooting/model-compatibility.md) and rebuild the package from the checkpoint as needed.

## Export the water checkpoint

After training and restarting the DPA4C Nano model in the {ref}`water example <water-example>`, run these commands in `water`. Setting `DEVICE=cpu` targets the CPU even on hosts with GPUs. If the example already produced `model.pt2`, reuse it and proceed to the checks.

```sh
export DEVICE=cpu
dp freeze -c model.ckpt-2.pt -o model.pt2
```

The command writes the compiled package and logs the model's citations. If `-c` names a directory, it reads `model.ckpt.pt` in that directory. Pass a numbered checkpoint to reproduce a specific training step.

## Check the package

```sh
dp show model.pt2 type-map
dp test -m model.pt2 -s datasets/water/tiny -n 1
```

Confirm that the model lists O before H and the test reports one frame with finite energy and force errors. Then [compare the checkpoint and package in Python](../inference/python.md#check-the-export) for the same coordinates, cell and type indices. This checks the energy, all forces and the full virial, including components without reference labels.

## Select a task

For a [multi-task checkpoint](../train/multi-task-training.md), [inspect the task names](../model/selection/inspect.md) with `dp show` and its `model-branch` attribute. Pass one name or alias to `--task` when freezing, even if a default task exists. Use a separate output file for each task. Load each export without a task argument.

In Python, `deepmd.export.checkpoint.export_checkpoint` takes the checkpoint and destination paths, accepts the task as `head`, and returns the selected task's citation keys. For a model with an active mixture-of-experts router, [merge the experts](../model/representations/dpa4.md#merging-an-moe-model) for the intended task and state before exporting.

## Choose the neighborhood

The default `--lower-kind auto` preserves the task's neighborhood and selects a layout for the target. `--lower-kind graph` requests the standard graph layout with the same neighborhood.

- A bounded neighborhood keeps the model's limits on neighbor counts, such as `sel` for [SE-A](../model/representations/se-e2-a.md). Virtual-atom spin models use bounded neighborhoods.
- A full neighborhood includes all eligible neighbors within the cutoff. [DPA4 and DPA4.5](../model/representations/dpa4.md) and [DPA4C](../model/representations/dpa4c.md) require full neighborhoods, including for native spin.
- For [DPA-1](../model/representations/dpa1.md#neighbor-selection) and [DPA-2](../model/representations/dpa2.md#neighbor-selection), `--lower-kind nlist` requests bounded neighbors. Truncation and normalization can change predictions. Test the result on representative structures.

For [Uni-Mol](../model/representations/unimol.md), supply a complete nonperiodic molecule. Frozen energy models include per-atom virials. Compare totals first, since different models can distribute the same virial differently among atoms.

## Prepare for a simulation

For simulations on multiple MPI ranks, retain the default export settings so models that communicate across ranks include their communication program. For single-rank inference, `--single-rank` omits that program. Check the [LAMMPS guide](../third-party/lammps-command.md) for restrictions on the chosen model, pair style and number of ranks.

For tabulation during export, see [Compress a model](compress.md). For all flags, see the [command reference](../cli.rst).
