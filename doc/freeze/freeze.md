# Freeze a model for deployment

Use `dp freeze` to export one task from a training checkpoint. Keep the original `.pt` for [restart](../train/training-advanced.md), [fine-tuning](../train/finetuning.md) and future exports. For [Python inference](../inference/python.md) or [testing](../test/test.md) you can also load the checkpoint directly.

## Choose the output

| Output | Use it for                                                                                                                                      | Requirements                                                                |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `.pt2` | Compiled inference in Python, [C and C++](../inference/cxx.md), [Node.js](../inference/nodejs.md) or [LAMMPS](../third-party/lammps-command.md) | A C++ compiler at export time and a compatible runtime on the target device |
| `.pte` | An exported PyTorch program for Python inference                                                                                                | Python with the corresponding PyTorch and DeePMD-kit operators              |

`dp freeze` writes `frozen_model.pt2` by default. It appends `.pt2` to a bare or numbered prefix such as `water.001`. Use the explicit `.pte` suffix to export a PyTorch program for Python. Compile a `.pt2` package on the intended device type. When changing the deployment environment, check [model compatibility](../troubleshooting/model-compatibility.md) and rebuild the package from the checkpoint as needed.

Freezing a periodic [latent-charge model](../model/interactions/long-range.md) selects particle-mesh Ewald (PME) even without compression. If training used a direct reciprocal sum, check mesh convergence on representative frames.

For [multi-block DPA4C compression](../model/representations/dpa4c.md#check-whether-the-model-can-be-compressed) on NVIDIA GPUs, use `.pt2` and keep `--lower-kind auto`. An explicit `--lower-kind graph` prevents selection of the required compact layout.

## Export the water checkpoint

Run in `water/` after training the DPA4C Nano model in the {ref}`water example <water-example>`. Run `export DEVICE=cpu` if you opened a fresh shell. If the example already produced `model.pt2`, reuse it and proceed to the checks.

```{include} ../../examples/quickstart/README.md
---
start-after: <!-- water-freeze -->
end-before: <!-- /water-freeze -->
---
```

The first command writes the compiled package and logs the model's citations. If `-c` names a directory, it reads `model.ckpt.pt` in that directory. Pass a numbered checkpoint to reproduce a specific training step.

## Check the package

Run `dp show model.pt2 type-map deployment` to confirm that O precedes H and the target device is `cpu`. The [deployment report](../model/selection/inspect.md) reads the archive without running the model.

Check the single frame from `dp test` against the {ref}`CPU reference errors <water-rmse>`. From `water/`, run the checkpoint prediction and [export check](../inference/python.md#check-the-export) in the same Python session to compare the total energy, all forces and the nine virial components.

`dp freeze` includes per-atom virials for energy models. Compare total virials first. Models can distribute the same total differently among atoms.

## Select a task

For a [multi-task checkpoint](../train/multi-task-training.md), [inspect the task names](../model/selection/inspect.md) with `dp show` and its `model-branch` attribute. Pass one name or alias to `--task` when freezing, even if a default task exists. Use a separate output file for each task. Load each export without a task argument.

For a model with an active mixture-of-experts router, [merge the experts](../model/representations/dpa4.md#merging-an-moe-model) for the intended task and state before exporting.

## Choose the neighborhood

The default `--lower-kind auto` preserves the task's neighborhood and selects a layout for the target. `--lower-kind graph` requests the standard graph layout with the same neighborhood.

- A bounded neighborhood keeps the model's limits on neighbor counts, such as `sel` for [SE-A](../model/representations/se-e2-a.md). Virtual-atom spin models use bounded neighborhoods.
- A full neighborhood includes all eligible neighbors within the cutoff. [DPA4 and DPA4.5](../model/representations/dpa4.md) and [DPA4C](../model/representations/dpa4c.md) require full neighborhoods, including for native spin.
- For [DPA-1](../model/representations/dpa1.md#neighbor-selection) and [DPA-2](../model/representations/dpa2.md#neighbor-selection), `--lower-kind nlist` requests bounded neighbors. Truncation and normalization can change predictions. Test the result on representative structures.

For [Uni-Mol](../model/representations/unimol.md), supply a complete nonperiodic molecule.

## Prepare for a simulation

For simulations on multiple MPI ranks, retain the default export settings so models that communicate across ranks include their communication program. For single-rank inference, `--single-rank` omits that program. Check the [LAMMPS guide](../third-party/lammps-command.md) for restrictions on the chosen model, pair style and number of ranks.

For tabulation during export, see [Compress a model](compress.md). For all flags, see the [command reference](../cli.rst).
