# Freeze a model for deployment

Use `dp freeze` to export one task from a training checkpoint. Keep the original `.pt` for [restart](/skills/deepmd-train/references/restart.md), [fine-tuning](../train/finetuning.md) and future exports. For [Python inference](/skills/deepmd-predict/references/model-artifacts.md) or [testing](/skills/deepmd-predict/references/held-out-evaluation.md) you can also load the checkpoint directly.

## Choose the output

Use `.pt2` for inference in Python, [C and C++](../inference/cxx.md)
or [LAMMPS](../third-party/lammps-command.md). Prepare the program for
the intended device and supply the matching runtime. When changing
the deployment environment, check
[model compatibility](../troubleshooting/model-compatibility.md) and
rebuild the package from the checkpoint as needed.

Freezing preserves the summation method used by a periodic
[latent-charge model](../model/interactions/long-range.md).
If you explicitly switch to particle-mesh Ewald (PME), check mesh
convergence on representative frames. Evaluate the effect of
[compression](/skills/deepmd-freeze/references/compression.md) separately.

## Export the water checkpoint

Run in `water/` after training the DPA4C Nano model in the {doc}`water example </examples/quickstart/README>`. Run `export DEVICE=cpu` if you opened a fresh shell. If the example already produced `model.pt2`, reuse it and proceed to the checks.

```bash
dp freeze -c model.ckpt-2.pt -o model.pt2 &&
dp test -m model.pt2 -s datasets/water/tiny
```

The first command writes the compiled package and logs the model's citations. If `-c` names a directory, it reads `model.ckpt.pt` in that directory. Pass a numbered checkpoint to reproduce a specific training step.

## Check the package

Run `dp show model.pt2 type-map deployment` to confirm that O precedes H and the target device is `cpu`. The [deployment report](../model/selection/inspect.md) reads the archive without running the model.

Check the reported energy and force errors on both training frames.
To verify the export, use the [Python comparison](/skills/deepmd-predict/references/model-artifacts.md#check-the-export)
on the same two frames. It includes all nine predicted virial components
per frame, even though the example has no virial labels.

Check the entry's output names before requesting per-atom virials.
Compare total virials first. Models can distribute the same total
differently among atoms.

## Select a task

For a [multi-task checkpoint](../train/multi-task-training.md), [inspect the task names](../model/selection/inspect.md) with `dp show` and its `model-branch` attribute. Pass one name or alias to `--task` when freezing, even if a default task exists. Use a separate output file for each task. Load each export without a task argument.

For a model with an active mixture-of-experts router, [merge the experts](../model/representations/dpa4.md#merging-an-moe-model) for the intended task and state before exporting.

## Choose the neighborhood

Freezing preserves the trained neighborhood. A bounded model keeps
its limits on neighbor counts, such as `sel` for
[SE-A](../model/representations/se-e2-a.md). [DPA4 and DPA4.5](../model/representations/dpa4.md)
and [DPA4C](../model/representations/dpa4c.md) use all eligible
neighbors within the cutoff. A [Uni-Mol](../model/representations/unimol.md)
task needs a complete nonperiodic molecule.

## Prepare for a simulation

Check the device, boundary conditions, inputs and outputs of each
entry with `dp show model.pt2 deployment --json`. Use `padded` for
internal search. For a host that already assigns
physical neighbor columns, explicitly freeze a `selected` entry with
Python and retain empty columns. See the [SDK example](/skills/deepmd-simulation/references/sdk.md#freeze-and-call-selected-rows-from-python)
for the matching load and session calls. LAMMPS uses `candidates` or
`domain`. A client using external candidates must provide every
neighbor required by the model, including periodic
images. A multi-rank calculation also needs support for the actual
domain exchanges. Check the [LAMMPS guide](../third-party/lammps-command.md)
and test a static structure at the intended rank count.

For tabulation during export, see [Compress a model](/skills/deepmd-freeze/references/compression.md).
For all flags, see the [command reference](../cli.rst).
