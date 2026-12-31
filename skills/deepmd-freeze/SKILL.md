---
name: deepmd-freeze
description: Freeze a checkpoint for Python or LAMMPS, compress eligible models, select a GPU and check the execution path, precision, energies, forces and virials.
license: LGPL-3.0-or-later
---

# Freeze and verify a potential

Keep the training checkpoint (`.pt`) for future exports, training and
feature extraction. You can test it directly. For deployment, choose the
target machine before freezing. The default output is `frozen_model.pt2`.
A bare or numbered output prefix selects `.pt2`. Use an explicit `.pte`
suffix for an exported PyTorch program.

| Output | Use                                                   | Requirements                                                            |
| ------ | ----------------------------------------------------- | ----------------------------------------------------------------------- |
| `.pt2` | Compiled package for Python, LAMMPS or the native SDK | C++ compiler at export and compatible libraries and hardware at runtime |
| `.pte` | Exported PyTorch program for Python                   | PyTorch and the required DeePMD-kit operators                           |

For compressed DPA4C on a specific NVIDIA GPU, go directly to
`dp skills read deepmd-freeze references/gpu.md`. To check descriptor
support or table settings, read
`dp skills read deepmd-freeze references/compression.md`.

## Check the water example on CPU

In `water/`, use `datasets/water/tiny/` and the DPA4C Nano checkpoint
`model.ckpt-2.pt`. If either is missing, follow the first training run
in `dp skills read deepmd-train`. Inspect the type order and precision.

```sh
export DEVICE=cpu
dp show model.ckpt-2.pt type-map descriptor fitting-net --json
```

Expect O then H and `float32` for the DPA4C descriptor and energy
network. Reuse an export only if the checkpoint and target match.
Otherwise choose a fresh filename. Check that the command succeeded
before testing the file. A failed export can leave an older file in place.

Follow “Export and check the first frame” in `quickstart/README.md`.

1. Skip `dp freeze` if you have the matching CPU `model.pt2`. Compare the
   one-frame `dp test` errors with the table under “Check the checkpoint”.
   These are errors against training labels. Water has no virial labels.
1. Run both Python blocks in one session. They compare the checkpoint
   and the reloaded archive on the same frame, including total energy,
   every force and all nine virial components. Stop if a check fails.

## Adapt the export

For a single-task checkpoint, run `dp freeze -c model.pt -o model.pt2`
with your filenames and the intended `DEVICE`.

- Pass a numbered checkpoint for a specific step. With a directory,
  `-c` reads its `model.ckpt.pt`. For multiple tasks inspect
  `dp show model.pt model-branch`, then select a name or alias with
  `dp freeze -c model.pt --task water_1 -o water_1.pt2`. Replace
  `water_1` with your task. Use the same task to evaluate the source.
  Open the exported file without a task selector.
- For a mixture of experts with an active router, merge the experts for
  the intended task, elements and electronic state before freezing.
  See `dp skills read deepmd-finetune references/dpa4.md`.
- Keep `--lower-kind auto` to preserve the neighborhood and let the
  exporter choose the layout. Explicit `graph` keeps the neighborhood
  and requests the standard layout.
  The `nlist` option imposes neighbor limits where supported and can
  change predictions. DPA4, DPA4.5 and DPA4C require full neighborhoods.
- Freezing a periodic latent-charge model selects particle-mesh Ewald
  (PME) even without compression. If training used a direct reciprocal
  sum, check mesh convergence with the same frames. See
  `dp skills read deepmd-interactions references/long-range.md`.
- Keep the defaults for multi-rank MPI. Use `--single-rank` only for a
  package that will run on one rank. Verify the export at the intended
  rank count before dynamics.

Check representative frames with the same cell, species order and physical
conditions, including any per-frame charge and spin. Compare per-atom
contributions if your application uses them. The two-step water potential
only tests the workflow. For independent validation and simulator checks,
continue with the following guides.

```sh
dp skills read deepmd-python-inference
dp skills read lammps-deepmd
```
