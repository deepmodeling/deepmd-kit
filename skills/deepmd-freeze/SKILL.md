---
name: deepmd-freeze
description: Freeze a checkpoint for Python or LAMMPS, compress eligible models, select a GPU and check the execution path, precision, energies, forces and virials.
license: LGPL-3.0-or-later
---

# Freeze and verify a potential

Keep the training checkpoint (`.pt`) for future exports, training and
feature extraction. You can test it directly. For deployment, choose the
target machine and output suffix before freezing.

| Output | Use                                                   | Requirements                                                            |
| ------ | ----------------------------------------------------- | ----------------------------------------------------------------------- |
| `.pt2` | Compiled package for Python, LAMMPS or the native SDK | C++ compiler at export and compatible libraries and hardware at runtime |
| `.pte` | Exported PyTorch program for Python                   | PyTorch and the required DeePMD-kit operators                           |

For a compressed DPA4C model on a specific NVIDIA GPU, go directly to
the GPU instructions. For descriptor support and table settings, read
the compression guide.

```sh
dp skills read deepmd-freeze references/gpu.md
dp skills read deepmd-freeze references/compression.md
```

## Check the water example on CPU

Follow `dp skills read deepmd-train` through the restart. In `water/`,
use the checkpoint from step 2. Inspect the type order and precision.

```sh
export DEVICE=cpu
dp show model.ckpt-2.pt type-map descriptor fitting-net --json
```

Expect O then H and `float32` for the DPA4C descriptor and energy
network. If you already have the matching CPU `model.pt2`, reuse it.
Otherwise run the following command. Compilation can take several minutes.

```sh
dp freeze -c model.ckpt-2.pt -o model.pt2
```

Use a fresh output name for each export. The exporter replaces the
destination atomically after writing the complete file. If compilation
fails, the previous file can remain. Check the exit status before use.

```sh
dp show model.pt2 type-map
dp test -m model.pt2 -s datasets/water/tiny -n 1
```

Expect one frame, an energy RMSE near 0.29 eV per atom and a force RMSE
near 0.89 eV/Å. These errors compare predictions to training labels.
The data have no virial labels. Run the Python block in the bundled
`quickstart/README.md` under “Export and check the first frame” to compare
the checkpoint and archive directly. It checks total energy, all forces
and all nine virial components. Stop if any component fails.

## Adapt the export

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
  exporter choose the layout. Without a suffix, bounded neighborhoods
  produce `.pte` and full neighborhoods produce `.pt2`. Explicit
  `graph` keeps the neighborhood and requests the standard layout.
  The `nlist` option imposes neighbor limits where supported and can
  change predictions. DPA4, DPA4.5 and DPA4C require full neighborhoods.
- For MPI, keep the default communication settings. Use `--single-rank`
  only when a separate communication program can be omitted. Repeat
  the comparison with the intended rank count before dynamics.

Check representative frames with the same cell, species order and physical
conditions, including any per-frame charge and spin. Compare per-atom
contributions if your application uses them. The two-step water potential
only tests the workflow. For independent validation and simulator checks,
continue with the following guides.

```sh
dp skills read deepmd-python-inference
dp skills read lammps-deepmd
```
