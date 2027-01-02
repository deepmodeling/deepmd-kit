---
name: deepmd-freeze
description: Freeze a checkpoint for Python or LAMMPS, compress eligible models, select a GPU and check the execution path, precision, energies, forces and virials.
license: LGPL-3.0-or-later
---

# Freeze and verify a potential

Keep the training checkpoint (`.pt`) for future exports, training and
feature extraction. You can test it directly. For deployment, choose the
target machine before freezing. The default output is `frozen_model.pt2`.
A bare or numbered output prefix selects `.pt2`. Use a fresh filename.
Generating a program can require a compiler. Loading it requires a
compatible runtime, device and the operators used by its entries.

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

Follow “Export and check both frames” in `quickstart/README.md`.
Skip `dp freeze` if you already have the matching CPU `model.pt2`.
Run `dp show model.pt2 type-map deployment` to confirm the element order,
target device and output fields. Use
`python quickstart/check_predictions.py --deployed model.pt2` to compare
energy, 576 force components and nine virial components on each frame.
The water data have no virial labels.

## Adapt the export

For a single-task checkpoint, run `dp freeze -c model.pt -o model.pt2`
with your filenames and the intended `DEVICE`.

- Pass a numbered checkpoint for a specific step. With a directory,
  `-c` reads its `model.ckpt.pt`. For multiple tasks inspect
  `dp show model.pt model-branch`, then select a name or alias with
  `dp freeze -c model.pt --task water_1 -o water_1.pt2`. Replace
  `water_1` with your task. Use the same task to evaluate the source.
  Open the exported file without a task selector.
- For frame or atom parameters, check the training data's column order
  and units. If the selected task lacks this information, supply one
  unit per column with `--fparam-units` or `--aparam-units`. For example,
  `--fparam-units K 1 --aparam-units eV` declares a frame temperature,
  a dimensionless frame value and a thermal energy per atom. The Python
  equivalents are `fparam_units=("K", "1")` and `aparam_units=("eV",)`
  in `deploy.freeze`. These declarations leave input values and the
  checkpoint unchanged. They must agree with any known source units.
  Omit a declaration if the units are unknown. Check `inputs` in
  `dp show model.pt2 deployment --json`. Multiple units appear in
  column order separated by commas.
- For a mixture of experts with an active router, merge the experts for
  the intended task, elements and electronic state before freezing.
  See `dp skills read deepmd-finetune references/dpa4.md`.
- Freezing preserves neighbor limits and physical cutoffs. The input
  layout determines who selects neighbors. If the host supplies
  preassigned columns, use the explicit Python `selected` export in
  `dp skills read deepmd-simulation references/sdk.md`. Check the
  declared layouts, boundary conditions and required fields against
  the client before using the program.
- Freezing preserves the source periodic summation method. Request
  `--periodic pme` to convert an explicit sum to particle-mesh Ewald
  (PME). Check mesh convergence separately from compression. See
  `dp skills read deepmd-model references/long-range.md`.
- For a distributed simulation, check the domain exchange requirements
  of each entry. Verify the export at the intended rank count before
  dynamics. A whole-frame prediction alone cannot establish support
  for partitioned input.

Check representative frames with the same cell, species order and physical
conditions, including any per-frame charge and spin. Compare per-atom
contributions if your application uses them. The two-step water potential
only tests the workflow. For independent validation and simulator checks,
continue with the following guides.

```sh
dp skills read deepmd-predict
dp skills read deepmd-lammps
```
