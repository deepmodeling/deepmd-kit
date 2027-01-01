---
name: lammps-deepmd
description: Load a matching LAMMPS plugin, verify energy, forces and virial on CPU or GPU, bind MPI ranks with Kokkos, and prepare NVE, NVT or NPT dynamics.
compatibility: Requires LAMMPS with the matching DeePMD-kit pair style and a compatible .pt2 archive.
license: LGPL-3.0-or-later
metadata:
  author: OpenClaw
  repository: https://github.com/deepmodeling/deepmd-kit
  lammps_docs: https://docs.lammps.org/
---

# Check a potential in LAMMPS before running dynamics

Start with a single frame and the exact executable, model and devices for
the simulation. The water example checks the interface. Use an independently
validated potential for physical predictions.

## Select the model and LAMMPS installation

Run the worked example in `water/` with `datasets/water/tiny/` and
`deployment/lammps/`. Use the DPA4C Nano checkpoint `model.ckpt-2.pt`
from the first training run in `dp skills read deepmd-train`. For a CPU
`model.pt2`, follow `dp skills read deepmd-freeze`. For compressed DPA4C
on NVIDIA GPUs, use `dp skills read deepmd-freeze references/gpu.md`
to make `water-gpu.pt2`.

Use `command -v lmp` in the job environment to identify the executable.
Check how it obtains the pair style.

- For a built-in style, find `deepmd` under Pair styles in `lmp -h`.
- For a plugin, follow `dp skills read lammps-deepmd references/model-deployment.md`
  to load it and confirm `pair style plugin deepmd` with `plugin list`.
  That guide also covers library diagnostics and CPU MPI runs.

For the SDK and plugin prerequisites, see
`dp skills read deepmd-install references/native.md`.

## Prepare one frame for CPU or GPU

The supplied `deployment/lammps/in.lammps` evaluates the first periodic
water frame with `run 0`. Pass the pair style and archive with `-var`.
Setting `tag` writes a high-precision force dump in atom ID order. Choose
a fresh tag and use it for the log, screen output and Python check.
Save the comparison script once.

```sh
dp skills read lammps-deepmd assets/check_water.py > check_water.py
```

For GPU or Kokkos execution continue with
`dp skills read lammps-deepmd references/gpu.md`. For CPU run

```sh
export DEVICE=cpu
dp show model.pt2 type-map deployment
lmp -var style deepmd -var model model.pt2 -var tag cpu \
    -log cpu.log -in deployment/lammps/in.lammps > cpu.screen 2>&1 &&
python check_water.py model.pt2 cpu
```

Check `cpu.screen` for `Model files (1): model.pt2` and `pair deepmd`.
The archive fixes the device type. `dp show model.pt2 deployment`
reports its recorded target, graph layout, neighborhood, conditions and
communication support without loading the compiled package or needing
the target device.
The warning that atoms will not move is expected for `run 0`. Expect 192
atoms, `PotEng` near −29888.07 eV for the two-step CPU example, and types
1 and 2 mapped to O and H in `pair_coeff * * O H`.

`check_water.py` compares `cpu.log` and `cpu.dump` with `DeepPot` on the same
frame and archive. It checks the cell, IDs, types, coordinates, total energy,
all forces and six global pressure-derived virial components. It locates the
largest absolute errors by atom ID and force direction or virial component.
This single-precision example uses limits of 0.0001 eV for energy and virial
and 0.00001 eV/Å for force. Stop on a failed check and inspect the first
discrepancy. Six global pressure components cannot verify the off-diagonal
transpose of an asymmetric nine-component per-atom virial; see
`references/commands-and-workflow.md` for centroid stress checks.

## Continue to dynamics

Use `dp skills read lammps-deepmd references/commands-and-workflow.md` for
your own data, units, tensor conventions, model conditions, deviation,
spin and ensemble settings. Repeat the single-point check at the intended
MPI rank count. Then test a short trajectory before a production run.
