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

- For the worked example, use `dp skills read deepmd-train` to get the
  offline `water/` directory and checkpoint. Run the commands below inside
  `water/`. For a CPU `model.pt2`, follow `dp skills read deepmd-freeze`.
  For compressed DPA4C on NVIDIA GPUs, use
  `dp skills read deepmd-freeze references/gpu.md` to make `water-gpu.pt2`.
- Use the LAMMPS executable matched to the plugin or a build with the pair
  style included. See `dp skills read deepmd-install references/native.md`
  for installation and
  `dp skills read lammps-deepmd references/model-deployment.md` for loading,
  library diagnostics and CPU MPI runs. For a plugin, run the following in
  the job environment and confirm `pair style plugin deepmd`.

```sh
command -v lmp
lmp -h
printf 'plugin list\n' | lmp -log none
```

## Prepare one frame for CPU or GPU

The supplied `run 0` input reads the first periodic water frame. Make a
copy with selectable pair style and archive, then add a force dump. Keep
the single quotes so LAMMPS expands the variables supplied by `-var`.
Use fresh output names for each run.

```sh
sed 's|^pair_style .*|pair_style ${style} ${model}|' deployment/lammps/in.lammps > in.check
echo 'write_dump all custom ${tag}.dump id type x y z fx fy fz modify sort id format float %.17g' >> in.check
dp skills read lammps-deepmd assets/check_water.py > check_water.py
```

For GPU or Kokkos execution continue with
`dp skills read lammps-deepmd references/gpu.md`. For CPU run

```sh
export DEVICE=cpu
dp show model.pt2 type-map
lmp -var style deepmd -var model model.pt2 -var tag cpu -log cpu.log -in in.check > cpu.screen 2>&1 &&
python check_water.py model.pt2 cpu
```

Check `cpu.screen` for `load model from: model.pt2 to cpu` and `pair deepmd`.
The warning that atoms will not move is expected for `run 0`. Expect 192
atoms, `PotEng` near −29888.07 eV for the two-step CPU example, and types
1 and 2 mapped to O and H in `pair_coeff * * O H`.

`check_water.py` compares `cpu.log` and `cpu.dump` with `DeepPot` on the same
frame and archive. It checks the cell, IDs, types, coordinates, total energy,
all forces and six pressure-derived virial components. It reports the largest
absolute errors and zero-based component indices. The single-precision
example uses limits of 0.0001 eV for energy and virial and 0.00001 eV/Å
for force. Stop on a failed check and inspect the first discrepancy.

## Continue to dynamics

Use `dp skills read lammps-deepmd references/commands-and-workflow.md` for
your own data, units, tensor conventions, model conditions, deviation,
spin and ensemble settings. Repeat the single-point check at the intended
MPI rank count. Then test a short trajectory before a production run.
