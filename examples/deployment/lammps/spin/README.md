# Evaluate NiO with LAMMPS

Run from `examples/` after [training a spin model](../../../properties/spin/README.md).
LAMMPS needs the SPIN package and the DeePMD pair styles. For plugin
installation, run `dp skills read deepmd-install references/lammps.md`.
For spin commands, run
`dp skills read deepmd-lammps references/commands-and-workflow.md`.
Both examples use one MPI rank on the CPU. Before running LAMMPS,
check the frozen program with `dp show FILE.pt2 deployment` for a
periodic CPU `candidates` entry.

## Native spin

Use [dpa4spin](in.native) for a 64-atom antiferromagnetic cell.

```bash
DEVICE=cpu dp freeze -c spin-native/model.ckpt-2.pt -o spin-native.pt2 &&
lmp -log spin-native/log.lammps -in deployment/lammps/spin/in.native
```

## Virtual sites

Use [deepspin](in.virtual) for the four-atom cell.

```bash
DEVICE=cpu dp freeze -c spin-virtual/model.ckpt-2.pt -o spin-virtual.pt2 &&
lmp -log spin-virtual/log.lammps -in deployment/lammps/spin/in.virtual
```

Check `nio.dump` for native spin or `spin.dump` for virtual sites. The
final three columns give the LAMMPS spin field (`fmx`, `fmy`, `fmz`) in
ps⁻¹ under `units metal`. The pair style multiplies the magnetic force
by the moment magnitude and divides by ℏ. Check that all three components
vanish on oxygen (type 2). Compare the nonzero nickel components with
the Python magnetic forces for the same cell, moments and atom IDs,
including the unit conversion above. These cells differ from the 32-atom validation
cell used by `dp test`. Use a validated potential for dynamics.
