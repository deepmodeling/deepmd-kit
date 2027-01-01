# Evaluate NiO with LAMMPS

Run from `examples/` after [training a spin model](../../../properties/spin/README.md).
LAMMPS needs the SPIN package and the DeePMD pair styles. For plugin
installation, run `dp skills read deepmd-install references/native.md`.
For spin commands, run
`dp skills read lammps-deepmd references/commands-and-workflow.md`.
Freeze the chosen model for the device running LAMMPS. Both examples
use one MPI rank.

## Native spin

Use [dpa4spin](in.native) for a 64-atom antiferromagnetic cell.

```bash
dp freeze -c spin-native/model.ckpt-2.pt -o spin-native.pt2 --single-rank &&
lmp -log spin-native/log.lammps -in deployment/lammps/spin/in.native
```

## Virtual sites

Use [deepspin](in.virtual) for the four-atom cell.

```bash
dp freeze -c spin-virtual/model.ckpt-2.pt -o spin-virtual.pt2 --single-rank &&
lmp -log spin-virtual/log.lammps -in deployment/lammps/spin/in.virtual
```

Check `nio.dump` for native spin or `spin.dump` for virtual sites. The
final three columns give the LAMMPS spin field (`fmx`, `fmy`, `fmz`) in
ps⁻¹ under `units metal`. The pair style multiplies the magnetic force
by the moment magnitude and divides by ℏ. Check that all three components
vanish on oxygen (type 2). These cells differ from the 32-atom validation
cell used by `dp test`. Use a validated potential for dynamics.
