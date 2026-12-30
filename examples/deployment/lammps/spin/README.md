# Evaluate NiO with LAMMPS

Run from `examples/` after [training a spin model](../../../properties/spin/README.md).
Use a [LAMMPS installation](../../../../doc/third-party/lammps-command.md)
with SPIN and the DeePMD pair styles. Freeze the chosen model for the
device running LAMMPS. Both examples use one MPI rank.

## Native spin

Use [dpa4spin](in.native) for a 64-atom antiferromagnetic cell.

```bash
dp freeze -c spin-native/model.ckpt-2.pt -o spin-native.pt2 --single-rank
lmp -log spin-native/log.lammps -in deployment/lammps/spin/in.native
```

## Virtual sites

Use [deepspin](in.virtual) for the four-atom cell.

```bash
dp freeze -c spin-virtual/model.ckpt-2.pt -o spin-virtual.pt2 --single-rank
lmp -log spin-virtual/log.lammps -in deployment/lammps/spin/in.virtual
```

Check `nio.dump` for native spin or `spin.dump` for virtual sites. The
final three columns follow the LAMMPS SPIN convention. The pair style
multiplies the magnetic force by the moment magnitude divided by ℏ.
These columns vanish on oxygen (type 2). The two-step checkpoints are
for this interface check only. Use a validated potential for dynamics.
