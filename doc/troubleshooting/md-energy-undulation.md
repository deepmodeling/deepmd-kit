# The temperature undulates violently during the early stages of MD

This is probably because your structure is too far from the equilibrium configuration.

To make sure the potential model is truly accurate, we recommend checking model deviation.

If the temperature spikes or the first step fails, compare the ordinary and
Kokkos pair styles on one MPI rank. Start both runs from the same restart,
or use the same initial data, cell and velocities if no restart was written.
Keep the model, units, type mapping and neighbor settings identical.

In separate directories, use the same LAMMPS executable:

```sh
lmp -in in.host -log log.host
lmp -k on g 1 -in in.kk -log log.kk
```

Set `pair_style deepmd` in `in.host` and `pair_style deepmd/kk` in `in.kk`,
followed by the same `pair_coeff` command after reading the snapshot. Remove
any `suffix kk` command. Verify the pair styles in both logs and record the
model inference device separately.

```lammps
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz
run 0
write_dump all custom forces.dump id type x y z fx fy fz modify sort id format float %.16g
```

Compare the potential energy, pressure components and forces by atom ID.
Agreement at `run 0` checks only the starting snapshot. If the failure
appears at a neighbor rebuild, replay through that step with the original
timestep, integrator and neighbor settings and compare both logs. Check the
first suspect configuration against reference data to assess model accuracy.
