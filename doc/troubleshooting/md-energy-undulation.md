# The temperature undulates violently during the early stages of MD

This is probably because your structure is too far from the equilibrium configuration.

To make sure the potential model is truly accurate, we recommend checking model deviation.

If the temperature rises just before a Kokkos neighbor-list error, save a
restart before the first temperature spike. Replay the same restart on one
MPI rank with the same model, units, type mapping, and neighbor settings.
Run once with `pair_style deepmd` and once with `pair_style deepmd/kk`
and the Kokkos package enabled. Set the pair style and coefficients after
reading the restart. In each run, inspect the starting snapshot before
taking another integration step:

```lammps
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz
run 0
write_dump all custom forces.dump id type x y z fx fy fz modify sort id format float %.16g
```

Use separate output directories and compare energies, pressure components,
and forces by atom ID. If the two paths disagree on this snapshot, retain
the restart and both logs for a backend comparison. If they agree, continue
both runs briefly with the original timestep, velocities and integrator.
Check when forces or temperatures first grow and validate those configurations
against reference data. Agreement between the two backends checks numerical
consistency; reference data are needed to assess the potential's accuracy.
