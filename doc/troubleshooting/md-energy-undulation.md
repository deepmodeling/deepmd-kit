# Diagnose temperature spikes and diverging trajectories

Start from the last saved configuration before the first unexpected
change. Keep the cell, atom IDs, positions, velocities, model, units,
type mapping and neighbor settings fixed. Use separate directories for
each comparison.

## Compare a single configuration

Run a [LAMMPS input](../third-party/lammps-command.md) with the following
commands after reading the configuration and defining the pair style.

```lammps
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz
thermo_modify format float %.17g flush yes
run 0
write_dump all custom forces.dump id type x y z fx fy fz modify sort id format float %.17g
```

Compare the potential energy, pressure components and forces by atom ID.
Confirm the same velocity field when comparing pressure. A discrepancy
at step zero points to model loading, geometry, type mapping or a
difference in the force evaluation. Repeat with a single MPI rank and
one CPU thread to isolate parallel effects.

For a CUDA model supported by both `deepmd` and `deepmd/kk`, compare
the two styles using one MPI rank, the same executable and the same
`.pt2` package. Set `atom_modify map yes` before reading the system.
Verify the style in each log. Use the ordinary `deepmd` style with the
CPU model from the [water quick start](../getting-started/quick_start.rst).

## Find the first step that differs

If the step-zero forces agree, replay a short interval with the original
integrator, timestep and neighbor settings. Include the first neighbor
rebuild. Replace the step-zero test with the following commands.

```lammps
thermo_style custom step temp pe nbuild
thermo 1
dump check all custom 1 replay.dump id x y z vx vy vz fx fy fz
dump_modify check sort id format float %.17g
run 10
```

Extend the run until `nbuild` increases. Compare velocities and forces
by step and atom ID just before and after the rebuild. If the same spike
appears in both runs, check the timestep and the
[accuracy of the model](precision.md) on the first suspect configurations.
Large errors on short contacts can indicate that the training set lacks
those environments.

Small rounding differences can grow over many steps even with identical
random seeds. Once the initial state and forces agree, compare
equilibrated averages and their statistical uncertainties. For a
constant-temperature run, start with temperature and potential energy
per atom. Remove the per-step dump before production runs.
