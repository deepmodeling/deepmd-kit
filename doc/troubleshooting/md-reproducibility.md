# Why do LAMMPS trajectories diverge with the same seed?

Keep the velocity seed, atom IDs and velocity group fixed when reproducing initial velocities. A change in the order of floating-point operations can introduce tiny differences in the forces. These differences can grow over many time steps, even on the same machine. Higher precision can reduce rounding errors but cannot guarantee identical trajectories.

To find the first difference, start two short runs in separate directories from the same positions, velocities and simulation cell. Use the same frozen model, executable, device, MPI rank count and thread settings. Add these commands before the run:

```lammps
dump check all custom 1 check.dump id x y z vx vy vz fx fy fz
dump_modify check sort id format float %.17g
```

Compare the dumps by time step and atom ID. If the initial forces differ, check the type mapping, units and neighbor settings. Repeat with one MPI rank and one thread to isolate differences caused by parallel execution.

If the runs agree initially and diverge later, compare equilibrated averages and their statistical uncertainties. For an NVT simulation, start with temperature and potential energy per atom. Remove the diagnostic dump before a long run.
