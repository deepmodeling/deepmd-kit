# The temperature undulates violently during the early stages of MD

If you use Kokkos, first compare the two pair styles on the same snapshot
just before or at the temperature spike, if one is available. If they agree and the temperature still spikes,
or if you use only the ordinary pair style, compare the first suspect
configuration with reference data. Model deviation can help you choose
configurations to check.

For the comparison, use a full-neighborhood model frozen to `.pt2` on CUDA and run on one MPI rank.
Models with a bounded neighborhood require the ordinary `deepmd` pair style.
For periodic systems with a [long-range module](../model/long-range.md),
the Kokkos style requires the [CUDA long-range operator](../model/long-range.md#cuda-deployment).

Set `atom_modify map yes` before `read_restart` or `read_data`. Start both runs from the same restart,
or use the same initial data, cell and velocities if no restart was written.
Keep the model, units, type mapping and neighbor settings identical.

In separate directories, use the same LAMMPS executable:

```sh
lmp -in in.host -log log.host
lmp -k on g 1 -sf kk -in in.kk -log log.kk
```

Set `pair_style deepmd` in `in.host` and `pair_style deepmd/kk` in `in.kk`,
followed by the same `pair_coeff` command after reading the snapshot. Remove
any `suffix kk` command. Verify the pair styles in both logs and record the
model inference device separately.

```lammps
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz
thermo_modify format float %.17g flush yes
run 0
write_dump all custom forces.dump id type x y z fx fy fz modify sort id format float %.17g
```

Compare the potential energy, pressure components and forces by atom ID.
Agreement at `run 0` checks only the starting snapshot. If the failure
appears at the first neighbor rebuild, launch both runs afresh from that
snapshot with the original timestep, integrator and neighbor settings.
For a short replay, replace `run 0` and `write_dump` with the following
commands. Set the step count to include the rebuild.

```lammps
thermo 1
dump check all custom 1 replay.dump id x y z fx fy fz
dump_modify check sort id format float %.17g
run 10
```

Compare the energy and pressure at each step and match forces by atom ID
in the two dumps. Check where the trajectories first diverge.
