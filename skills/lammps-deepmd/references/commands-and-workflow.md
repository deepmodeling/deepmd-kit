# Validate the simulation

Keep shell environment settings separate from LAMMPS input variables. Use the verified executable, selected model archive and intended process count throughout the comparison. Preserve the source structure and perform checks in a fresh run directory.

## Initial configuration

Check the data-file title, box, tilt factors, atom and species counts, masses and [element mapping](model-deployment.md). Confirm that `pair_style` points to the intended `.pt2` file and that all required frame or atomic input values are supplied.

Set `run 0` in the adapted script. Inspect the full exit status and log, confirm the model loads and check the reported potential energy, forces and atom count. Reject non-finite outputs and mismatches in the element order or box. Verify against a representative reference configuration.

## Short trajectories

If suitable for the system, run a short NVE segment to identify excessive drift or unstable contacts. Then run a bounded segment with the requested ensemble. Check temperature, pressure, volume, energy and controlled variables against the initial conditions and ensemble. Inspect warnings and lost atoms even if the command exited successfully.

Choose reporting and dump frequencies short enough to observe the test. When continuing a saved trajectory, preserve its existing velocities and integration state. Keep trial trajectories separate from production results.

## Production

Before the requested production run, verify the step count, output paths, restart policy and available resources. Record the model identity, executable or container, MPI layout, launch command and exit status. Preserve the LAMMPS log, trajectory and restart files. Report the actual last completed step.
