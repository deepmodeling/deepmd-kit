---
name: lammps-deepmd
description: Prepare or run LAMMPS molecular dynamics using a compiled DeePMD-kit model. Verify the pair style, atom mapping and target runtime, and configure NVE, NVT or NPT.
compatibility: Requires LAMMPS with the matching DeePMD-kit runtime and a compatible .pt2 model.
license: LGPL-3.0-or-later
metadata:
  author: OpenClaw
  version: '1.1'
  repository: https://github.com/deepmodeling/deepmd-kit
  lammps_docs: https://docs.lammps.org/
---

# Run LAMMPS with DeePMD-kit

Identify the executable or container, structure, model, type mapping and requested ensemble. Check the target temperature, pressure if applicable, timestep, duration and whether the initial state contains velocities. Use [model deployment](references/model-deployment.md) to prepare the archive and verify the element mapping.

Inspect the selected LAMMPS executable with `-h` for built-in styles. For a plugin, check `plugin list` after loading it. Confirm the specific pair style, accelerator and MPI setup with a real model. A model that loads with one process can still fail with domain decomposition.

## Prepare an input

The [NVT example](assets/input.nvt.lammps) starts a periodic Si/O system from `data.system` and loads `model.pt2`. Retrieve the template offline with the following command.

```bash
dp skills read lammps-deepmd assets/input.nvt.lammps
```

Copy it to a fresh run directory and adapt the inputs. The values illustrate the syntax. Choose the timestep and damping constants for the physical system and validate them before a long trajectory.

- `variable` defines the step count, output intervals, temperature in kelvin and thermostat damping in picoseconds. LAMMPS expands these variables inside the input script.
- `units metal` sets distances in Å, time in ps, energy in eV and pressure in bar. `boundary p p p` makes all three directions periodic. `atom_style atomic` suits atoms without explicit molecular topology.
- `atom_modify map yes` creates an atom-ID map before `read_data` reads the box, types and coordinates. `neighbor 1.0 bin` selects binned lists with a 1 Å skin.
- `mass` assigns each type's mass. Here type 1 is Si and type 2 is O. `pair_style deepmd` loads the archive and `pair_coeff * * Si O` maps the local types to elements in that order.
- `thermo_style` selects step, temperature, potential, kinetic and total energies, pressure, volume, lengths and tilt factors. `thermo` sets the reporting interval. `dump` writes atom IDs, types, elements and coordinates. `dump_modify` assigns the element labels and sorts by atom ID.
- `velocity all create` initializes a fresh trajectory with a fixed seed. Preserve the stored velocities when continuing a run. `fix ... nvt` integrates with a Nosé–Hoover thermostat.
- `timestep 0.0005` sets a 0.5 fs step. `run` advances the system for the specified number of steps. Begin with `run 0` for the [initial checks](references/commands-and-workflow.md).

## Select the ensemble

For NVE, replace the NVT fix with the microcanonical integrator. Check total-energy drift over a short trajectory.

```lammps
fix 1 all nve
```

For isotropic NPT in a bulk periodic cell, replace the NVT fix with an NPT fix. Here `PRESS` is in bar and `TAU_P` is the barostat damping time in ps.

```lammps
variable PRESS equal 1.0
variable TAU_P equal 1.0
fix 1 all npt temp ${TEMP} ${TEMP} ${TAU_T} iso ${PRESS} ${PRESS} ${TAU_P}
```

Keep a slab's vacuum direction fixed unless the scientific setup explicitly calls for changing it. Use only one time integrator for a given group.

## Execute and report

Use the verified command for the target allocation. For example, with a local `lmp` executable and an adapted input, run the following command.

```bash
lmp -in input.lammps
```

Inspect the complete log and process exit status. Report the runtime, model identity, input files, completed steps, thermodynamic checks, trajectory and any warnings. Keep template preparation separate from executing a production run.
