# Deploy a DeePMD-kit model in LAMMPS

## Export the selected model

Use a compiled `.pt2` archive built for the target device and compatible PyTorch and DeePMD-kit libraries. When upgrading to DeePMD-kit 4, freeze the original checkpoint again with the target installation. Inspect the checkpoint and select one task. For a single-head energy model, start with the following commands.

```bash
dp show model.pt descriptor fitting-net type-map
dp freeze -c model.pt -o model.pt2
dp test -m model.pt2 -s test_system -n 30
```

For a multi-task checkpoint, list branches with `dp show model.pt model-branch` and add `--task NAME` to the freeze command. Keep the default communication settings for distributed simulations. Verify the archive with the intended MPI rank count and a realistic partition of the actual system.

Choose the [DPA4 inference settings](../../deepmd-python-inference/references/dpa4-freeze-policy.md) before export. For a compatible DPA4C model, [compression](../../deepmd-train/models/dpa4c.md) is optional. The `.pt2` suffix alone does not indicate compression.

## Select the pair style

Use `pair_style deepmd` for an ordinary energy model. This example assumes O and H are types 1 and 2 in `data.system`.

```lammps
units metal
atom_style atomic
atom_modify map yes
read_data data.system
pair_style deepmd model.pt2
pair_coeff * * O H
```

For virtual-spin models use `deepspin`. For native-spin DPA4 or DPA4C, use `units metal`, `atom_style spin` and `pair_style dpa4spin` with the required magnetic moments. Check the spin integration method separately.

The `deepmd/kk` pair style requires CUDA Kokkos and a CUDA archive with a full neighborhood. Use the ordinary `deepmd` pair style for bounded neighborhoods. For `dpa4spin/kk`, check the LAMMPS version, canonical graph layout and model restrictions in the matching pair-style documentation.

## Atom-type mapping

Use element names to connect the dataset, model and LAMMPS type orders. Inspect the model with `dp show model.pt type-map`. Decode zero-based `type.raw` indices using the dataset's `type_map.raw`. When the map is absent, verify the original index convention before conversion.

Assign compact, one-based LAMMPS types and use the same order for masses, `pair_coeff` and dump labels. The example assigns type 1 to O and type 2 to H.

```lammps
mass            1 15.999
mass            2 1.008
pair_coeff      * * O H
dump            1 all custom 100 traj.lammpstrj id type element x y z
dump_modify     1 element O H sort id
```

The `sort id` setting keeps a stable per-frame order. Verify that each selected element exists in the model and each local type has a mass. Use implicit `pair_coeff * *` only if the model and LAMMPS orders match.

## LAMMPS data and box checks

The first line of a LAMMPS data file is a title skipped by `read_data`. Put header counts after it. Set `atom_modify map yes` before reading the system. For a restricted triclinic box, preserve the tilt factors `xy = b_x`, `xz = c_x` and `yz = c_y`. Compare the atom count, species counts and box volume to the source structure.

## Verify the archive

Follow the [staged validation procedure](commands-and-workflow.md). Compare the same geometry in Python and in LAMMPS, preserving atom IDs, element mapping, units and periodic boundaries. Check total energy and forces before integrating. Repeat the check on a different target when the hardware, software stack or process layout changes.
