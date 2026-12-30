# Run molecular dynamics with LAMMPS

Start with a single-point calculation. Once the potential energy and forces
agree with [Python inference](../inference/python.md), enable time
integration. Use the same [frozen `.pt2` model](../freeze/freeze.md) on
the device type it was compiled for.

## Load the pair style

For a [source-built plugin](../install/install-lammps.md#install-lammps-plugin-mode)
with LAMMPS 24 Mar 2022 or later, set `plugin_root` to the plugin
installation prefix and enable automatic loading in the same shell.

```bash
export LAMMPS_PLUGIN_PATH="$plugin_root/lib/deepmd_lmp"
```

For earlier versions or explicit loading, put
`plugin load /absolute/path/to/libdeepmd_lmp.so` at the start of the
LAMMPS input. A built-in installation needs neither step.
If LAMMPS reports an unknown pair style, check the selected executable and
plugin location before changing the model.

## Check one water frame

Run from the `water` directory of the {doc}`quick start <../getting-started/quick_start>`.
The frozen DPA4C Nano model `model.pt2` stays in this directory. The
system and simulation input are in `deployment/lammps/`.

```{literalinclude} ../../examples/deployment/lammps/in.lammps
---
language: lammps
---
```

```bash
lmp -in deployment/lammps/in.lammps
```

`run 0` evaluates the first frame of `datasets/water/tiny/set.000` without moving any
atoms. A warning about the absence of a time integration fix is expected.
Step 0 should report 192 atoms. Compare `PotEng` with the total energy
in eV from Python. The quick start CPU example gives about −29888.07 eV.
To check forces, append this line after `run 0` and run again.

```lammps
write_dump all custom forces.dump id type fx fy fz modify sort id format float %.15g
```

The first row of atomic data corresponds to Python atom 0. Its force
should be close to (0.0979, −0.0727, −0.0145) eV/Å. Compare the remaining
vectors in atom-ID order. Single-precision evaluation can change the last
digits. For larger differences, check the model, element assignments and
periodic images.

### Units

Use [LAMMPS units](https://docs.lammps.org/units.html) consistently for
the system, time step and output. The `deepmd` pair style converts between
physical unit systems. Reduced `lj` units are unsupported.

| Style   | Length | Energy   | Force        | Time | Pressure |
| ------- | ------ | -------- | ------------ | ---- | -------- |
| `metal` | Å      | eV       | eV/Å         | ps   | bar      |
| `real`  | Å      | kcal/mol | kcal/(mol Å) | fs   | atm      |
| `si`    | m      | J        | N            | s    | Pa       |

The water input has zero initial velocities and only the learned potential.
Its pressure tensor comes entirely from the configurational virial. In
`metal` units, multiply each pressure component in bar by `Volume` in Å³
and divide by $1.6021765\times 10^6$ to recover that virial component in eV.
For a moving system, use `compute p all pressure NULL virial` to exclude
kinetic pressure. ASE stress uses the opposite sign to pressure.

### Advance the system

Append these lines after the single-point check for two steps of
microcanonical dynamics at a time step of 0.5 fs.

```lammps
velocity all create 300.0 23456789 mom yes dist gaussian
fix move all nve
timestep 0.0005
thermo_style custom step temp pe etotal
thermo_modify format float %.15g
thermo 1
run 2
```

Check the initial temperature and the change in `TotEng` over steps 0–2.
The quick start tests the interface. Use a potential validated for the
intended thermodynamic conditions before interpreting a trajectory.

## pair_style `deepmd`

Use `deepmd` for an energy model without per-atom magnetic moments
{cite:p}`Zhang_PhysRevLett_2018_v120_p143001,Zhang_BookChap_NIPS_2018_v31_p4436`.
List the model files first, followed by any options. Give one element name
for each LAMMPS atom type in increasing type order.

```lammps
pair_style deepmd model.pt2
pair_coeff * * O H
```

For the water type map `["O", "H"]`, this maps LAMMPS types 1 and 2 to
model indices 0 and 1. If the data file numbers hydrogen first, write
`pair_coeff * * H O`. Masses do not determine the mapping. Omitting names
maps type $i$ to model index $i-1$. In a hybrid pair style, use `NULL`
for types handled exclusively by another potential.

A model with a long-range term requires either three periodic axes or
none, matching the model's boundary conditions. For a nonperiodic ensemble
containing such a model, use a long-range term in every member.

### Supply frame and atom parameters

Choose a single source for each required input. Supply values in the
order, dimensions and physical units used in training. For example, a
potential trained on an instantaneous temperature in K can read it from
a LAMMPS compute.

```lammps
compute bath all temp
pair_style deepmd temperature.pt2 fparam_from_compute bath
pair_coeff * * O H
```

| Option                            | Input supplied to the model                                                    |
| --------------------------------- | ------------------------------------------------------------------------------ |
| `fparam values...`                | A fixed vector for the whole system                                            |
| `aparam values...`                | The same fixed vector for every atom                                           |
| `fparam_from_compute ID`          | A global scalar or vector from a compute                                       |
| `aparam_from_compute ID`          | A per-atom vector or array from a compute                                      |
| `fparam_from_fix ID [index]`      | A global fix scalar, or a vector with a one-based starting index               |
| `aparam_from_fix ID`              | One row per atom from a fix, for host `dpa4spin` only                          |
| `ttm ID`                          | Electronic temperature from a replicated `fix ttm` grid in a TTM-enabled build |
| `charge_spin charge multiplicity` | Total charge and spin multiplicity, for example `0 1` for a neutral singlet    |

`ttm` supplies a scalar per atom from its grid cell. For models with only
a scalar frame parameter, it supplies the mean over nonzero grid cells.
`charge_spin` applies to the entire frame and every model in the ensemble.
Supply it once for a charge-conditioned model, or omit it to use the
model's stored default when available. Per-atom moments are separate.

During `minimize`, coordinate trials can share a timestep. Use constant
parameters for known values. Compute-backed parameters are unsupported
during minimization. Fix values must be available at force evaluation,
and per-atom fixes must provide them every step. A fix that updates at
the end of a step supplies its last stored value.

### Monitor model deviation

List several independently trained models to quantify disagreement
{cite:p}`Zhang_PhysRevMater_2019_v3_p23804,Zeng_EnergyFuels_2021_v35_p762`.
The first model alone drives the dynamics. Each selected element must
have the same model type index in every member.

```lammps
pair_style deepmd m0.pt2 m1.pt2 m2.pt2 out_file devi.out out_freq 10 atomic
pair_coeff * * O H
```

Read `devi.out` at multiples of 10 steps. The defaults are
`out_file model_devi.out` and `out_freq 100`. Set `out_freq 0` to disable
reporting. The columns after `step` give the following statistics.

| Suffix      | Quantity and reduction                                                                                                                                                               |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `v`         | For each of nine components of the global virial divided by atom count, take the standard deviation across models. Report the maximum, minimum and root mean square over components. |
| `f` or `fr` | For each atom, take the root mean square distance of the predicted force vectors from their ensemble mean. Report the maximum, minimum and arithmetic mean over atoms.               |
| `fm`        | For spin models, the same statistics for magnetic forces before the LAMMPS spin scaling.                                                                                             |

`atomic` appends one spatial force deviation per atom in increasing
atom-ID order. Pair scaling in a hybrid potential does not scale the
reported deviations.

In `metal` units, `relative L` divides each force deviation by the norm
of its ensemble-mean vector plus $L$. For spin models this also applies
to magnetic forces. `relative_v L` divides each virial deviation by the
absolute mean of the corresponding component plus $L$. Use positive
levels to avoid division by zero. Supply levels in the active force
and energy units, respectively. LAMMPS applies the output unit factors
even to relative deviations. Compare thresholds in the same unit style.
The [command-line calculation](../test/model-deviation.md#relative-model-deviation)
uses one norm for the whole virial tensor, so choose its thresholds separately.

## pair_style `deepspin`

Use `atom_style spin` and `deepspin` for a [virtual-atom spin
model](../model/outputs/spin.md) {cite:p}`Yang_PhysRevB_2024_v110_p64427`.
Provide only the physical atoms in the data file. The
{download}`virtual-site input <../../examples/deployment/lammps/spin/in.virtual>` reads
a {download}`four-atom NiO cell <../../examples/datasets/nio/virtual.data>`.
From the source tree's `examples/` directory, freeze
`spin-virtual/model.ckpt-2.pt` as `spin-virtual.pt2`. Run the following
command and check `spin.dump` for all four atoms.

```bash
lmp -log spin-virtual/log.lammps -in deployment/lammps/spin/in.virtual
```

The input assigns the potential to Ni and O.

```lammps
pair_style deepspin spin-virtual.pt2
pair_coeff * * Ni O
```

The pair style accepts the constant and compute-backed parameters,
`ttm`, `charge_spin` and model deviation options above. After increasing
moment magnitudes, use `run ... pre yes` so the neighbor cutoff covers
the larger virtual displacements.

## pair_style `dpa4spin`

Use `dpa4spin` for native magnetic moments in [DPA4](../model/representations/dpa4.md)
and [DPA4C](../model/representations/dpa4c.md). Set `units metal` and `atom_style spin`.
Enable the atom map before reading the system on a single MPI rank. The
{download}`native-spin input <../../examples/deployment/lammps/spin/in.native>` uses
a {download}`64-atom NiO cell <../../examples/datasets/nio/native.data>`.
From `examples/`, freeze `spin-native/model.ckpt-2.pt` as `spin-native.pt2`.
Run the following command and check that the last three columns of
`nio.dump` vanish for oxygen (type 2).

```bash
lmp -log spin-native/log.lammps -in deployment/lammps/spin/in.native
```

The input sets the units, atom style and element mapping together.

```lammps
units metal
atom_style spin
atom_modify map yes
read_data datasets/nio/native.data
pair_style dpa4spin spin-native.pt2
pair_coeff * * Ni O
```

Host `dpa4spin` accepts the frame and atom parameters from constants,
computes and fixes. Both `dpa4spin` and `dpa4spin/kk` accept `charge_spin`
and the model deviation options.

For both spin model families, LAMMPS stores the magnetic
force $-\partial E/\partial\mathbf{S}$ multiplied by
$|\mathbf{S}|/\hbar$, where $\mathbf{S}$ is the moment vector in μB.
This field has units of inverse time (ps⁻¹ in `metal`). Use the
SPIN package's `fix nve/tspin` to evolve both direction and magnitude when
available. A lattice-only integrator leaves moments fixed. Avoid using
`fix nve/spin` for these pair styles because it recomputes the spin field
from pair styles with names beginning with `spin`.

## Run on multiple ranks or CUDA devices

For MPI, keep the communication program when [freezing](../freeze/freeze.md)
and use `comm_style brick`. Each rank uses at most one GPU. Start with
the default Newton and neighbor-list settings. Check forces as well as
energy against one rank before changing the decomposition.
See [parallel job settings](../troubleshooting/howtoset_num_nodes.md)
for rank and thread placement.

For a [Kokkos-enabled installation](../install/install-lammps.md), select
a CUDA model and set `atom_modify map yes` before `read_data`. Run an
eligible input on one GPU with

```bash
lmp -k on g 1 -sf kk -in deployment/lammps/in.lammps
```

- `deepmd/kk` requires full neighborhoods. For the water input, freeze
  the potential on CUDA first. Use `deepmd` for bounded neighborhoods.
  Ensemble members must agree on cutoff, graph format,
  edge-vector precision and the presence of long-range interactions.
  Periodic long-range models require a compact canonical graph.
- `dpa4spin/kk` requires LAMMPS 4 Jul 2026 or later and a compact
  canonical graph for every model. Use single-precision DPA4 or compressed
  DPA4C, without frame or atom parameters. All cutoffs must agree.

## compute `deepmd/fparam/dedn`

For a single `deepmd` model with one scalar frame parameter, estimate the
energy derivative at the value of a variable, compute or fix. The host
pair style evaluates the energy twice at $x+\delta$ and $x-\delta$ and
returns the difference divided by $2\delta$.

```lammps
variable x equal 1.2
compute deriv all deepmd/fparam/dedn v_x 1.0e-4
thermo_style custom step pe c_deriv
```

Replace `v_x` with `c_ID` or `f_ID` for a global scalar, or use a one-based
vector index such as `f_ID[2]`. The last argument is a positive
perturbation in frame-parameter units. It defaults to `1.0e-6`.
Check convergence against another perturbation before using the result.

## compute `deeptensor/atom`

Use a frozen [dipole or polarizability model](../model/outputs/tensor.md)
without spin, frame parameters or atom parameters. This compute does not
change forces. It always maps LAMMPS type $i$ to model index $i-1$,
independent of `pair_coeff`. Number oxygen first for `["O", "H"]`.

For the {download}`water dipole input <../../examples/properties/tensors/dipole.json>`,
freeze `dipole/model.ckpt-2.pt` as `dipole.pt2`. Its training data are
nonperiodic. Set `boundary f f f` before reading a matching configuration
in `metal` units, with a box enclosing all the atoms. For a single point,
use the model's 4 Å cutoff.

```lammps
pair_style zero 4.0
pair_coeff * *
compute dipole all deeptensor/atom dipole.pt2
dump moments all custom 1 water.dump id type c_dipole[1] c_dipole[2] c_dipole[3]
dump_modify moments sort id format float %.15g
run 0
```

Check `water.dump` for a dipole on each oxygen and zeros on hydrogens.
Dipoles have three columns `x y z`. Polarizabilities have nine in the order
`xx xy xz yx yy yz zx zy zz`. Rows outside the compute group or excluded by
the model are zero. Atoms outside the group still contribute as neighbors.
The compute scales every component by the length of one Å in the active
units, which is 1 for `metal` and `real` or $10^{-10}$ for `si`. For a
polarizability trained in Å³, undo this factor before converting the volume.

During dynamics, keep the pair style that supplies the forces. Use
`comm_style brick` and a `bin` or `nsq` neighbor list. If necessary, set
`comm_modify cutoff` to cover the tensor cutoff plus skin. For
type-dependent pair cutoffs, use LAMMPS 4 Feb 2025 or later, or the
29 Aug 2024 stable series from Update 2. Avoid neighbor exclusions, group
restrictions and zero `special_bonds` weights that remove required neighbors.

Message-passing tensor models require one rank with an atom map.
For a full neighborhood they also require a system without ghost atoms.

## Compute per-atom stress and heat flux

Use the nine-component [centroid stress](https://docs.lammps.org/compute_stress_atom.html).
The pair styles reject six-component `stress/atom` requests. The `virial`
keyword excludes kinetic stress.

```lammps
compute stress all centroid/stress/atom NULL virial
compute ke all ke/atom
compute pe all pe/atom
compute flux all heat/flux ke pe stress
thermo_style custom step temp pe etotal c_flux[1] c_flux[2] c_flux[3]
```

`c_stress` has components `xx yy zz xy xz yz yx zx zy`, in pressure times
volume units, with the opposite sign to the atomic virial.
[`compute heat/flux`](https://docs.lammps.org/compute_heat_flux.html)
returns the three components of the total energy current followed by its
three convective components. Divide by the sampled volume to obtain a flux
density. For heat transport with a local energy decomposition,
cite {cite:p}`Tisi_PhysRevB_2021_v104_p224202`.

## Combine interactions

### Add reciprocal-space electrostatics

Only add a reciprocal-space term if the training targets exclude it.
For a model that already includes the direct-space term, supply charges in
the system and use the matching splitting parameter in inverse distance
units. For example, with the KSPACE package and a splitting parameter of
0.45 Å⁻¹ in `metal` units, use

```lammps
pair_style deepmd short.pt2
pair_coeff * * O H
kspace_style pppm 1.0e-5
kspace_modify gewald 0.45
```

### D3 dispersion

For a potential trained on PBE0 without dispersion, the LAMMPS
[`dispersion/d3` style](https://docs.lammps.org/pair_dispersion_d3.html)
can add D3 during simulation. Choose damping and cutoffs that match the
target reference method. This example requires LAMMPS 4 Feb 2025 or later
with the EXTRA-PAIR package.

```lammps
pair_style hybrid/overlay deepmd water.pt2 dispersion/d3 original pbe0 30.0 20.0
pair_coeff * * deepmd O H
pair_coeff * * dispersion/d3 O H
```
