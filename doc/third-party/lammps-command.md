# Run molecular dynamics with LAMMPS

Start with a single-point calculation. Once the potential energy and forces
agree with [Python inference](/skills/deepmd-predict/references/model-artifacts.md), enable time
integration. Use the same [frozen `.pt2` model](../freeze/freeze.md) on
the device type it was compiled for.

## Load the pair style

In each job, [load the pair styles](/skills/deepmd-install/references/lammps.md#load-the-pair-styles)
for your installation. If LAMMPS reports an unknown pair style, check
the selected executable and plugin location before changing the model.

## Check one water frame

Run from the `water` directory of the {doc}`quick start <../examples/quickstart/README>`.
The frozen DPA4C Nano model `model.pt2` stays in this directory. The
system and simulation input are in `deployment/lammps/water/`.

```{literalinclude} ../../examples/deployment/lammps/water/in.lammps
---
language: lammps
---
```

```bash
lmp -var style deepmd -var model model.pt2 -var tag cpu -log cpu.log -in deployment/lammps/water/in.lammps &&
python -m deployment.lammps.water.check model.pt2 cpu
```

`run 0` evaluates the first frame of `datasets/water/tiny/set.000` at zero
velocity without moving any atoms. After changing `pair_style` or
`pair_coeff`, issue `run 0` before extracting compute results to refresh
values cached for this timestep. A warning about the absence of a time
integration fix is expected. Step 0 in `cpu.log` should report 192 atoms
and `PotEng` in eV matching the
[Python prediction](/skills/deepmd-predict/references/model-artifacts.md#predict-one-periodic-frame).
Setting `tag` writes `cpu.dump` sorted by atom ID, with the final three
columns giving forces in eV/Å.

Run the packaged comparison script to check the cell, atom IDs,
types, coordinates, total energy, all 576 force components and the six
global pressure-derived virial components in `cpu.log` and `cpu.dump`
against the Python prediction from `model.pt2`.

```bash
python -m deployment.lammps.water.check model.pt2 cpu
```

Single-precision evaluation can change the last digits. For larger
differences, check the model, element assignments and periodic images.
`deployment/lammps/water/check.py` verifies the six global pressure components.
See
[Compute per-atom stress and heat flux](#compute-per-atom-stress-and-heat-flux)
for asymmetric nine-component per-atom virials.

### Units

Use [LAMMPS units](https://docs.lammps.org/units.html) consistently for
the system, time step and output. The `deepmd` pair style converts between
physical unit systems. Reduced `lj` units are unsupported.

| Style   | Length | Energy   | Force        | Time | Pressure |
| ------- | ------ | -------- | ------------ | ---- | -------- |
| `metal` | Å      | eV       | eV/Å         | ps   | bar      |
| `real`  | Å      | kcal/mol | kcal/(mol Å) | fs   | atm      |
| `si`    | m      | J        | N            | s    | Pa       |

Use the [pressure and virial conversion](/skills/deepmd-lammps/references/commands-and-workflow.md#compare-physical-quantities) to compare the six global pressure components with the model virial.

ASE stress uses the opposite sign to pressure.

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
`pair_coeff * * H O`. List one element per LAMMPS type, using `NULL` in
a hybrid pair style for types handled exclusively by another potential.
Masses do not determine the mapping. Without names, `deepmd` maps type
$i$ to model index $i-1$. This requires every LAMMPS type to be covered
in order by every model in the ensemble.

Use three periodic axes or none, matching the deployment entry. If one model includes a long-range term, include it in
every member for nonperiodic systems and for all `deepmd/kk` runs.

### Preserve the first atom for order-dependent checkpoints

Some bounded descriptors use the type at the first physical slot when
filling vacant neighbor slots. Inspect `dp show model.pt2 deployment --json`
for the selected entry's inputs. If an entry requires `first_atom_type`,
set `first_atom_id` to the persistent LAMMPS ID of that atom. Select it
from the original physical frame order after omitting `NULL` types.

For example, suppose the original order is carbon followed by nitrogen,
with IDs 3 and 2. A third species is handled by another potential.
Use the following mapping for the DeePMD contribution.

```lammps
pair_style deepmd model.pt2 first_atom_id 3
pair_coeff * * NULL N C
```

Keep atom IDs enabled. Exactly one rank must own atom 3 at each step.
Use its original ID even after sorting or migration. Both the host and
Kokkos styles resolve its current type and map it into model order.
Omit `first_atom_id` when no active model declares this input.

### Supply frame and atom parameters

Check the selected `candidates` or `domain` entry with
`dp show model.pt2 deployment --json`. In `inputs`, read the last
`axes` value of `fparam` or `aparam` for its width.
Choose a single source for each required input. Supply values in the
order, dimensions and physical units used in training. For example, a
potential trained on an instantaneous temperature in K can read it from
a LAMMPS compute.

```lammps
compute bath all temp
pair_style deepmd temperature.pt2 fparam_from_compute bath
pair_coeff * * O H
```

See the [parameter sources and timing rules](/skills/deepmd-lammps/references/commands-and-workflow.md#supply-extra-inputs) for per-frame and per-atom values.

The [Be frame model](../../examples/training/parameters/frame.json)
expects $k_B T_e$ in eV. For a uniform electronic temperature of 3000 K,
use `fparam 0.25852028` as in the [static Be example](../../examples/deployment/lammps/electronic_temperature/fparam.in).

Use `charge_spin charge multiplicity` to set the electronic state of the
entire frame for all ensemble members, for example `charge_spin 0 1` for
a neutral singlet. Omit this option for models with fixed tables, even
when the state matches. If omitted, each member uses its stored default.
Check that the states agree. Per-atom moments are separate.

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
reporting.

Check [model deviation output and restart behavior](/skills/deepmd-lammps/references/commands-and-workflow.md#monitor-disagreement-during-dynamics) before appending to a previous run.

The column after `step` gives `devi_v` or `relative_devi_v`.
The spatial force columns (`f` or `fr`) give the maximum, minimum and
mean over valid sites. For spin models the magnetic columns (`fm`)
give these three statistics over magnetic sites. With `atomic`, each
atom ID has a spatial force column in increasing ID order. Check the
header for units, ensemble size and normalization levels.

See the [model deviation equations](../test/model-deviation.md#relative-model-deviation)
for a numerical example and the corresponding offline calculation.

## pair_style `deepspin`

Enable the [SPIN package](/skills/deepmd-install/references/lammps.md#prepare-a-source-build).
Use `atom_style spin` and `deepspin` for a [virtual-atom spin
model](../model/outputs/spin.md) {cite:p}`Yang_PhysRevB_2024_v110_p64427`.
Provide only the physical atoms in the data file. The
{download}`virtual-site input <../../examples/deployment/lammps/spin/in.virtual>` reads
a {download}`four-atom NiO cell <../../examples/deployment/lammps/spin/virtual.data>`.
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
`ttm`, `charge_spin` and model deviation options above. Use the virtual-site
parameters stored in the model. After increasing
moment magnitudes, use `run ... pre yes` so the neighbor cutoff covers
the larger virtual displacements.

## pair_style `dpa4spin`

Use `dpa4spin` for native magnetic moments in [DPA4](../model/representations/dpa4.md)
and [DPA4C](../model/representations/dpa4c.md). Enable the
[SPIN package](/skills/deepmd-install/references/lammps.md#prepare-a-source-build)
and set `units metal` and `atom_style spin`.
For a single MPI rank, enable an atom map before `read_data`. The
{download}`native-spin input <../../examples/deployment/lammps/spin/in.native>` uses
a {download}`64-atom NiO cell <../../examples/deployment/lammps/spin/native.data>`.
From `examples/`, freeze `spin-native/model.ckpt-2.pt` as `spin-native.pt2`.
Run the following command and check that the last three columns of
`nio.dump` vanish for oxygen (type 2).

```bash
lmp -log spin-native/log.lammps -in deployment/lammps/spin/in.native
```

The example uses `atom_modify map array`.

```{literalinclude} ../../examples/deployment/lammps/spin/in.native
---
language: lammps
---
```

Host `dpa4spin` accepts the frame and atom parameters from constants,
computes and fixes. Both `dpa4spin` and `dpa4spin/kk` accept `charge_spin`
and the model deviation options.

For both spin model families, LAMMPS stores the magnetic
force $-\partial E/\partial\mathbf{S}$ multiplied by
$|\mathbf{S}|/\hbar$, where $\mathbf{S}$ is the moment vector in μB.
This field has units of inverse time (ps⁻¹ in `metal`). A lattice-only
integrator leaves moments fixed. To evolve the moments, use an integrator
that reads the magnetic forces from the chosen pair style. The SPIN
package's `fix nve/spin` recomputes the spin field from pair styles with
names beginning with `spin` and omits the DeePMD-kit contribution.

## Run on multiple ranks or CUDA devices

Use `dp show model.pt2 deployment --json` to check every model.
For one rank the pair style needs a `candidates` entry accepting
external neighbors. For multiple ranks it needs a `domain` entry
supporting the required exchanges. Start with `comm_style brick`
and the default Newton settings. Check energy, per-ID forces and
virial against one rank before changing the decomposition.
See [parallel job settings](../troubleshooting/processes-and-threads.md)
for rank and thread placement.

Use a CPU program for the host styles. For a
[Kokkos-enabled installation](/skills/deepmd-install/references/lammps.md#kokkos-pair-styles),
freeze on CUDA and check that the pair style and program agree on the
device, conditions and outputs. Enable an atom map before `read_data`.
Use the SPIN package for `dpa4spin/kk`.

In the water example directory, export a separate [compressed CUDA
package](../model/representations/dpa4c.md#model-compression) for the
first visible GPU. Choose unused names for the model, log and dump tag.

```bash
export DEVICE=cuda:0
dp freeze -c model.ckpt-2.pt --compress -o water-gpu.pt2
```

Follow the [single-rank Kokkos check](/skills/deepmd-lammps/references/gpu.md#check-one-rank) in the same shell.

The comparison with `python -m deployment.lammps.water.check water-gpu.pt2 kk` checks
`kk.log` and `kk.dump` against the Python prediction from `water-gpu.pt2` on the same GPU.

## compute `deepmd/fparam/dedn`

For a single `deepmd` model with one scalar frame parameter, estimate the
energy derivative at the value of a variable, compute or fix. The host
pair style evaluates the energy twice at $x+\delta$ and $x-\delta$ and
divides the energy difference by the separation of the two values
at the model's frame-parameter input precision.

```lammps
variable x equal 1.2
compute deriv all deepmd/fparam/dedn v_x 1.0e-4
thermo_style custom step pe c_deriv
```

Replace `v_x` with `c_ID` or `f_ID` for a global scalar, or use a one-based
vector index such as `f_ID[2]`. The last argument is a positive
perturbation in frame-parameter units. It defaults to `1.0e-6`. Choose
it large enough that the two finite values lie on opposite sides of $x$
after rounding to the model's input precision. For example, with a
single-precision frame parameter at $x=300$, both default perturbations
round to 300 and the compute rejects them. The check covers the input to
the compiled program. A lower-precision layer inside the model can still
round distinct inputs to the same value. Check convergence over several
perturbations before interpreting a zero derivative.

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

Use the active LAMMPS length unit for coordinates, cell dimensions and
cutoffs. When the model does not declare a tensor unit, the compute returns
values in the units of the training labels, even with `units si`. To express
a polarizability trained in Å³ in m³, multiply each output by $10^{-30}$.

During dynamics, keep the pair style that supplies the forces. Use
`comm_style brick` and a `bin` or `nsq` neighbor list. If necessary, set
`comm_modify cutoff` to cover the tensor cutoff plus skin. Avoid neighbor exclusions, group
restrictions and zero `special_bonds` weights that remove required neighbors.

The compute uses the [external neighbor list](/skills/deepmd-simulation/references/sdk.md#dipoles-and-polarizabilities)
from LAMMPS. Message-passing tensor models require one rank with an atom
map. For a full neighborhood they also require a complete frame without
retained ghosts.

## Compute per-atom stress and heat flux

Use the nine-component [centroid stress](https://docs.lammps.org/compute_stress_atom.html).
The `virial` keyword excludes kinetic stress.

```lammps
compute stress all centroid/stress/atom NULL virial
compute ke all ke/atom
compute pe all pe/atom
compute flux all heat/flux ke pe stress
thermo_style custom step temp pe etotal c_flux[1] c_flux[2] c_flux[3]
```

In the heat-flux example above, `virial` includes all non-kinetic
contributions; use `pair` to isolate the pair style when verifying
against Python predictions.

Check [centroid stress and the component order](/skills/deepmd-lammps/references/commands-and-workflow.md#compare-physical-quantities) against all nine components of the per-atom virial.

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
target reference method. Enable the EXTRA-PAIR package in LAMMPS.

```lammps
pair_style hybrid/overlay deepmd water.pt2 dispersion/d3 original pbe0 30.0 20.0
pair_coeff * * deepmd O H
pair_coeff * * dispersion/d3 O H
```
