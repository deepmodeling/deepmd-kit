# Run molecular dynamics with LAMMPS

Start with a single-point calculation. Once the potential energy and forces
agree with [Python inference](../inference/python.md), enable time
integration. Use the same [frozen `.pt2` model](../freeze/freeze.md) on
the device type it was compiled for.

## Load the pair style

In each job, [load the pair styles](../install/install-lammps.md#load-the-pair-styles)
for your installation. If LAMMPS reports an unknown pair style, check
the selected executable and plugin location before changing the model.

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
lmp -var style deepmd -var model model.pt2 -var tag cpu -log cpu.log -in deployment/lammps/in.lammps
```

`run 0` evaluates the first frame of `datasets/water/tiny/set.000` at zero
velocity without moving any atoms. After changing `pair_style` or
`pair_coeff`, issue `run 0` before extracting compute results to refresh
values cached for this timestep. A warning about the absence of a time
integration fix is expected. Step 0 in `cpu.log` should report 192 atoms
and `PotEng` in eV matching the
[Python prediction](../inference/python.md#predict-one-periodic-frame).
Setting `tag` writes `cpu.dump` sorted by atom ID, with the final three
columns giving forces in eV/Å.

Extract and run the packaged comparison script to check the cell, atom IDs,
types, coordinates, total energy, all 576 force components and the six
global pressure-derived virial components in `cpu.log` and `cpu.dump`
against `DeepPot("model.pt2")`:

```bash
dp skills read lammps-deepmd assets/check_water.py > check_water.py
python check_water.py model.pt2 cpu
```

Single-precision evaluation can change the last digits. For larger
differences, check the model, element assignments and periodic images.
`check_water.py` verifies only the six global pressure components; see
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

```{include} ../../skills/lammps-deepmd/references/commands-and-workflow.md
---
start-after: <!-- global-virial -->
end-before: <!-- /global-virial -->
---
```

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
$i$ to model index $i-1$. A type beyond every model's map is ignored
with a warning. A type present in only part of an ensemble causes an error.

A model with a long-range term requires either three periodic axes or
none, matching the model's boundary conditions. If one model includes a long-range term, include it in
every member for nonperiodic systems and for all `deepmd/kk` runs.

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

```{include} ../../skills/lammps-deepmd/references/commands-and-workflow.md
---
start-after: <!-- parameter-sources -->
end-before: <!-- /parameter-sources -->
---
```

The [Be frame model](../../examples/training/parameters/frame.json)
expects $k_B T_e$ in eV. For a uniform electronic temperature of 3000 K,
use `fparam 0.25852028` instead of `ttm`.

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

```{include} ../../skills/lammps-deepmd/references/commands-and-workflow.md
---
start-after: <!-- deviation-restart -->
end-before: <!-- /deviation-restart -->
---
```

The columns after `step` give the following statistics.

| Suffix      | Quantity and reduction                                                                                                                                                               |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `v`         | For each of nine components of the global virial divided by atom count, take the standard deviation across models. Report the maximum, minimum and root mean square over components. |
| `f` or `fr` | For each atom, take the root mean square distance of the predicted force vectors from their ensemble mean. Report the maximum, minimum and arithmetic mean over atoms.               |
| `fm`        | Apply the force statistics to magnetic forces before LAMMPS spin scaling. Include every atom, even nonmagnetic sites.                                                                |

`atomic` requires atom IDs and appends one spatial force deviation per
atom in increasing ID order. Pair scaling in a hybrid potential does not scale the
reported deviations.

In `metal` units, `relative L` divides each force deviation by the norm
of its ensemble-mean vector plus $L$. For spin models this also applies
to magnetic forces. `relative_v L` divides each virial deviation by the
absolute mean of the corresponding component plus $L$. Supply levels in the active force
and energy units, respectively. LAMMPS applies the output unit factors
even to relative deviations. Compare thresholds in the same unit style.
The [command-line calculation](../test/model-deviation.md#relative-model-deviation)
uses one norm for the whole virial tensor, so choose its thresholds separately.

## pair_style `deepspin`

Enable the [SPIN package](../install/install-lammps.md#prepare-a-source-build).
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
`ttm`, `charge_spin` and model deviation options above. It checks
`virtual_len` and `spin_norm` but ignores their supplied values, using
the virtual-site parameters stored in the model. After increasing
moment magnitudes, use `run ... pre yes` so the neighbor cutoff covers
the larger virtual displacements.

## pair_style `dpa4spin`

Use `dpa4spin` for native magnetic moments in [DPA4](../model/representations/dpa4.md)
and [DPA4C](../model/representations/dpa4c.md). Enable the
[SPIN package](../install/install-lammps.md#prepare-a-source-build)
and set `units metal` and `atom_style spin`.
For a single MPI rank, enable an atom map before `read_data`. The
{download}`native-spin input <../../examples/deployment/lammps/spin/in.native>` uses
a {download}`64-atom NiO cell <../../examples/datasets/nio/native.data>`.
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
start-at: units
end-at: pair_coeff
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

For MPI, keep the communication program when [freezing](../freeze/freeze.md)
and start with `comm_style brick`. Kokkos models with a compact graph
and no exchange of ghost features can also use `comm_style tiled`.
Each rank uses at most one GPU. Start with
the default Newton and neighbor-list settings. Check forces as well as
energy against one rank before changing the decomposition.
See [parallel job settings](../troubleshooting/howtoset_num_nodes.md)
for rank and thread placement.

For a [Kokkos-enabled installation](../install/install-lammps.md#kokkos-pair-styles),
freeze on CUDA and enable an atom map before `read_data`. Keep
`--lower-kind` at `auto` for styles requiring a compact graph. Check
the model and target before export.

- `deepmd/kk` requires full neighborhoods. Use `deepmd` for bounded
  neighborhoods. Ensemble members must agree on cutoff, graph format,
  edge-vector precision and the presence of long-range interactions.
  For `fparam` or `aparam`, use a standard `graph` export. The compact
  `dpa_canonical` layout accepts neither parameter.
  Long-range models require a compact graph for periodic systems or
  multiple ranks. With a noncompact long-range package, use one rank
  and select `deepmd` for periodic systems.
- `dpa4spin/kk` requires the SPIN package and a compact graph
  for every model. Use single-precision DPA4 or compressed DPA4C
  without frame or atom parameters. All cutoffs must agree. Add
  `--compress` only for a [compatible DPA4C spin model](../model/representations/dpa4c.md#check-whether-the-model-can-be-compressed).

In the water example directory, export a separate [compressed CUDA
package](../model/representations/dpa4c.md#model-compression) for the
first visible GPU. Choose unused names for the model, log and dump tag.

```bash
export DEVICE=cuda:0
dp freeze -c model.ckpt-2.pt --compress -o water-gpu.pt2
```

```{include} ../../skills/lammps-deepmd/references/gpu.md
---
start-after: <!-- kk-device -->
end-before: <!-- /kk-device -->
---
```

Run `python check_water.py water-gpu.pt2 kk` in the same shell to compare
`kk.log` and `kk.dump` against `DeepPot("water-gpu.pt2")` on the same GPU.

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

The compute uses the [external neighbor list](../inference/cxx.md#dipoles-and-polarizabilities)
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
against `DeepPot`.

```{include} ../../skills/lammps-deepmd/references/commands-and-workflow.md
---
start-after: <!-- atomic-virial -->
end-before: <!-- /atomic-virial -->
---
```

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
