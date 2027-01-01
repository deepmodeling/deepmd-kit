# Prepare a system and choose an ensemble

Work in a fresh run directory. Collect the structure, potential, boundary
conditions, atom types, masses and any extra model inputs. For dynamics
also specify the ensemble, initial state, timestep, duration and any
temperature or pressure targets. Use `dp skills read lammps-deepmd` for
the worked CPU check and `dp skills read lammps-deepmd references/gpu.md`
for GPU execution.

## Set up one configuration

For an ordinary energy model, adapt this input to your own structure.
The example assumes a periodic system of O and H without explicit bonds.
Inspect the model first with `dp show model.pt2 type-map`.

```lammps
units metal
boundary p p p
atom_style atomic
atom_modify map yes
read_data data.system
mass 1 15.999
mass 2 1.008
pair_style deepmd model.pt2
pair_coeff * * O H
compute p all pressure NULL pair
thermo_style custom step atoms pe vol c_p[1] c_p[2] c_p[3] c_p[4] c_p[5] c_p[6]
thermo_modify norm no format float %.15g
run 0
write_dump all custom initial.dump id type x y z fx fy fz modify sort id format float %.17g
```

- `units` applies to the structure and dynamics. `boundary p p p` repeats
  all three axes. For an isolated molecule, use `boundary f f f` with a
  box enclosing every atom and a model compatible with open boundaries.
  Long-range models require three periodic axes or none.
- `atom_style atomic` reads rows of `id type x y z`. Enable the ID map
  before `read_data` so periodic images can be associated with their
  owners. The data file's first line is a title. Put counts, box bounds
  and any tilt factors below it. Keep atom IDs unique.
- Check the atom and species counts and volume against the original.
  A restricted triclinic cell has lattice rows `(lx,0,0)`, `(xy,ly,0)`,
  `(xz,yz,lz)`. If conversion rotates the cell, rotate positions, forces
  and the virial to the same basis before comparing them.
- `mass` supplies the mass of each LAMMPS type. Omit those commands when
  the data file already has correct `Masses`. Decode dataset indices
  through `type_map.raw` or a verified ordering. Give `pair_coeff` one
  model element name per **LAMMPS type** in increasing order. If type 1
  is H, put H first in `pair_coeff`, masses and dump labels. Omitting
  element names assumes model index `i-1` for LAMMPS type `i`. The
  `deepmd` style warns and ignores types beyond every model's map.
  Use `NULL` for types handled exclusively by another potential.
- `pair_style` loads the compiled model. `run 0` evaluates it without
  advancing time. `thermo_style` selects the totals, and `thermo_modify`
  keeps total energy unnormalized with sufficient digits. `write_dump`
  writes one high-precision frame in ID order. Match to Python by atom
  identity, including any reordering during conversion.

## Compare physical quantities

| Unit style | Distance | Energy   | Force        | Time | Pressure |
| ---------- | -------- | -------- | ------------ | ---- | -------- |
| `metal`    | Å        | eV       | eV/Å         | ps   | bar      |
| `real`     | Å        | kcal/mol | kcal/(mol Å) | fs   | atm      |
| `si`       | m        | J        | N            | s    | Pa       |

The ordinary pair style converts model outputs. Reduced `lj` units are
unsupported. Use `metal` for direct comparisons with `DeepPot`. See
`dp skills read deepmd-python-inference` for Python inputs and output axes.

<!-- global-virial -->

Compare total `pe` for a system with only this potential and all Cartesian
force components. `compute p all pressure NULL pair` excludes kinetic
pressure and contributions from other interaction classes. The water
example starts at rest with only one potential, so its ordinary pressure
tensor gives the same result. In `metal` units, multiply each pressure
component in bar by the volume in Å³ and divide by `1.6021765e6` to recover
the global virial component in eV. LAMMPS reports `xx yy zz xy xz yz`. The
pair style takes these six entries from the row-major Python virial
(`xx xy xz yx yy yz zx zy zz`) at zero-based indices `0 4 8 3 6 7`, selecting
the transposed off-diagonal entries `yx zx zy`. Six global pressure
components cannot verify an asymmetric nine-component per-atom virial.

<!-- /global-virial -->

<!-- atomic-virial -->

For per-atom stress, run `dp show model.pt2 deployment` and check that
`do_atomic_virial` is true. Otherwise use the global pair pressure check.
To obtain all nine components per atom,
use `compute cv all centroid/stress/atom NULL pair` and include `c_cv[*]`
in a custom dump during a run. The nine LAMMPS columns
`xx yy zz xy xz yz yx zx zy` correspond to row-major model indices
`0 4 8 3 6 7 1 2 5` (model `xx yy zz yx zx zy xy xz yz`), so off-diagonal
entries are transposed relative to same-name model components. Divide by
`-1.6021765e6` in `metal` units because centroid stress has the opposite
sign to the atomic virial. Verify on a configuration with an asymmetric
per-atom virial, check sums against the global virial, and compare atoms
only within the same decomposition convention. The six-component
`stress/atom` request is unsupported.

<!-- /atomic-virial -->

For your own model, compare several frames against the same export and
the original checkpoint. Use tolerances appropriate to each quantity,
system size and numerical precision. Inspect the largest error and its
atom or component. Check units, mapping, coordinates, boundary conditions
and model inputs before investigating numerical precision.

## Supply extra inputs

List the model files first, then the options. For a model conditioned on
total charge and spin multiplicity, the following specifies a cationic
doublet for the whole system.

```lammps
pair_style deepmd charged.pt2 charge_spin 1 2
pair_coeff * * O H
```

Set the condition once for the whole run and compare with a Python
evaluation at the same state, e.g. `charge_spin=np.array([[1, 2]])`.
See `dp skills read deepmd-python-inference references/model-artifacts.md`.
Omit `charge_spin` for unconditioned models or fixed tables, even if the
value matches the stored state. Each ensemble member uses its own default
when a condition is absent. Verify that all members describe the same state.

For magnetic models, use the SPIN package and `atom_style spin`.
Select `deepspin` for virtual atoms or `dpa4spin` with `units metal` for
native moments. For `dpa4spin` on one MPI rank, set `atom_modify map yes`
before `read_data`. Supply the physical atoms and their moments. For moment
conversions, see `dp skills read deepmd-interactions references/spin.md`.
Lattice integration alone leaves the moments fixed.

For other model parameters, use the dimensions, order and units used in
training. Choose one source per parameter. For instance, if the scalar
frame input is instantaneous temperature in K, define `compute bath all temp`
before `pair_style deepmd temperature.pt2 fparam_from_compute bath`.

<!-- parameter-sources -->

Let `P` and `Q` be the frame and atomic widths returned by
`model.get_dim_fparam()` and `model.get_dim_aparam()` in Python.
For `deepmd/kk`, these parameters require a standard `graph` export.
Check the layout with `dp show model.pt2 deployment`.

| Option                       | Values used at each force evaluation                                                                     |
| ---------------------------- | -------------------------------------------------------------------------------------------------------- |
| `fparam values...`           | One fixed vector of length `P` for the system                                                            |
| `aparam values...`           | The same fixed vector of length `Q` for every atom                                                       |
| `fparam_from_compute ID`     | Global scalar for `P=1`, first `P` entries of a global vector for `P>1`                                  |
| `aparam_from_compute ID`     | Per-atom vector for `Q=1`, first `Q` columns of a per-atom array for `Q>1`                               |
| `fparam_from_fix ID [index]` | A scalar repeated `P` times or `P` vector entries from a one-based index for `deepmd` or host `dpa4spin` |
| `aparam_from_fix ID`         | Per-atom vector or array as for `aparam_from_compute`, for host `dpa4spin`                               |
| `ttm ID`                     | Electronic temperature from a replicated `fix ttm` grid in a TTM-enabled build                           |

Use `ttm` only with `deepmd` or `deepspin`.
With `ttm` and `Q=1`, atoms in the fix group receive their grid cell's
temperature. Other atoms receive zero. Supply any required frame
parameters separately. With `Q=0` and `P=1`, the frame input is the mean
over nonzero cells, or zero if there are none. Other widths cannot use
`ttm`. Grid values pass through unchanged. Check training units.

<!-- /parameter-sources -->

For example, if a model expects `k_B T` in eV, use `fparam 0.25852028`
for a fixed 3000 K.

Minimization does not support compute-derived parameters. Supply
constants if the values are known. Fix outputs must be available when
forces are evaluated. A per-atom fix must supply values at every such
step.

## Monitor disagreement during dynamics

Use independently trained models with matching element indices and
conditions. If one model includes long-range interactions, all models
must include them for isolated systems and for any `deepmd/kk` run. For
`deepmd/kk` restrictions, see `dp skills read lammps-deepmd references/gpu.md`.
Replace the single-model pair commands with

```lammps
pair_style deepmd m0.pt2 m1.pt2 m2.pt2 out_file devi.out out_freq 10 atomic
pair_coeff * * O H
```

The first model supplies the forces for dynamics. Every ten steps
`devi.out` reports the step, virial deviations per atom (maximum,
minimum, root mean square over components), force deviations (maximum,
minimum, mean over atoms) and, with `atomic`, individual force deviations
in ID order. Model disagreement can flag unusual frames. Check flagged
structures against independent labels.

<!-- deviation-restart -->

Use a separate deviation file for each independent run. In a hybrid
pair style, give each reporting substyle its own `out_file`. Keep all
report paths distinct from every input model.

A fresh run replaces the file. After `read_restart`, repeat `pair_style`
with the original models and options, then restore `pair_coeff` and the parameter
sources before running. Reusing `out_file` appends rows. Repeating `run 0`
at a reporting step can repeat that step in the file.

LAMMPS counts all atoms, including types mapped to `NULL`. Their zero
force deviations enter the minimum and mean. The total atom count also
sets the divisor for the virial. Account for this when comparing with
`dp model-devi`, which excludes padding.

Use positive levels for `relative` and `relative_v`. A zero denominator
stops the run. For example, `relative 0` fails on any atom with zero
mean force, including a type mapped to `NULL`.

<!-- /deviation-restart -->

The Python `dp model-devi` command always appends. Calibrate relative
thresholds in the same unit style. LAMMPS normalizes each virial
component separately and applies unit conversions even to relative
deviations.

## Test the integrator

Extract the input once inside `water/` for both CPU and GPU runs.

```sh
dp skills read lammps-deepmd assets/input.nvt.lammps > input.nvt.lammps
```

For a two-step CPU check use `model.pt2`. To preserve a previous
trajectory, add `-var trajectory other.lammpstrj` with an unused path.

```sh
lmp -log nvt.log -in input.nvt.lammps > nvt.screen 2>&1
```

The input includes the static check and initializes velocities at 300 K
with a fixed seed. Changing the thermodynamic columns resets their format.
A warning about the reset is expected here. The input reapplies the
precision setting before advancing the atoms.

`fix integrate all nvt temp 300.0 300.0 0.1` integrates
all atoms with a 300 K target and 0.1 ps thermostat damping.
`timestep 0.0005` advances time by 0.5 fs per step. `thermo 1` reports
each step's temperature, potential, kinetic and total energies, pressure
and volume. `dump` and `dump_modify` write `trajectory.lammpstrj` with
type labels and ID-sorted positions and forces. Expect steps 0–2 and
192 atoms in each frame. This short test cannot establish equilibration.

Choose one integrator per group. Replace the NVT fix for other ensembles.

- For NVE use `fix integrate all nve`. Check total energy drift over
  a representative interval and repeat with a shorter timestep.
- For periodic isotropic NPT an example is
  `fix integrate all npt temp 300 300 0.1 iso 1 1 1.0`. This adds a 1 bar
  target and 1 ps barostat damping. Monitor pressure and volume. Keep
  vacuum or nonperiodic axes fixed for slabs.

Choose timestep and damping from the intended system's timescales. Check
short runs for finite observables, stable atom count and physically
reasonable changes before extending the run. Stop on lost atoms or
unexplained warnings. For continuation use the restart state, restore
the same model, mapping and applicable fixes with matching IDs, and
preserve saved velocities. Keep input, structure, model checksum, run
command, exit status, full screen output, log, trajectory and restarts.
