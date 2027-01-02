# Prepare a system and choose an ensemble

Work in a fresh run directory. Collect the structure, potential, boundary
conditions, atom types, masses and any extra model inputs. For dynamics
also specify the ensemble, initial state, timestep, duration and any
temperature or pressure targets. Use `dp skills read deepmd-lammps` for
the worked CPU check and `dp skills read deepmd-lammps references/gpu.md`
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
  Use three periodic axes or none, matching the deployment entry.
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
  element names requires every LAMMPS type `i` to match model index
  `i-1`. With explicit names, use `NULL` for types handled exclusively
  by another potential.
- `pair_style` loads the compiled model. `run 0` evaluates it without
  advancing time. `thermo_style` selects the totals, and `thermo_modify`
  keeps total energy unnormalized with sufficient digits. `write_dump`
  writes one high-precision frame in ID order. Match to Python by atom
  identity, including any reordering during conversion.

Check `dp show model.pt2 deployment --json` for `first_atom_type`.
When an active entry requires it, give `pair_style` the persistent ID
of the first atom in the original physical frame after removing `NULL`
types. For example, use `pair_style deepmd model.pt2 first_atom_id 3`
when that atom has ID 3. Its ID can differ from the smallest ID or the
first local row on a rank. Keep IDs enabled. At every step exactly one
rank must own the specified atom and its type must map to a model
element. Omit this option when no entry in use declares the input.

## Compare physical quantities

| Unit style | Distance | Energy   | Force        | Time | Pressure |
| ---------- | -------- | -------- | ------------ | ---- | -------- |
| `metal`    | Å        | eV       | eV/Å         | ps   | bar      |
| `real`     | Å        | kcal/mol | kcal/(mol Å) | fs   | atm      |
| `si`       | m        | J        | N            | s    | Pa       |

The ordinary pair style converts model outputs. Reduced `lj` units are
unsupported. Use `metal` for direct comparisons with Python energy predictions. See
`dp skills read deepmd-predict` for Python inputs and output axes.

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

For per-atom stress, run `dp show model.pt2 deployment` and check that
the selected entry provides `atom_virial`. Otherwise use the global pair pressure check.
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
evaluation at the same state. In `AtomicFrames`, pass
`conditions={"charge_spin": np.array([[1, 2]])}` for this frame.
See `dp skills read deepmd-predict references/model-artifacts.md`.
Omit `charge_spin` for unconditioned models or fixed tables, even if the
value matches the stored state. Each ensemble member uses its own default
when a condition is absent. Verify that all members describe the same state.

For magnetic models, use the SPIN package and `atom_style spin`.
Select `deepspin` for virtual atoms or `dpa4spin` with `units metal` for
native moments. For `dpa4spin` on one MPI rank, set `atom_modify map yes`
before `read_data`. Supply the physical atoms and their moments. For moment
conversions, see `dp skills read deepmd-model references/spin.md`.
Lattice integration alone leaves the moments fixed.

For other model parameters, use the dimensions, order and units used in
training. Choose one source per parameter. For instance, if the scalar
frame input is instantaneous temperature in K, define `compute bath all temp`
before `pair_style deepmd temperature.pt2 fparam_from_compute bath`.

Run `dp show model.pt2 deployment --json`. Find the `candidates` or
`domain` entry for this job. In its `inputs`, the last `axes` value of
`fparam` gives the frame width `P` and that of `aparam` gives the atomic
width `Q`. Supply only inputs supported by this entry.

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
`ttm`. Check the selected input's `unit` in the deployment signature.
The plugin passes grid temperatures through for `K` and multiplies by
the Boltzmann constant in eV/K for `eV`. It rejects other or unknown
units. If the training data establish the missing unit, freeze again
with `--aparam-units K` for an atomic temperature or `--fparam-units eV`
for a frame thermal energy, as applicable. See `dp skills read deepmd-freeze`.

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
`deepmd/kk` restrictions, see `dp skills read deepmd-lammps references/gpu.md`.
Replace the single-model pair commands with

```lammps
pair_style deepmd m0.pt2 m1.pt2 m2.pt2 out_file devi.out out_freq 10 atomic
pair_coeff * * O H
```

The first model supplies the forces for dynamics. Every ten steps
`devi.out` reports the step, one virial deviation per atom, and the
maximum, minimum and mean spatial force deviations over valid sites.
For spin models, magnetic force deviations use the magnetic sites.
With `atomic`, individual spatial force deviations follow in atom ID
order. Check unusual structures against independent labels.

All ranks must accept every required model before the pair style writes
the report and adds the first model's forces. The pair styles normally
use SDK-managed outputs. If an adapter supplies a dense output buffer
that is too small, all ranks retry only that model once, using SDK storage
for the short buffer. An incomplete input or a failed exchange stops the
evaluation. A rejected model leaves forces from other pair styles intact.

Use a separate deviation file for each independent run. In a hybrid
pair style, give each reporting substyle its own `out_file`. Keep all
report paths distinct from every input model.

A fresh run replaces the file. After `read_restart`, repeat `pair_style`
with the original models and options, then restore `pair_coeff` and the parameter
sources before running. Reusing `out_file` appends rows. Repeating `run 0`
at a reporting step can repeat that step in the file.

Types mapped to `NULL` do not enter the force statistics or the
atom count used to normalize the virial. Use matching sites when
comparing with `dp model-devi`. Each deviation is the root mean square
distance from the ensemble mean. The virial calculation uses the
Frobenius norm of the complete per-atom tensor, including all nine
components.

For relative deviations supply a finite positive level in the
corresponding LAMMPS units. `relative` applies to spatial forces,
`relative_mag` to magnetic forces before spin scaling and `relative_v`
to per-atom virials. Each divides the absolute deviation by the norm
of the mean plus the level. The resulting ratio is dimensionless.
Recalibrate thresholds derived from individual virial components.

Run `dp skills read deepmd-predict references/model-deviation.md`
for the corresponding calculation on a saved trajectory.

## Test the integrator

In `water/`, save this input as `input.nvt.lammps` in a fresh copy of
the example. The same input works for CPU and GPU runs.

```lammps
include deployment/lammps/water/in.lammps

velocity all create 300.0 743574
fix integrate all nvt temp 300.0 300.0 0.1
timestep 0.0005

thermo 1
thermo_style custom step atoms temp pe ke etotal press vol
thermo_modify format float %.15g
variable trajectory index trajectory.lammpstrj
dump trajectory all custom 1 ${trajectory} id type element x y z fx fy fz
dump_modify trajectory element O H sort id format float %.16g
run 2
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
