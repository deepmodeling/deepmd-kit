# Calculate forces and run dynamics with ASE

Install [ASE](https://ase-lib.org/) in the DeePMD-kit environment. The
dynamics examples use ASE 3.29 or later.

```bash
python -m pip install 'ase>=3.29'
```

## Check a periodic cell

In the `water` directory from the {doc}`quick start <../getting-started/quick_start>`,
read the same periodic configuration as [LAMMPS](lammps-command.md).
The LAMMPS data file uses type 1 for oxygen and type 2 for hydrogen.
`Z_of_type` converts these numbers to atomic numbers 8 and 1.

```python
from ase.io import read

from deepmd.integrations.ase import DP

atoms = read(
    "deployment/lammps/water.lmp",
    format="lammps-data",
    atom_style="atomic",
    Z_of_type={1: 8, 2: 1},
)
atoms.calc = DP(model="model.pt2")
print(atoms.get_chemical_formula(), atoms.pbc)
print(atoms.get_potential_energy(), atoms.get_forces()[0])
print(atoms.calc.get_property("virial", atoms))
print(atoms.get_stress(voigt=False))
```

Expect `H128O64` and three periodic axes. Compare the total potential
energy in eV, all force components in eV/Å and the virial in eV with
[Python inference](../inference/python.md) (for an automated assertion
check against a saved reference file, see `dp skills read deepmd-simulation`
and `dp skills read deepmd-simulation references/ase.md`). Forces have shape
`(N, 3)` in ASE atom order. The calculator maps chemical symbols to zero-based
model types. For custom type names, supply `type_dict` explicitly,
for example `DP(model="model.pt2", type_dict={"O": 0, "H": 1})`.

For a periodic cell of volume $V$ and virial $W$, ASE reports tensile-positive
stress $-(W+W^T)/(2V)$ in eV/Å³. The default `get_stress()` returns
`xx, yy, zz, yz, xz, xy`. Set `voigt=False` for the symmetric matrix.
For an isolated structure, set `pbc=False` and omit the stress request.
Partial periodicity is unsupported.

## Choose a model for repeated calculations

Use a [frozen model](../freeze/freeze.md) on its target device, or pass a
training checkpoint such as `DP(model="model.ckpt-2.pt")`. Select a
multi-task checkpoint's branch with `head`. An existing `DeepPot` instance
can be passed as `DP(model=potential)`. It retains its head and neighbor
settings. Keep it open while the calculator is in use.

### Freeze a PyTorch checkpoint

For an eligible energy checkpoint with a full neighborhood,
`DP(model="job/multi.pt", head="water", freeze=True)` compiles the chosen
head for one process. It writes `job/multi-ase_single.pt2` even if
`job/multi.pt` is a symbolic link to a checkpoint elsewhere.
Loading the exported file directly avoids recompiling.

Another export replaces that file, even for a different head. Existing
calculators keep their original selection. Export fails if the input,
output or active log paths refer to the same file, including through
hard links or symbolic links.

Eligible DPA4C models use compression automatically. Check the log for
the output path and any reason for using an uncompressed model. The default
`freeze=False` loads the checkpoint directly. Frozen inputs, bounded
neighborhoods, active expert routers and external neighbor lists skip
automatic export. When passing an existing `DeepPot`, omit `freeze=True`.

### Choose a neighbor search

Start with `auto`. On a trajectory, the default `neighbor_skin=1.0` Å
allows reuse of candidate neighbors where supported. Interactions still
use the model cutoff. Set `neighbor_skin=0.0` for unrelated structures.

Use `nlist_backend` for bounded neighborhoods and `neighbor_graph_method`
for full neighborhoods. See the [Python search options](../inference/python.md#choosing-a-neighbor-search)
for available methods and dependencies. For batched dynamics with full
neighborhoods, see [NVALCHEMI](nvalchemi.md).

## Run two NVE steps

Continue from the periodic cell above. Draw velocities from a 300 K
Maxwell–Boltzmann distribution, remove center-of-mass motion and advance
by 0.5 fs per step. The sampled temperature may differ from 300 K.

```python
import numpy as np
from ase import units
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet

thermalize_momenta(atoms, temperature_K=300, rng=np.random.default_rng(42))
Stationary(atoms)
dt = 0.5 * units.fs
with VelocityVerlet(atoms, timestep=dt, trajectory="nve.traj", logfile="nve.log") as md:
    md.run(2)
print(atoms.get_total_energy())
```

Check `nve.log` for the initial state and two steps. Reuse the calculator
to evaluate all three frames in `nve.traj`. For your own trajectory,
choose a format that stores the cell and boundary conditions with each
frame, such as extended XYZ.

```python
from ase.io import iread

for index, frame in enumerate(iread("nve.traj", index=":")):
    frame.calc = atoms.calc
    print(index, frame.get_potential_energy())
```

This short run checks the interface. For physical MD, validate the
potential on representative structures and check energy drift as you
reduce the time step.

### Control temperature or pressure

For a validated model, replace the `VelocityVerlet` construction above
with one of the following integrators, then call `md.run(2)`.
Langevin dynamics uses a friction coefficient of 0.01 fs⁻¹.

```python
from ase.md.langevin import Langevin

md = Langevin(
    atoms,
    timestep=dt,
    temperature_K=300,
    friction=0.01 / units.fs,
    fixcm=False,
    rng=np.random.default_rng(43),
)
```

Isotropic NPT changes the volume at fixed cell shape. Use a fully
periodic cell. ASE takes pressure in eV/Å³, so multiply a target in bar
by `units.bar`.

```python
from ase.md.nose_hoover_chain import IsotropicMTKNPT

md = IsotropicMTKNPT(
    atoms,
    timestep=dt,
    temperature_K=300,
    pressure_au=1.0 * units.bar,
    tdamp=100 * dt,
    pdamp=1000 * dt,
)
```

## Relax a structure

Run BFGS on `atoms` to vary the positions at fixed cell. The two-step
example checks the optimizer interface. `False` means the optimization
stopped without meeting the force criterion of 0.05 eV/Å. Use a validated
model and check convergence before interpreting a relaxed structure.

```python
from ase.optimize import BFGS

opt = BFGS(atoms, trajectory="positions.traj")
print(opt.run(fmax=0.05, steps=2))
```

For a fully periodic structure, import `FrechetCellFilter` from `ase.filters` and pass `FrechetCellFilter(atoms)` to the
optimizer to relax the lattice as well. The convergence check then also
includes the generalized forces on the cell.

## Supply model-specific inputs

Set the fields required by your model before requesting results. Changing
these values triggers another calculation. Match their widths and units
to the training data.

| ASE field                   | Meaning                            | Example value                                     |
| --------------------------- | ---------------------------------- | ------------------------------------------------- |
| `atoms.info["charge_spin"]` | Total charge and spin multiplicity | `[0, 1]` for a neutral singlet                    |
| `atoms.info["fparam"]`      | One vector per frame               | `[1.0, 2.0]` for two parameters                   |
| `atoms.info["aparam"]`      | One row per atom                   | `np.full((len(atoms), 1), 0.1)` for one parameter |

For fixed charge tables, omit `atoms.info["charge_spin"]` and use the
stored state. Even an explicit matching value is unsupported.

ASE keeps `info` unchanged when selecting or reordering atoms. For
`subset = atoms[indices]`, set
`subset.info["aparam"] = np.asarray(atoms.info["aparam"])[indices]`
before evaluating the subset. Even a permutation that preserves the
array shape can assign parameters to the wrong atoms.

### Relax magnetic moments

A spin potential requires a three-component initial magnetic moment in μB per
atom, separate from the system multiplicity. Run this check from the
source tree's `examples/` directory after training the
{download}`native-spin NiO example <../../examples/properties/spin/native.json>`.
Clear any scalar initial moments before setting vectors in Ni, O order.

```python
from ase.build import bulk
from ase.optimize import BFGS

from deepmd.integrations.ase import DP, SpinFilter

nio = bulk("NiO", "rocksalt", a=4.17)
nio.calc = DP(model="spin-native/model.ckpt-2.pt")
nio.set_initial_magnetic_moments(None)
nio.set_initial_magnetic_moments([[0.0, 0.0, 1.9], [0.0, 0.0, 0.0]])
mask = nio.calc.get_property("magnetic_mask", nio)
print(nio.calc.get_property("magnetic_forces", nio)[mask])
print(BFGS(SpinFilter(nio)).run(fmax=0.0001, steps=2))
print(nio.get_initial_magnetic_moments())
```

`SpinFilter` varies only the active moments. Use
`SpinFilter(nio, relax_positions=True)` for joint relaxation at fixed
cell. Two steps illustrate the update. Check convergence before using the
moments. The threshold applies to magnetic forces in eV/μB
and, in joint mode, to atomic forces in eV/Å.
