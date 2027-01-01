# Calculate forces and run dynamics with ASE

Install [ASE](https://ase-lib.org/) in the DeePMD-kit environment. The
dynamics examples use ASE 3.29 or later.

```bash
python -m pip install 'ase>=3.29'
```

## Check a periodic cell

In the `water` directory from the {doc}`quick start <../examples/quickstart/README>`,
read the same periodic configuration as [LAMMPS](lammps-command.md).
The LAMMPS data file uses type 1 for oxygen and type 2 for hydrogen.
`Z_of_type` converts these numbers to atomic numbers 8 and 1.

```python
from ase.io import read

from deepmd.integrations.ase import DP

atoms = read(
    "deployment/lammps/water/water.lmp",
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
[Python inference](/skills/deepmd-predict/references/model-artifacts.md) (for an automated assertion
check against the source checkpoint, see `dp skills read deepmd-simulation references/ase.md`). Forces have shape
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
named checkpoint's task with `task=`. To borrow an open prediction
session pass `DP(model=session)`. Keep the session open while the
calculator uses it. Its task, device and neighbor search are already set.

### Freeze a PyTorch checkpoint

Use `DP(model="job/multi.pt", task="water", freeze=True, destination="water.pt2")`
to select a named task and save a program at a fresh destination.
With a file source, omitting the destination writes a sibling file such as
`job/multi-ase_single.water.pt2`. An in-memory model needs an explicit
destination. For a saved program, load the `.pt2` file directly.
Compare the exported energy, forces and virial with the source
checkpoint on representative frames.

### Choose a neighbor search

Set `neighbor_skin` to a positive width in Å to allow candidate reuse
on supporting targets. The default of zero disables reuse. The model
cutoff remains fixed. See [Python prediction](/skills/deepmd-predict/references/model-artifacts.md#choosing-a-neighbor-search)
for memory and batching choices and [NVALCHEMI](/skills/deepmd-simulation/references/nvalchemi.md)
for batched dynamics.

## Integrate or relax the structure

Use the [ASE workflow](/skills/deepmd-simulation/references/ase.md#initialize-dynamics)
to initialize velocities, run constant-energy, constant-temperature
or constant-pressure dynamics and [relax a structure](/skills/deepmd-simulation/references/ase.md#relax-a-structure).
Check energy drift at several time steps on representative structures
before choosing a production time step.

## Supply model-specific inputs

Set the fields required by your model before requesting results. Changing
these values triggers another calculation. Match their widths and units
to the training data.

| ASE field                   | Meaning                            | Example value                                     |
| --------------------------- | ---------------------------------- | ------------------------------------------------- |
| `atoms.info["charge_spin"]` | Total charge and spin multiplicity | `[0, 1]` for a neutral singlet                    |
| `atoms.info["fparam"]`      | One vector per frame               | `[1.0, 2.0]` for two parameters                   |
| `atoms.arrays["aparam"]`    | One row per atom                   | `np.full((len(atoms), 1), 0.1)` for one parameter |

For fixed charge tables, any explicit charge and multiplicity must match
the stored state.

Use `atoms.set_array("aparam", values)` to carry atomic parameters
through selections. Alternatively, use `atoms.info["aparam"]` alone.
Never supply both. ASE keeps `info` unchanged when reordering atoms. For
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
