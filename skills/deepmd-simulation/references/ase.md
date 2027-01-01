# Run a single point, dynamics or a relaxation with ASE

Install ASE in the DeePMD-kit environment. Run the water examples in
one Python session in `water/` after making `water-check.npz` with
`dp skills read deepmd-simulation`. The magnetic example uses its own
model and working directory.

```sh
python -m pip install 'ase>=3.29'
```

## Check the initial structure

LAMMPS file types 1 and 2 correspond to oxygen and hydrogen. Give ASE
their atomic numbers, 8 and 1. The calculator uses chemical symbols to
look up the model's zero-based indices. For custom model labels, set
`type_dict={"O": 0, "H": 1}` in `DP` if the two model indices have that order.

```python
import numpy as np
from ase.io import read
from deepmd.integrations.ase import DP

atoms = read(
    "deployment/lammps/water.lmp",
    format="lammps-data",
    atom_style="atomic",
    Z_of_type={1: 8, 2: 1},
)
calculator = DP(model="model.pt2")
atoms.calc = calculator
print(atoms.get_chemical_formula(), atoms.pbc, atoms.calc.type_dict)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
virial = atoms.calc.get_property("virial", atoms)
stress = atoms.get_stress(voigt=False)
print(energy, forces[0], stress)
with np.load("water-check.npz") as ref:
    np.testing.assert_array_equal(atoms.get_chemical_symbols(), ref["symbols"])
    for key, value, atol in [
        ("energy", energy, 1e-4),
        ("forces", forces, 1e-5),
        ("virial", virial, 1e-4),
        ("stress", stress, 1e-7),
    ]:
        np.testing.assert_allclose(
            value, ref[key][0], rtol=0, atol=atol, equal_nan=False
        )
```

Expect `H128O64`, three periodic axes and a first force near
`[0.09788, -0.07274, -0.01446]` eV/Å. ASE's default stress order is
`xx yy zz yz xz xy`. Use `voigt=False` for the symmetric matrix.
For a molecule in free space set `pbc=False` and omit stress. The
calculator accepts either zero or three periodic axes.

## Initialize dynamics

Skip to “Relax a structure” for a direct relaxation. For dynamics,
keep the checked structure `atoms` unchanged. Initialize a copy with
velocities at 300 K, remove center-of-mass motion and set a 0.5 fs step.
Each integrator below starts from this same state.

```python
from ase import units
from ase.md.velocitydistribution import Stationary, thermalize_momenta

initial = atoms.copy()
thermalize_momenta(initial, temperature_K=300, rng=np.random.default_rng(42))
Stationary(initial)
dt = 0.5 * units.fs
```

### Constant energy with Velocity Verlet

Choose fresh output paths for each run.

```python
from ase.md.verlet import VelocityVerlet

system = initial.copy()
system.calc = calculator
with VelocityVerlet(
    system, timestep=dt, trajectory="nve.traj", logfile="nve.log"
) as md:
    md.run(2)
print(system.get_total_energy())
```

Check `nve.log` and `nve.traj` for the initial state and two steps.
Use total energy, including kinetic energy, to check drift over longer
NVE runs with progressively smaller time steps.

Run the following block only after the Velocity Verlet example. It
evaluates each saved configuration with the same calculator.

```python
from ase.io import iread

for index, frame in enumerate(iread("nve.traj", index=":")):
    frame.calc = calculator
    print(index, frame.get_potential_energy())
```

### Constant temperature with Langevin dynamics

Specify the friction in inverse time.

```python
from ase.md.langevin import Langevin

system = initial.copy()
system.calc = calculator
with Langevin(
    system, timestep=dt, temperature_K=300, friction=0.01 / units.fs, fixcm=False
) as md:
    md.run(2)
```

### Constant pressure and temperature

Isotropic NPT requires a fully periodic structure and pressure in eV/Å³.
Here the target pressure is 1 bar.

```python
from ase.md.nose_hoover_chain import IsotropicMTKNPT

system = initial.copy()
system.calc = calculator
with IsotropicMTKNPT(
    system,
    timestep=dt,
    temperature_K=300,
    pressure_au=1.0 * units.bar,
    tdamp=100 * dt,
    pdamp=1000 * dt,
) as md:
    md.run(2)
```

## Relax a structure

Start from the checked structure. BFGS returns whether the maximum force
fell below 0.05 eV/Å within two steps. Inspect convergence before using a
result. To vary the cell as well, pass `FrechetCellFilter(system)` from
`ase.filters` in place of `system` for a fully periodic structure.

```python
from ase.optimize import BFGS

system = atoms.copy()
system.calc = calculator
opt = BFGS(system, trajectory="positions.traj")
print(opt.run(fmax=0.05, steps=2))
```

## Choose the model and conditions

- A checkpoint such as `DP(model="multi.pt", head="water")` runs directly.
  For repeated single-process calculations, `freeze=True` on an eligible
  full-neighborhood checkpoint writes `multi-ase_single.pt2` beside the
  input path, even when `multi.pt` is a symbolic link. Eligible DPA4C
  models use automatic compression. A repeat export replaces the file,
  even for a different head. Keep the input, output and active logs
  distinct, including through links. Reuse the file directly or choose
  distinct output paths with `dp skills read deepmd-freeze`.
- To reuse a configured `DeepPot`, pass `DP(model=potential)` and keep
  `potential` open. Set the device, head and neighbor search on that
  predictor. For a path, set `DEVICE` before starting Python, for example
  `DEVICE=cuda:0` for a compatible export on the first visible GPU.
- With a model path, start with automatic neighbor search. To select a
  method, use `neighbor_graph_method` for full neighborhoods and
  `nlist_backend` for bounded neighborhoods. See
  `dp skills read deepmd-python-inference references/model-artifacts.md`
  for available searches and restrictions. The default `neighbor_skin=1.0` Å
  permits reuse of candidate neighbors where supported. Use
  `neighbor_skin=0.0` for unrelated structures. The model cutoff stays fixed.

Provide only the inputs your model uses. Set `atoms.info["charge_spin"]`
to the total charge and spin multiplicity, e.g. `[0, 1]` for a neutral
singlet. Use `atoms.info["fparam"]` for a frame vector and
`atoms.info["aparam"]` for an array with one row per atom. Match training
widths and units. ASE initial atomic charges do not set the frame charge.
For fixed charge tables, omit `atoms.info["charge_spin"]` even when the
value matches the stored state. See
`dp skills read deepmd-python-inference references/model-artifacts.md`.

When selecting or reordering atoms, apply the same indices to the
rows in `aparam`. ASE carries the original `info` into the selection.
For `subset = atoms[indices]`, assign
`subset.info["aparam"] = np.asarray(atoms.info["aparam"])[indices]`
before computing any properties.

## Relax magnetic moments

Use the separate Ni–O example from
`dp skills read deepmd-interactions references/spin.md`. In the directory
containing its native-spin checkpoint and `check/`, assign one magnetic
moment in μB per atom. Clear any scalar initial moments before setting
vectors. Nonmagnetic atoms have zero moments.

```python
import numpy as np
from ase import Atoms
from ase.optimize import BFGS
from deepmd.integrations.ase import DP, SpinFilter

positions = np.load("check/set.000/coord.npy").reshape(-1, 3)
moments = np.load("check/set.000/spin.npy")[0]
nio = Atoms("NiO", positions=positions, pbc=False)
nio.calc = DP(model="model.ckpt-2.pt")
nio.set_initial_magnetic_moments(moments)
active = nio.calc.get_property("magnetic_mask", nio)
np.testing.assert_array_equal(active, [True, False])
print(nio.calc.get_property("magnetic_forces", nio)[active])
print(BFGS(SpinFilter(nio)).run(fmax=1e-4, steps=2))
print(nio.get_initial_magnetic_moments())
```

Only Ni is active in this NiO example. `SpinFilter` varies
active moments only. Set `relax_positions=True` to optimize positions as
well. The threshold then applies to both atomic force norms in eV/Å and
magnetic force norms in eV/μB.
