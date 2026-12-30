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
atoms.calc = DP(model="model.pt2")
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

## Advance two steps at constant energy

Initialize velocities at 300 K, remove center-of-mass motion and use a
0.5 fs step. Choose fresh output paths for each run.

```python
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

Check `nve.log` and `nve.traj` for the initial state and two steps.
Use total energy, including kinetic energy, to check drift over longer
NVE runs with progressively smaller time steps. To evaluate saved
configurations, reuse the calculator on each frame.

```python
from ase.io import iread

for index, frame in enumerate(iread("nve.traj", index=":")):
    frame.calc = atoms.calc
    print(index, frame.get_potential_energy())
```

For temperature or pressure control, choose one integrator below in
place of Velocity Verlet. Start from the checked structure with the
initialized velocities and time step above. Langevin friction is in
inverse time. Isotropic NPT requires a fully periodic structure and
pressure in eV/Å³. Here the target pressure is 1 bar.

```python
from ase.md.langevin import Langevin

with Langevin(
    atoms, timestep=dt, temperature_K=300, friction=0.01 / units.fs, fixcm=False
) as md:
    md.run(2)
```

```python
from ase.md.nose_hoover_chain import IsotropicMTKNPT

with IsotropicMTKNPT(
    atoms,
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
result. To vary the cell as well, pass `FrechetCellFilter(atoms)` from
`ase.filters` in place of `atoms` for a fully periodic structure.

```python
from ase.optimize import BFGS

opt = BFGS(atoms, trajectory="positions.traj")
print(opt.run(fmax=0.05, steps=2))
```

## Choose the model and conditions

- A checkpoint such as `DP(model="multi.pt", head="water")` runs directly.
  For repeated single-process calculations, `freeze=True` on an eligible
  full-neighborhood checkpoint writes `multi-ase_single.pt2` beside it.
  Eligible DPA4C models use automatic compression. Another export replaces
  that file, even for a different head. Reuse the file directly or choose
  distinct output paths with `dp skills read deepmd-freeze`.
- To reuse a configured `DeepPot`, pass `DP(model=potential)` and keep
  `potential` open. Set the device, head and neighbor search on that
  predictor. For a path, set `DEVICE` before starting Python, for example
  `DEVICE=cuda:0` for a compatible export on the first visible GPU.
- Leave neighbor search on `"auto"` initially. For full neighborhoods
  `neighbor_graph_method` also accepts `"vesin"`, `"nv"`, `"cell"`,
  `"ase"` or `"dense"`. For bounded neighborhoods use `nlist_backend`
  with `"native"`, `"vesin"` or `"nv"`. The default `neighbor_skin=1.0` Å
  permits candidate reuse where supported. For unrelated structures use
  `neighbor_skin=0.0`. The model cutoff remains unchanged.

Provide only the inputs your model uses. Set `atoms.info["charge_spin"]`
to the total charge and spin multiplicity, e.g. `[0, 1]` for a neutral
singlet. Use `atoms.info["fparam"]` for a frame vector and
`atoms.info["aparam"]` for an array with one row per atom. Match training
widths and units. ASE initial atomic charges do not set the frame charge.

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
print(nio.calc.get_property("magnetic_forces", nio)[active])
print(BFGS(SpinFilter(nio)).run(fmax=1e-4, steps=2))
print(nio.get_initial_magnetic_moments())
```

Check that only Ni contributes a magnetic force. `SpinFilter` varies
active moments only. Set `relax_positions=True` to optimize positions as
well. The threshold then applies to both atomic force norms in eV/Å and
magnetic force norms in eV/μB.
