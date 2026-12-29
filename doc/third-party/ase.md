# Use DeePMD-kit with ASE

Attach `deepmd.calculator.DP` to an [ASE](https://ase-lib.org/) `Atoms` object to calculate energies and forces, relax a structure or run molecular dynamics. Install ASE alongside DeePMD-kit and the backend for your model.

```bash
pip install ase
```

## Calculate energy and forces

This example uses a potential trained for water. Replace `model.pt2` with your model file.

```python
from ase.build import molecule

from deepmd.calculator import DP

atoms = molecule("H2O")
atoms.calc = DP(model="model.pt2")
print(atoms.get_potential_energy())
print(atoms.get_forces())
```

The potential energy is in eV. Forces have shape `(N, 3)` in eV/Å, in the order of the `N` atoms. ASE requests a fresh calculation when the structure changes.

## Load a model

The calculator selects the backend from the model file. The same ASE calls work across backends.

| Backend                      | Example file                                 |
| ---------------------------- | -------------------------------------------- |
| PyTorch Exportable (PT-expt) | `model.pt2`, `model.pte`                     |
| PyTorch training checkpoint  | `model.pt`                                   |
| PyTorch TorchScript          | `model.pth`                                  |
| TensorFlow                   | `model.pb`                                   |
| TensorFlow 2                 | `model.savedmodeltf`                         |
| JAX                          | `model.jax`, `model.hlo`, `model.savedmodel` |
| Paddle                       | `model.json`, `model.pd`                     |

The calculator matches chemical symbols to the model's type map. For custom type names, set `type_dict` explicitly. For example, `DP(model="model.pt2", type_dict={"O": 0, "H": 1})` assigns oxygen to type 0 and hydrogen to type 1.

### Freeze a PyTorch checkpoint

For repeated calculations, use `DP(model="model.pt", freeze=True)` with a PT-expt graph checkpoint. ASE also uses PT-expt to freeze single-precision [PyTorch DPA4/SeZM energy checkpoints](../model/dpa4.md#freeze-to-pt2) without spin, zone bridging or a denoising head. For a multi-task checkpoint, select the branch with `head`.

```python
from deepmd.calculator import DP

calc = DP(model="multitask.pt", head="water", freeze=True)
```

Each call with `freeze=True` recompiles an eligible checkpoint. ASE writes `<checkpoint-stem>-ase_single.pt2` next to the checkpoint after resolving symbolic links. The log shows the output path. To reuse the export, load `DP(model="multitask-ase_single.pt2")` directly. Each calculator keeps its selected branch. The last export to the same path determines which branch the file contains.

Supported DPA4C models are compressed automatically. If compression is unavailable, ASE logs the reason and freezes the ordinary model. The default `freeze=False` loads checkpoints directly, which avoids compilation but can make repeated calculations substantially slower. Frozen files and checkpoints that require fixed-size neighbor lists ignore `freeze`.

## Evaluate structures from a file

Use an ASE-readable format that preserves the cell and boundary conditions, such as extended XYZ. Set `pbc=False` for an isolated structure or `pbc=True` for a fully periodic cell. The calculator rejects periodicity in only one or two directions.

::::{tab-set}

:::{tab-item} Stress and virial

For a periodic cell, `get_stress()` returns tensile-positive stress in eV/Å³ in the order `xx, yy, zz, yz, xz, xy`. Use `voigt=False` for a symmetric 3 × 3 matrix. The model virial is in eV. Stress is unavailable for an isolated system.

```python
from ase.io import read

from deepmd.calculator import DP

atoms = read("cell.extxyz")
atoms.calc = DP(model="model.pt2")
print(atoms.get_stress(voigt=False))
print(atoms.calc.get_property("virial", atoms))
```
:::

:::{tab-item} Multiple frames

Reuse one calculator across frames. For unrelated structures, set `neighbor_skin=0.0` to disable neighbor reuse. For batched evaluation on a GPU, see [nvalchemi](nvalchemi.md).

```python
from ase.io import iread

from deepmd.calculator import DP

calc = DP(model="model.pt2", neighbor_skin=0.0)
for index, atoms in enumerate(iread("structures.extxyz", index=":")):
    atoms.calc = calc
    print(index, atoms.get_potential_energy())
```
:::

::::

## Relax a structure

Both examples start from `cell.extxyz`. The force threshold `fmax` is in eV/Å. The optimizer returns `True` if it converges within the step limit.

::::{tab-set}

:::{tab-item} Fixed cell

```python
from ase.io import read, write
from ase.optimize import BFGS

from deepmd.calculator import DP

atoms = read("cell.extxyz")
atoms.calc = DP(model="model.pt2")
opt = BFGS(atoms, trajectory="positions.traj")
converged = opt.run(fmax=0.05, steps=100)
print(converged, atoms.get_potential_energy())
write("relaxed.extxyz", atoms)
```
:::

:::{tab-item} Variable cell

Use a fully periodic structure. `FrechetCellFilter` allows the optimizer to change both atomic positions and lattice vectors.

```python
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import LBFGS

from deepmd.calculator import DP

atoms = read("cell.extxyz")
atoms.calc = DP(model="model.pt2")
opt = LBFGS(FrechetCellFilter(atoms))
converged = opt.run(fmax=0.05, steps=100)
print(converged, atoms.get_volume(), atoms.get_stress())
write("relaxed-cell.extxyz", atoms)
```
:::

::::

## Run molecular dynamics

The examples use ASE 3.29 or later. Run this setup before each example to start from the same geometry and initialize the momenta at 300 K. The time step is 0.5 fs.

```python
import numpy as np
from ase import units
from ase.io import read
from ase.md.velocitydistribution import Stationary, thermalize_momenta

from deepmd.calculator import DP

atoms = read("cell.extxyz")
atoms.calc = DP(model="model.pt2")
thermalize_momenta(atoms, temperature_K=300, rng=np.random.default_rng(42))
Stationary(atoms)
dt = 0.5 * units.fs
```

::::{tab-set}

:::{tab-item} NVE

Velocity Verlet evolves the system at fixed volume. This example saves the trajectory and energy log every ten steps.

```python
from ase.md.verlet import VelocityVerlet

md = VelocityVerlet(
    atoms, timestep=dt, trajectory="nve.traj", logfile="nve.log", loginterval=10
)
md.run(100)
print(atoms.get_total_energy())
```
:::

:::{tab-item} Langevin NVT

The thermostat targets 300 K with a friction coefficient of 0.01 fs⁻¹.

```python
from ase.md.langevin import Langevin

md = Langevin(
    atoms,
    timestep=dt,
    temperature_K=300,
    friction=0.01 / units.fs,
    fixcm=False,
    rng=np.random.default_rng(43),
    trajectory="nvt.traj",
    loginterval=10,
)
md.run(100)
print(atoms.get_temperature())
```
:::

:::{tab-item} Isotropic NPT

Use a fully periodic cell. The barostat changes the volume while preserving the cell shape. ASE takes `pressure_au` in eV/Å³. Use `units.bar` or `units.GPa` to convert the target pressure.

```python
from ase.md.nose_hoover_chain import IsotropicMTKNPT

md = IsotropicMTKNPT(
    atoms,
    timestep=dt,
    temperature_K=300,
    pressure_au=1.0 * units.bar,
    tdamp=100 * dt,
    pdamp=1000 * dt,
    trajectory="npt.traj",
    loginterval=10,
)
md.run(100)
print(atoms.get_volume())
```
:::

::::

## Supply model-specific inputs

When a model requires additional inputs, set them in `atoms.info` before requesting energy or forces. Changing these fields triggers a fresh evaluation.

::::{tab-set}

:::{tab-item} Charge and multiplicity

`charge_spin` contains the total charge and spin multiplicity of the system. For a charge-conditioned water model, the following example compares a neutral singlet and a singly charged doublet at the same geometry.

```python
from ase.build import molecule

from deepmd.calculator import DP

atoms = molecule("H2O")
atoms.calc = DP(model="charge.pt")
for state in ([0, 1], [1, 2]):
    atoms.info["charge_spin"] = state
    print(state, atoms.get_potential_energy())
```
:::

:::{tab-item} Frame and atom parameters

Match the dimensions and units used during training. This example supplies two parameters for the frame and one for each atom.

```python
import numpy as np
from ase.build import molecule

from deepmd.calculator import DP

atoms = molecule("H2O")
atoms.calc = DP(model="parameters.pt")
atoms.info["fparam"] = np.array([1.0, 2.0])
atoms.info["aparam"] = np.full((len(atoms), 1), 0.1)
print(atoms.get_forces())
```
:::

::::

## Relax magnetic moments

A spin-aware model requires one three-component initial magnetic moment per atom. Clear any scalar initial moments before assigning vectors. `magnetic_mask` selects the atoms with active spin.

```python
from ase.build import bulk
from ase.optimize import BFGS

from deepmd.calculator import DP, SpinFilter

atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
atoms.calc = DP(model="iron.pt")
atoms.set_initial_magnetic_moments(None)
atoms.set_initial_magnetic_moments([[0.0, 0.0, 2.2]] * len(atoms))
mask = atoms.calc.get_property("magnetic_mask", atoms)
print(atoms.calc.get_property("magnetic_forces", atoms)[mask])

opt = BFGS(SpinFilter(atoms))
opt.run(fmax=0.01, steps=100)
print(atoms.get_initial_magnetic_moments())
```

`SpinFilter(atoms)` relaxes only the active moments. Use `SpinFilter(atoms, relax_positions=True)` to relax positions and moments together at fixed cell. The threshold applies to magnetic forces in eV per model spin unit and, for joint relaxation, to atomic forces in eV/Å.

## Choose a neighbor search

Start with the default `auto` search. For repeated steps on the same structure, keep the default `neighbor_skin=1.0` Å. Supported searches can reuse candidates while evaluating interactions at the model's exact cutoff.

| Model input                        | Calculator option       | Choices                                       |
| ---------------------------------- | ----------------------- | --------------------------------------------- |
| PT-expt graph model                | `neighbor_graph_method` | `auto`, `vesin`, `nv`, `cell`, `ase`, `dense` |
| Unfrozen PyTorch DPA4/SeZM         | `neighbor_graph_method` | `auto`, `vesin`, `nv`                         |
| PyTorch models with neighbor lists | `nlist_backend`         | `auto`, `native`, `vesin`, `nv`               |

Choose one option for your model. For example, `DP(model="model.pt2", neighbor_graph_method="vesin")` selects Vesin for a graph model. For PT-expt graph models, including DPA4/SeZM `.pt2` files, `auto` prefers Vesin for a single frame on CUDA and the native cell search on CPU when available. The `dense` search also includes all neighbors within the cutoff but uses quadratic memory.

See [neighbor search options](../inference/python.md#choosing-a-neighbor-search) for optional dependencies and [environment variables](../env.md) for runtime settings.
