# Molecular dynamics with nvalchemi

[NVIDIA ALCHEMI Toolkit](https://github.com/NVIDIA/nvalchemi-toolkit) evaluates energies and forces, runs molecular dynamics and relaxes structures. Systems in a batch can have different numbers of atoms.

## Installation and models

Install DeePMD-kit with PyTorch support on Linux or Apple Silicon. Use Python 3.11–3.14, `nvalchemi-toolkit>=0.3.0` and `nvalchemi-toolkit-ops>=0.6.0`.

```bash
pip install 'deepmd-kit[torch,nvalchemi]' ase
```

The default installation targets CUDA 13 (NVIDIA driver R580+). On CUDA 12 drivers (R525–R575), install with `uv pip install --torch-backend=cu126 'deepmd-kit[torch,nvalchemi]' 'warp-lang<1.18' ase`, or use a `+cu12` wheel from NVIDIA Warp GitHub Releases.

Use a PyTorch Exportable (PT-expt) energy model with graph input. For a supported PyTorch DPA4/SeZM checkpoint, [freeze it to `.pt2`](../model/dpa4.md#freeze-to-pt2) first. For models that require fixed-size neighbor lists, use [ASE](ase.md) or [LAMMPS](lammps-command.md).

| Model source            | How to load it                                                                        |
| ----------------------- | ------------------------------------------------------------------------------------- |
| Frozen model            | `DeePMDModelWrapper("model.pt2", device="cuda")` or `DeePMDModelWrapper("model.pte")` |
| Training checkpoint     | `DeePMDModelWrapper.from_checkpoint("model.pt", freeze=True)`                         |
| Multi-task checkpoint   | `DeePMDModelWrapper("multitask.pt", head="water", freeze=True)`                       |
| Portable weights        | `DeePMDModelWrapper("model.dp")`                                                      |
| In-memory PT-expt model | `DeePMDModelWrapper(model)`                                                           |

Use `freeze=True` to compile a checkpoint for repeated evaluations. Replace `water` with the branch name in your checkpoint. Select a CPU with `device="cpu"` or a specific GPU with `device="cuda:1"`. A `.pt2` file requires the device type used at freeze time.

For a `.pt` or `.dp` file, `freeze=True` writes `<model-stem>-nvalchemi_single.pt2` next to the source file after resolving symbolic links. The log shows the output path. Pass that file directly to reuse the export. Freezing an in-memory model keeps the export private to the wrapper.

Supported DPA4C models are compressed automatically. The default `freeze=False` loads checkpoints directly and warns for `.pt` checkpoints, which avoids compilation overhead but can make repeated evaluations substantially slower. Frozen `.pt2` and `.pte` files ignore `freeze`.

The wrapper matches element symbols automatically. For custom type names, map atomic numbers to zero-based model type indices. For example, `atomic_number_to_type={8: 0, 1: 1}` assigns oxygen to type 0 and hydrogen to type 1.

## Evaluate one structure or a batch

The examples use `model.pt2` and an ASE-readable file named `structures.extxyz`. The file may contain one or more frames. Group periodic and isolated structures into separate batches and supply the same input fields in every frame.

Run this setup once, then choose an example. Each example builds its own batch from the input frames.

```python
import torch
from ase.io import read
from nvalchemi.data import AtomicData, Batch
from nvalchemi.neighbors import compute_neighbors

from deepmd.nvalchemi import DeePMDModelWrapper

device = "cuda"
frames = read("structures.extxyz", index=":")


def make_batch(model, structures):
    samples = [AtomicData.from_atoms(a, device=model.device) for a in structures]
    return Batch.from_data_list(samples)
```

Call `compute_neighbors` before a single-point evaluation and after any manual change to positions or cells. Long-range models require full periodicity or no periodicity.

::::{tab-set}

:::{tab-item} Energy and forces

For `B` systems with `N` atoms in total, `energy` has shape `(B, 1)` in eV and `forces` has shape `(N, 3)` in eV/Å. Split the forces by atom count to recover the original order in each frame. Pass `frames[:1]` to evaluate only the first structure.

```python
with DeePMDModelWrapper("model.pt2", device=device) as model:
    batch = make_batch(model, frames)
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    result = model(batch)
    forces = result["forces"].split(batch.num_nodes_list)
    print(result["energy"].flatten().tolist())
    print(forces[0])
```
:::

:::{tab-item} Stress

Set `compute_stress=True` for tensile-positive stress of shape `(B, 3, 3)` in eV/Å³. Stress requires a cell for each frame. A nonperiodic frame with a supplied cell returns zero stress.

```python
with DeePMDModelWrapper("model.pt2", device=device, compute_stress=True) as model:
    batch = make_batch(model, frames)
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    print(model(batch)["stress"])
```
:::

:::{tab-item} Embeddings

For a nonmagnetic model with descriptor weights, `compute_embeddings` adds one descriptor per atom and its sum over each system to the batch.

```python
with DeePMDModelWrapper("model.pt2", device=device) as model:
    batch = make_batch(model, frames)
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    model.compute_embeddings(batch)
    print(batch.node_embeddings.shape, batch.graph_embeddings.shape)
```
:::

::::

## Run molecular dynamics

Pass `model.make_neighbor_hooks()` to the integrator or optimizer to update neighbors before each force evaluation. Each run updates its batch in place.

The NVE, NVT and NPT examples use this helper to initialize velocities. It assigns one temperature in K to each system.

```python
from nvalchemi.dynamics import initialize_velocities


def thermal_batch(model, low=300.0, high=300.0):
    batch = make_batch(model, frames)
    temperature = torch.linspace(
        low, high, batch.num_graphs, device=batch.device, dtype=batch.positions.dtype
    )
    initialize_velocities(
        batch.velocities, batch.atomic_masses, temperature, batch.batch_idx
    )
    return batch, temperature
```

::::{tab-set}

:::{tab-item} NVE

Initialize velocities at 300 K and run 100 steps of 0.5 fs at fixed volume. A 1 Å skin allows the integrator to reuse neighbors between steps.

```python
from nvalchemi.dynamics import NVE

with DeePMDModelWrapper("model.pt2", device=device, neighbor_skin=1.0) as model:
    batch, _ = thermal_batch(model)
    md = NVE(model, dt=0.5, hooks=model.make_neighbor_hooks())
    md.run(batch, n_steps=100)
    print(batch.energy.flatten().tolist())
```
:::

:::{tab-item} Langevin NVT

The target temperatures range from 250 to 350 K in frame order. Set both endpoints to the same value for a common temperature. The Langevin friction is in fs⁻¹. The logging hook writes energy, temperature and maximum force to `nvt.csv` every ten steps.

```python
from nvalchemi.dynamics import NVTLangevin
from nvalchemi.dynamics.hooks import LoggingHook

with DeePMDModelWrapper("model.pt2", device=device, neighbor_skin=1.0) as model:
    batch, temperature = thermal_batch(model, 250.0, 350.0)
    log = LoggingHook(backend="csv", log_path="nvt.csv", frequency=10)
    md = NVTLangevin(
        model,
        dt=0.5,
        temperature=temperature,
        friction=0.01,
        hooks=[*model.make_neighbor_hooks(), log],
    )
    md.run(batch, n_steps=100)
```
:::

:::{tab-item} NPT

Use fully periodic cells, enable stress and leave the neighbor skin at zero. Pressure is in eV/Å³ with positive compression. Thermostat and barostat times are in fs. This example prints the final volumes in Å³.

```python
from nvalchemi.dynamics import NPT

with DeePMDModelWrapper("model.pt2", device=device, compute_stress=True) as model:
    batch, temperature = thermal_batch(model)
    md = NPT(
        model,
        dt=0.5,
        temperature=temperature,
        pressure=0.0,
        thermostat_time=100.0,
        barostat_time=1000.0,
        hooks=model.make_neighbor_hooks(),
    )
    md.run(batch, n_steps=100)
    print(torch.linalg.det(batch.cell).abs().tolist())
```
:::

::::

## Relax structures

Use the same setup as for single-point evaluation. For variable-cell relaxation and NPT, supply fully periodic cells and enable stress.

::::{tab-set}

:::{tab-item} Fixed cell

FIRE2 relaxes atomic positions until convergence or the step limit. The maximum force threshold is in eV/Å.

```python
from nvalchemi.dynamics import ConvergenceHook, FIRE2

with DeePMDModelWrapper("model.pt2", device=device) as model:
    batch = make_batch(model, frames)
    opt = FIRE2(
        model,
        dt=0.2,
        hooks=model.make_neighbor_hooks(),
        convergence_hook=ConvergenceHook.from_fmax(0.05),
    )
    opt.run(batch, n_steps=100)
```
:::

:::{tab-item} Variable cell

L-BFGS relaxes positions and cells. Save the final structures in the original frame order with ASE.

```python
from ase import Atoms
from ase.io import write
from nvalchemi.dynamics import ConvergenceHook, LBFGSVariableCell

with DeePMDModelWrapper("model.pt2", device=device, compute_stress=True) as model:
    batch = make_batch(model, frames)
    opt = LBFGSVariableCell(
        model,
        hooks=model.make_neighbor_hooks(),
        convergence_hook=ConvergenceHook.from_fmax(0.05),
    )
    opt.run(batch, n_steps=100)
    positions = batch.positions.cpu().split(batch.num_nodes_list)
    relaxed = [
        Atoms(a.symbols, positions=x.numpy(), cell=h.numpy(), pbc=a.pbc)
        for a, x, h in zip(frames, positions, batch.cell.cpu(), strict=True)
    ]
    write("relaxed.extxyz", relaxed)
```
:::

:::{tab-item} FIRE2 → NVT → NPT

`FusedStage` lets each system advance independently from FIRE2 to Langevin NVT and then NPT. Each stage has a limit of 50 steps. A final status of `3` indicates that the system has completed all three stages.

```python
from nvalchemi.dynamics import ConvergenceHook, FIRE2, FusedStage, NPT, NVTLangevin

with DeePMDModelWrapper("model.pt2", device=device, compute_stress=True) as model:
    batch = make_batch(model, frames)
    relax = FIRE2(
        model, dt=0.2, n_steps=50, convergence_hook=ConvergenceHook.from_fmax(0.05)
    )
    nvt = NVTLangevin(model, dt=0.5, temperature=300.0, friction=0.01, n_steps=50)
    npt = NPT(
        model,
        dt=0.5,
        temperature=300.0,
        pressure=0.0,
        thermostat_time=100.0,
        barostat_time=1000.0,
        n_steps=50,
    )
    workflow = FusedStage(
        [(0, relax), (1, nvt), (2, npt)], hooks=model.make_neighbor_hooks()
    )
    workflow.run(batch, n_steps=150)
    print(batch.status.flatten().tolist())
```
:::

::::

## Supply model-specific inputs

Choose a checkpoint trained with the corresponding inputs. The frame-level spin multiplicity and the per-atom magnetic moments are separate inputs.

::::{tab-set}

:::{tab-item} Charge and multiplicity

`default_charge_spin=(0, 1)` selects a neutral singlet. Per-frame `charge` and `spin` tensors override the defaults. This example evaluates the same geometry as a neutral singlet and a singly charged doublet.

```python
with DeePMDModelWrapper(
    "charge.pt", device=device, default_charge_spin=(0, 1)
) as model:
    batch = make_batch(model, [frames[0], frames[0]])
    batch.charge = batch.positions.new_tensor([[0], [1]])
    batch.spin = batch.positions.new_tensor([[1], [2]])
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    print(model(batch)["energy"])
```

When loading structures from ASE, `AtomicData.from_atoms` reads the total charge from `atoms.info["charge"]`. Set `batch.spin` explicitly for multiplicities.
:::

:::{tab-item} Frame and atom parameters

Match the parameter widths and units used in training. This model takes two values per frame and one per atom. The batch fields `state` and `site` override the shared defaults. Omit `fparam_key` and `aparam_key` to use the standard field names `fparam` and `aparam`.

```python
with DeePMDModelWrapper(
    "parameters.pt",
    device=device,
    fparam_key="state",
    aparam_key="site",
    default_fparam=[1.0, 2.0],
    default_aparam=[0.1],
) as model:
    batch = make_batch(model, frames)
    batch.state = batch.positions.new_tensor([[3.0, 4.0]] * batch.num_graphs)
    values = [batch.positions.new_full((n, 1), 0.3) for n in batch.num_nodes_list]
    batch.add_key("site", values, level="node")
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    print(model(batch)["energy"])
```
:::

:::{tab-item} Magnetic moments

A native-spin potential takes one three-component magnetic moment per atom. Here each frame in `magnetic.extxyz` carries a `magnetic_moments` array of shape `(N, 3)`. The Boolean `magnetic_mask` marks atoms with active spin.

```python
with DeePMDModelWrapper("spin.pt", device=device) as model:
    magnetic = read("magnetic.extxyz", index=":")
    batch = make_batch(model, magnetic)
    moments = [
        batch.positions.new_tensor(a.arrays["magnetic_moments"]) for a in magnetic
    ]
    batch.add_key("magnetic_moments", moments, level="node")
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    result = model(batch)
    print(result["magnetic_forces"][result["magnetic_mask"]])
```
:::

::::

## Add DFT-D3(BJ) dispersion

Add dispersion only when the potential does not already include it. Choose damping parameters for the reference functional. The combined model's neighbor hooks cover both cutoffs.

```python
from nvalchemi.hooks import HookContext
from nvalchemi.models.dftd3 import DFTD3ModelWrapper

with DeePMDModelWrapper("model.pt2", device=device) as model:
    d3 = DFTD3ModelWrapper(a1=0.4289, a2=4.4407, s8=0.7875, cutoff=15.0)
    potential = model + d3.to(model.device)
    batch = make_batch(model, frames)
    context = HookContext(batch=batch, model=potential)
    for hook in potential.make_neighbor_hooks():
        hook(context, hook.stage)
    print(potential(batch)["energy"])
```

For dynamics, pass `potential` and `hooks=potential.make_neighbor_hooks()` to the integrator. The toolkit downloads the DFT-D3 tables on first use. For offline runs, pass `param_file="dftd3_parameters.pt", auto_download=False` to `DFTD3ModelWrapper`.
