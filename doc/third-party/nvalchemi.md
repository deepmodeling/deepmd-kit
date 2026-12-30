# Run a batch of simulations with nvalchemi

Use the [NVIDIA ALCHEMI Toolkit](https://github.com/NVIDIA/nvalchemi-toolkit)
to evolve several systems together. They may have different atom counts.
Install the toolkit and ASE in your DeePMD-kit environment on Linux or Apple
Silicon with Python 3.11–3.14.

```bash
python -m pip install 'deepmd-kit[nvalchemi]' ase
```

Use an energy model with a [full neighborhood](../freeze/freeze.md#choose-the-neighborhood).
For potentials with bounded neighborhoods, use [ASE](ase.md) or
[LAMMPS](lammps-command.md).

## Check a batch before moving the atoms

Continue in the `water` directory of the {doc}`quick start <../getting-started/quick_start>`.
Use the frozen DPA4C Nano model `model.pt2` and the
[ASE trajectory](ase.md#run-two-nve-steps) `nve.traj`. It contains the
initial water cell and the configurations after each of two NVE steps.

For your own simulations, replace `nve.traj` with an ASE-readable file
containing periodic frames in Å. Preserve lattice vectors and periodicity.
Group isolated structures in a separate batch. Long-range models require
three periodic directions or none.

Choose the same device type as the compiled model. Use `"cpu"` for a CPU
export or a CUDA device such as `"cuda:0"` for a GPU export. Fill the batch
with the same set of input fields for every frame.

```python
import torch
from ase.io import read
from nvalchemi.data import AtomicData, Batch
from nvalchemi.neighbors import compute_neighbors

from deepmd.integrations.nvalchemi import DeePMDModelWrapper

device = "cpu"
frames = read("nve.traj", index=":")
samples = [
    AtomicData.from_atoms(frame, device=device, dtype=torch.float64) for frame in frames
]
batch = Batch.from_data_list(samples)

with DeePMDModelWrapper("model.pt2", device=device, compute_stress=True) as model:
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    result = model(batch)
    forces = result["forces"].split(batch.num_nodes_list)
    print(result["energy"].flatten().tolist())
    print(forces[0][0], result["stress"][0])
```

For $B$ frames with $N$ atoms in total, the model returns

| Output   | Shape       | Meaning                                                   |
| -------- | ----------- | --------------------------------------------------------- |
| `energy` | `(B, 1)`    | Total potential energy of each frame in eV                |
| `forces` | `(N, 3)`    | Forces in eV/Å, concatenated in frame and atom order      |
| `stress` | `(B, 3, 3)` | Symmetric tensile-positive stress in eV/Å³ when requested |

For the water trajectory, expect three energies and three blocks of 192
force vectors. Compare the first energy, first force and stress against
the [ASE calculation](ase.md) on `frames[0]` using the same model.
The wrapper maps atomic numbers
to model indices using chemical symbols. For custom type names, pass
`atomic_number_to_type={8: 0, 1: 1}` if the model uses type 0 for oxygen
and type 1 for hydrogen.

A stress request requires a cell in each system. A nonperiodic frame
with a supplied cell returns zero stress. For isolated molecules loaded
by `AtomicData.from_atoms`, omit `compute_stress=True`. Recompute
neighbors after editing a cell or moving atoms by hand.

## Integrate the batch

Use the batch above. Initialize velocities independently for each system
at 300 K. The integrator updates the batch in place. The model's hooks
update neighbor lists before force evaluations. A 1 Å neighbor skin permits
candidate reuse at fixed volume.

```python
from nvalchemi.dynamics import NVE, initialize_velocities

temperature = batch.positions.new_full((batch.num_graphs,), 300.0)
initialize_velocities(
    batch.velocities, batch.atomic_masses, temperature, batch.batch_idx
)
with DeePMDModelWrapper("model.pt2", device=device, neighbor_skin=1.0) as model:
    md = NVE(model, dt=0.5, hooks=model.make_neighbor_hooks())
    md.run(batch, n_steps=2)
    print(batch.energy.flatten().tolist())
```

The time step is in fs. Check that the printed potential energies are
finite and in frame order. To test conservation over a longer NVE run,
include kinetic energy. To maintain temperature, use `NVTLangevin` with
`temperature=temperature` in K and `friction=0.01` in fs⁻¹. For `NPT`,
use periodic systems, enable `compute_stress` and keep `neighbor_skin=0.0`.
Specify pressure in eV/Å³, positive for compression, and thermostat and
barostat times in fs.

## Relax each structure

Rebuild the batch from the starting structures to avoid continuing from
the dynamics run. The FIRE2 optimizer tests each system for convergence
against a maximum force in eV/Å. A step limit alone does not establish
convergence.

```python
from nvalchemi.dynamics import ConvergenceHook, FIRE2

batch = Batch.from_data_list(samples)
with DeePMDModelWrapper("model.pt2", device=device) as model:
    optimizer = FIRE2(
        model,
        dt=0.2,
        hooks=model.make_neighbor_hooks(),
        convergence_hook=ConvergenceHook.from_fmax(0.05),
    )
    optimizer.run(batch, n_steps=2)
    print(batch.positions[0])
```

To relax cells as well, use `LBFGSVariableCell` with periodic cells and
stress enabled. Use `FusedStage` to let individual systems enter a
subsequent dynamics stage as they converge. Supply the model's neighbor
hooks to the combined workflow.

## Choose the potential and extra inputs

To reuse a PyTorch-backed `DeepPot` instance, pass it directly to
`DeePMDModelWrapper`. The wrapper keeps its device, weights and selected
head. Use the two objects serially and close the wrapper first.

The wrapper also accepts a training checkpoint, portable `.dp` weights,
a `.pte` program or an in-memory model. Use `head` for a
multi-task checkpoint. With `freeze=True`, loading a checkpoint or `.dp`
file writes `<stem>-nvalchemi_single.pt2` next to the resolved source.
Reuse this file directly to avoid compiling again. Eligible DPA4C models
use compression automatically. For a live model the export stays private.

Supply model-specific values before computing neighbors or starting MD.
Use the widths and units from training.

| Input                   | How to supply it                                                                                                                         |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Charge and multiplicity | Set `default_charge_spin=(0, 1)` for a neutral singlet, or provide one `batch.charge` and `batch.spin` value per frame.                  |
| Frame parameters        | Use `default_fparam` for shared values or `batch.fparam` for one row per frame.                                                          |
| Atom parameters         | Use `default_aparam` for shared values or `batch.aparam` for one row per atom.                                                           |
| Native magnetic moments | Supply `batch.magnetic_moments` with shape `(N, 3)` in μB. Use the returned `magnetic_mask` to select active `magnetic_forces` in eV/μB. |

Override the batch field names with `fparam_key` and `aparam_key`. For a
nonmagnetic model with descriptor weights, call `model.compute_embeddings(batch)`
after building neighbors. Read the per-atom vectors from `batch.node_embeddings`
and their per-system sums from `batch.graph_embeddings`.

## Include D3 dispersion

Add dispersion only if it is absent from the training targets. Configure a
`DFTD3ModelWrapper` with the damping parameters of the reference functional
and the desired cutoff. On the model device, combine the potentials with
`potential = model + d3.to(model.device)`. Use `potential.make_neighbor_hooks()`
so the integrator covers both cutoffs. To run offline, supply the toolkit's
parameter table via `param_file` and set `auto_download=False`.
