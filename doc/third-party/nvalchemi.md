# Run a batch of simulations with nvalchemi

Use the [NVIDIA ALCHEMI Toolkit](https://github.com/NVIDIA/nvalchemi-toolkit)
to evolve several systems together. They may have different atom counts.
Use [Python 3.13 or 3.14](../install/easy-install.md) on Linux or
Apple Silicon. Check that wheels for the toolkit and its operators are
available for your platform. For NVIDIA GPU simulations,
[build DeePMD-kit with CUDA-enabled PyTorch](../install/install-from-source.md#cuda-requirements-for-pytorch)
to include the GPU neighbor conversion operator. Then install the full
toolkit and ASE in the same environment.

```bash
python -m pip install 'deepmd-kit[nvalchemi]' ase
```

Use an energy model with a [full neighborhood](../freeze/freeze.md#choose-the-neighborhood).
For a model that can use either neighborhood, the portable file must
specify the full neighborhood. Without that declaration the saved neighbor
limits apply.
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
neighbors after editing a cell or moving atoms by hand. On a GPU, update
atomic numbers, charge or spin with PyTorch operations. After an external
write, replace the corresponding tensor so the wrapper sees the change.

```{include} ../../skills/deepmd-simulation/references/nvalchemi.md
---
start-after: <!-- nvalchemi-dynamics -->
end-before: <!-- /nvalchemi-dynamics -->
---
```

```{include} ../../skills/deepmd-simulation/references/nvalchemi.md
---
start-after: <!-- nvalchemi-domains -->
end-before: <!-- /nvalchemi-domains -->
---
```

## Choose the potential and extra inputs

To reuse a PyTorch-backed `DeepPot` instance, pass it directly to
`DeePMDModelWrapper`. The wrapper keeps its device, weights and selected
head. Use the two objects serially and close the wrapper first.

The wrapper also accepts a training checkpoint, portable `.dp` weights,
a `.pte` program or an in-memory model. Use `head` for a
multi-task checkpoint. With `freeze=True` and a checkpoint or `.dp` file,
successful setup writes `<stem>-nvalchemi_single.pt2` next to the resolved source.
Each export from the same source replaces this file, even when the
selected head changes. Existing wrappers keep their private copies.
Save separate files to reuse several heads without recompiling.
Eligible DPA4C models use compression automatically. For a live model
the export stays private.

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
