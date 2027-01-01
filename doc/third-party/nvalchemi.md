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
Use the frozen DPA4C Nano model `model.pt2` and the two periodic water
frames in `datasets/water/tiny/`.

For your own simulations, replace the NumPy load below with an ASE-readable
trajectory such as `ase.io.read("nve.traj", index=":")` containing periodic
frames in Å. Preserve lattice vectors and periodicity. Group isolated
structures in a separate batch. Long-range models require three periodic
directions or none.

Choose the same device type as the compiled model. Use `"cpu"` for a CPU
export or a CUDA device such as `"cuda:0"` for a GPU export. Fill the batch
with the same set of input fields for every frame.

```python
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from nvalchemi.data import AtomicData, Batch
from nvalchemi.neighbors import compute_neighbors

from deepmd.integrations.nvalchemi import DeePMDModelWrapper

device = "cpu"
system = Path("datasets/water/tiny")
coords = np.load(system / "set.000/coord.npy").reshape(2, -1, 3)
cells = np.load(system / "set.000/box.npy").astype(float).reshape(2, 3, 3)
types = np.loadtxt(system / "type.raw", dtype=int)
symbols = np.asarray((system / "type_map.raw").read_text().split())[types].tolist()
samples = [
    AtomicData.from_atoms(
        Atoms(symbols, positions=x, cell=h, pbc=True),
        device=device,
        dtype=torch.float64,
    )
    for x, h in zip(coords, cells, strict=True)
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

For the two water frames, expect two energies and two blocks of 192
force vectors. Compare the first energy, all 192 forces and the stress
against [Python inference](../inference/python.md) or [ASE](ase.md) using
the same model.
The wrapper maps atomic numbers
to model indices using chemical symbols. For custom type names, pass
`atomic_number_to_type={8: 0, 1: 1}` if the model uses type 0 for oxygen
and type 1 for hydrogen.

A stress request requires a cell in each system. For any frame with a
periodic axis, the three-dimensional cell volume must be finite and
nonzero. A nonperiodic frame with a supplied cell returns zero stress.
For isolated molecules loaded by `AtomicData.from_atoms`, omit
`compute_stress=True`. Recompute neighbors after editing a cell or
moving atoms by hand. On a GPU, edit atomic numbers, charge, spin, cells
and periodicity flags with PyTorch operations. After an external write,
replace the corresponding tensor to trigger validation.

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
multi-task checkpoint. Eligible DPA4C models use compression automatically.

With `freeze=True`, an eligible checkpoint or portable model file produces
`<stem>-nvalchemi_single.pt2` beside the input path. For example,
`job/multi.pt` produces `job/multi-nvalchemi_single.pt2` even if the input
is a symbolic link to a checkpoint elsewhere. A repeat export replaces
the file. Export fails if the input, output or active log paths refer
to the same file, including through links. Save separate files to reuse several
heads. Existing wrappers keep their original selection. An in-memory
model creates no shared file.

Supply model-specific values before computing neighbors or starting MD.
Use the widths and units from training.

| Input                   | How to supply it                                                                                                                         |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Charge and multiplicity | Set `default_charge_spin=(0, 1)` for a neutral singlet, or provide one `batch.charge` and `batch.spin` value per frame.                  |
| Frame parameters        | Use `default_fparam` for shared values or `batch.fparam` for one row per frame.                                                          |
| Atom parameters         | Use `default_aparam` for shared values or `batch.aparam` for one row per atom.                                                           |
| Native magnetic moments | Supply `batch.magnetic_moments` with shape `(N, 3)` in μB. Use the returned `magnetic_mask` to select active `magnetic_forces` in eV/μB. |

For fixed charge tables, use the stored state. Omit `batch.charge`,
`batch.spin` and `default_charge_spin` even when their values match.

Override the batch field names with `fparam_key` and `aparam_key`. For a
nonmagnetic model with descriptor weights, call `model.compute_embeddings(batch)`
after building neighbors. Read the per-atom vectors from `batch.node_embeddings`
and their per-system sums from `batch.graph_embeddings`.

## Include D3 dispersion

```{include} ../../skills/deepmd-simulation/references/nvalchemi.md
---
start-after: <!-- nvalchemi-d3 -->
end-before: <!-- /nvalchemi-d3 -->
---
```
