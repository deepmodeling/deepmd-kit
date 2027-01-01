# Run batched simulations with NVALCHEMI

Use NVIDIA ALCHEMI Toolkit for systems that can have different numbers
of atoms. Use an energy model that includes every eligible neighbor
within the cutoff, such as DPA4C. If the model caps the neighbor count,
use ASE or LAMMPS. See `dp skills read deepmd-simulation references/ase.md`
or `dp skills read lammps-deepmd`.

Use a DeePMD-kit environment with Python 3.13 or 3.14 on Linux or Apple
Silicon. Check wheel availability for the toolkit and its operators.
For NVIDIA GPU runs, first build DeePMD-kit against CUDA-enabled
PyTorch as in `dp skills read deepmd-install references/packages.md`.
The neighbor operators alone do not provide `nvalchemi.data`.

```sh
python -m pip install 'deepmd-kit[nvalchemi]' ase
```

## Check a packed batch

Start in `water/` with `model.pt2` and `water-check.npz` from
`dp skills read deepmd-simulation`. Run the Python blocks in one session.
Use `device="cpu"` for the CPU example. For a compatible NVIDIA GPU export,
choose a visible GPU such as `"cuda:0"` for both data and model.

```python
import numpy as np
import torch
from ase import Atoms
from deepmd.integrations.nvalchemi import DeePMDModelWrapper
from nvalchemi.data import AtomicData, Batch
from nvalchemi.neighbors import compute_neighbors

device = "cpu"
with np.load("water-check.npz") as ref:
    samples = [
        AtomicData.from_atoms(
            Atoms(ref["symbols"].tolist(), positions=x, cell=h, pbc=True),
            device=device,
            dtype=torch.float64,
        )
        for x, h in zip(ref["xyz"], ref["cell"], strict=True)
    ]
    expected = {
        "energy": ref["energy"][:, None],
        "forces": ref["forces"].reshape(-1, 3),
        "stress": ref["stress"],
    }
batch = Batch.from_data_list(samples)
with DeePMDModelWrapper("model.pt2", device=device, compute_stress=True) as model:
    print(model.device, batch.positions.device)
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    result = model(batch)
    for key, atol in [("energy", 1e-4), ("forces", 1e-5), ("stress", 1e-7)]:
        value = result[key].cpu().numpy()
        print(key, value.shape, value[0])
        np.testing.assert_allclose(
            value, expected[key], rtol=0, atol=atol, equal_nan=False
        )
    forces = result["forces"].split(batch.num_nodes_list)
    print([len(f) for f in forces])
```

For `B` frames containing `N` atoms in total, expect the following.

| Result   | Shape       | Meaning                                                   |
| -------- | ----------- | --------------------------------------------------------- |
| `energy` | `(B, 1)`    | Potential energy of each frame in eV                      |
| `forces` | `(N, 3)`    | Forces in eV/Å in frame then atom order                   |
| `stress` | `(B, 3, 3)` | Symmetric tensile-positive stress in eV/Å³ when requested |

The two force blocks each contain 192 vectors. For a trajectory of your
own, use `ase.io.read("nve.traj", index=":")` and convert each frame with
`AtomicData.from_atoms`. Keep positions and lattice vectors in Å. Use
consistent fields across systems. Group isolated molecules separately
and omit `compute_stress=True` when there is no cell. A nonperiodic
system with a supplied cell returns zero stress. For stress on any frame
with a periodic axis, supply a cell with finite, nonzero volume. Use fully
periodic or fully open systems for long-range models.

Keep a full matrix neighbor list with both directions of each pair.
The model's neighbor configuration supplies the correct cutoff and
format. Recompute neighbors after editing positions or cells by hand.
For periodic systems retain the cell and matching image shifts.

If the wrapper reports a missing neighbor conversion operator, run
the registration check in `dp skills read deepmd-install references/diagnostics.md`.
For `nv_matrix_to_canonical_into`, expect `True` on your device.

<!-- nvalchemi-dynamics -->

## Integrate or relax the batch

For NVE dynamics, initialize velocities at 300 K and take two 0.5 fs steps.
The integrator updates the batch in place. The hooks maintain neighbor
lists, with an optional 1 Å skin for reuse at fixed volume.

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
    assert torch.isfinite(batch.energy).all() and torch.isfinite(batch.positions).all()
```

Check total energy including kinetic energy for conservation over longer
runs. For temperature control, use `NVTLangevin` with `temperature=temperature`
in K and `friction=0.01` in fs⁻¹. For `NPT`, use fully periodic frames,
`compute_stress=True` and `neighbor_skin=0.0`. Provide temperature in K,
pressure in eV/Å³ (positive for compression), and `thermostat_time` and
`barostat_time` in fs.

For a fixed-cell relaxation, repack the starting structures. FIRE2 tests
the maximum force in eV/Å for each structure. Reaching the step limit
alone does not establish convergence.

```python
from nvalchemi.dynamics import ConvergenceHook, FIRE2

batch = Batch.from_data_list(samples)
with DeePMDModelWrapper("model.pt2", device=device) as model:
    opt = FIRE2(
        model,
        dt=0.2,
        hooks=model.make_neighbor_hooks(),
        convergence_hook=ConvergenceHook.from_fmax(0.05),
    )
    opt.run(batch, n_steps=2)
    print(batch.positions[0])
```

For periodic variable-cell relaxation use `LBFGSVariableCell` with stress
enabled. To let systems proceed to dynamics as they converge, combine
stages in `FusedStage` and pass the model's neighbor hooks to that workflow.

<!-- /nvalchemi-dynamics -->

<!-- nvalchemi-domains -->

## Split one periodic system across GPUs

Use one PyTorch process per GPU and a one-dimensional device mesh. Keep
the total atom count fixed for the lifetime of the distributed model.
Choose a short-range potential with a full neighborhood. For multi-hop models,
load the uncompressed checkpoint with `freeze=False` so nvalchemi can
exchange features between layers. A frozen program can run on spatial
domains when it needs no intermediate exchange.

In each process, set the local CUDA device before loading the model.
With an initialized NCCL process group, a wrapper named `model` and a
one-frame `batch` on rank zero, run

```python
import torch
import torch.distributed as dist
from nvalchemi.distributed import DistributedModel, DomainConfig, ShardedBatch
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("domain",))
cfg = DomainConfig(
    mesh=mesh, cutoff=model.rcut, skin=model.model_config.neighbor_config.skin
)
with DistributedModel(model, cfg) as potential:
    shard = ShardedBatch.from_batch(batch if dist.get_rank() == 0 else None, mesh, cfg)
    fewest = torch.tensor(shard.n_owned, device=model.device, dtype=torch.int64)
    dist.all_reduce(fewest, op=dist.ReduceOp.MIN, group=mesh.get_group())
    if fewest.item() == 0:
        raise ValueError("Each domain must own at least one atom.")
    result = potential(shard)
    print(dist.get_rank(), result["energy"], result["forces"].shape)
```

Each rank receives the total energy and, when requested, stress. Forces
follow the local order of the owned atoms. Contributions from neighboring
domains have already been added. Repeat the occupancy check after
repartitioning, before the toolkit builds neighbor lists. In Toolkit 0.3.0
an empty domain can interrupt neighbor construction on one rank while
other ranks wait for it. If the toolkit builds the padded batch, verify
that it carries every required field, including custom atomic parameters
and magnetic moments. Use a single domain for long-range models.

<!-- /nvalchemi-domains -->

## Supply the model and conditions

The wrapper accepts a checkpoint, a `.dp` model path, a `.pte` program,
a `.pt2` package or a live model. Select a checkpoint task with `head`.
A PyTorch-backed `DeepPot` can be reused directly. Keep its device and
head, use it serially with the wrapper, then close the wrapper first.

With `freeze=True` an eligible file-based checkpoint or `.dp` model writes
`<stem>-nvalchemi_single.pt2` beside the input path, even when the source
is a symbolic link. A repeat export replaces the file, even for a
different head. Keep the input, output and active logs distinct,
including through links. Eligible DPA4C models use automatic compression.
Reuse the export directly or see `dp skills read deepmd-freeze`.

The wrapper maps atomic numbers to model indices by chemical symbol. For
custom type names use, for example, `atomic_number_to_type={8: 0, 1: 1}`
when the model orders oxygen before hydrogen. Supply any required tensors
on the model device before computing neighbors or starting dynamics.

| Physical input                     | Field or wrapper argument                                                                                                                                      |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Total charge and spin multiplicity | `batch.charge` and `batch.spin`, one value of each per system. Set `default_charge_spin=(0, 1)` only when a neutral singlet is appropriate for missing inputs. |
| Frame parameters                   | `batch.fparam`, one row per system, or shared `default_fparam`                                                                                                 |
| Atomic parameters                  | `batch.aparam`, one row per atom, or shared `default_aparam`                                                                                                   |
| Native magnetic moments            | `batch.magnetic_moments` with shape `(N, 3)` in μB. Select active `magnetic_forces` in eV/μB with `magnetic_mask`.                                             |

For fixed charge tables, use the stored state. Omit `batch.charge`,
`batch.spin` and `default_charge_spin` even when their values match.
See `dp skills read deepmd-python-inference references/model-artifacts.md`.

On GPU, update atomic numbers, charge, multiplicity, cells and periodicity
flags with PyTorch operations. After an external write, replace the
tensor to trigger validation.

Match training widths and units. Override parameter field names with
`fparam_key` and `aparam_key`. For nonmagnetic models retaining descriptor
weights, call `model.compute_embeddings(batch)` after building neighbors.
Read `batch.node_embeddings` and their per-system sums in `batch.graph_embeddings`.

<!-- nvalchemi-d3 -->

Add D3 dispersion only when absent from the targets. Configure
`nvalchemi.models.dftd3.DFTD3ModelWrapper` with damping parameters for the
reference functional and its cutoff. For offline use pass a local parameter
table as `param_file` with `auto_download=False`.

For variable-cell simulations, set `compute_stress=True` on the DeePMD
wrapper and call `d3.model_config.active_outputs.add("stress")` before
combining the potentials. Form `potential = model + d3.to(model.device)`
and pass `potential.make_neighbor_hooks()` to the integrator to cover both
cutoffs. At fixed positions and cell, check that the combined energy,
forces and requested stress equal the sums of the two contributions.

<!-- /nvalchemi-d3 -->
