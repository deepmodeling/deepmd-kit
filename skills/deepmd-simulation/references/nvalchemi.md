# Run batched simulations with NVALCHEMI

Use NVIDIA ALCHEMI Toolkit for systems that can have different numbers
of atoms. Use an energy model that includes every eligible neighbor
within the cutoff, such as DPA4C. If the model caps the neighbor count,
use ASE or LAMMPS. See `dp skills read deepmd-simulation references/ase.md`
or `dp skills read deepmd-lammps`.

Use a DeePMD-kit environment with Python 3.13 or 3.14 on Linux or Apple
Silicon. Check wheel availability for the toolkit and its operators.
For NVIDIA GPU runs, first build DeePMD-kit against CUDA-enabled
PyTorch as in `dp skills read deepmd-install references/packages.md`.
The neighbor operators alone do not provide `nvalchemi.data`.

```sh
python -m pip install 'deepmd-kit[nvalchemi]' ase
```

## Check a packed batch

Start in `water/` with `model.ckpt-2.pt` from the two-step DPA4C run.
Run the Python blocks in one session.
Use `device="cpu"` for the CPU example. For an NVIDIA GPU run,
choose a visible GPU such as `"cuda:0"` for both data and model.

```python
import numpy as np
import torch
from ase import Atoms
from deepmd import infer
from quickstart.check_predictions import predict, read_frame
from deepmd.integrations.nvalchemi import DeePMDModelWrapper
from nvalchemi.data import AtomicData, Batch
from nvalchemi.neighbors import compute_neighbors

device = "cpu"
samples = []
expected = {"energy": [], "forces": [], "stress": []}
with infer.open_session("model.ckpt-2.pt", device=device) as source:
    for i in range(2):
        frame = read_frame(i)
        symbols = np.asarray(frame.type_map)[frame.atom_types].tolist()
        atoms = Atoms(
            symbols, positions=frame.positions[0], cell=frame.cell[0], pbc=True
        )
        samples.append(AtomicData.from_atoms(atoms, device=device, dtype=torch.float64))
        ref = predict(source, frame, virial=True)
        w = ref["virial"][0]
        expected["energy"].append(ref["energy"])
        expected["forces"].append(ref["force"][0])
        expected["stress"].append(-(w + w.T) / (2 * atoms.get_volume()))
expected["forces"] = np.concatenate(expected["forces"])
batch = Batch.from_data_list(samples)
with DeePMDModelWrapper("model.ckpt-2.pt", device=device, compute_stress=True) as model:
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

If the selected implementation requires the native matrix conversion,
check that the loaded library provides `neighbor_matrix_to_csr_out` for
the target device. Verify the actual neighbor conversion on this batch.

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
with DeePMDModelWrapper("model.ckpt-2.pt", device=device, neighbor_skin=1.0) as model:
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
with DeePMDModelWrapper("model.ckpt-2.pt", device=device) as model:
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

## Split one system across GPUs

Use one PyTorch process per GPU and a one-dimensional device mesh.
Select the same task, weights and outputs on every rank. Keep the total
atom count fixed and give the toolkit one compact frame on rank zero.
Use a full-neighborhood potential. Short-range models can exchange
features between layers. For open systems, source models with LES or
SOG also exchange long-range sources beyond the neighbor cutoff.
Keep periodic long-range models on one device.

Set the local CUDA device before loading the model. With an initialized
NCCL group and a wrapper named `model`, create the partition settings.

```python
import torch
import torch.distributed as dist
from nvalchemi.distributed import DistributedModel, DomainConfig, ShardedBatch
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("domain",))
cfg = DomainConfig(
    mesh=mesh, cutoff=model.rcut, skin=model.model_config.neighbor_config.skin
)
```

Use the actual cell for a periodic frame. For an isolated system, set
all three axes open. Toolkit 0.3.0 drops the cell of a nonperiodic ASE
structure when reading it. Before partitioning, supply an auxiliary box
that encloses every atom. On the source rank, prepare the open batch
and keep the origin to restore absolute positions.

```python
from deepmd.integrations.nvalchemi.domain import open_box

batch, origin = open_box(batch, margin=cfg.effective_ghost_width())
```

The box supplies no physical volume or periodic images. If the system
leaves the box, rebuild it around the complete frame with more margin
and repartition. For either boundary, evaluate on all ranks.

```python
with DistributedModel(model, cfg) as potential:
    shard = ShardedBatch.from_batch(batch if dist.get_rank() == 0 else None, mesh, cfg)
    fewest = torch.tensor(shard.n_owned, device=model.device, dtype=torch.int64)
    dist.all_reduce(fewest, op=dist.ReduceOp.MIN, group=mesh.get_group())
    if fewest.item() == 0:
        raise ValueError("Choose an initial partition with atoms on every rank.")
    result = potential(shard)
    print(dist.get_rank(), result["energy"], result["forces"].shape)
```

Each rank receives the total energy and, when requested, stress.
Forces and magnetic forces follow local owner order. All contributions
have already been returned.

For dynamics, give the neighbor hooks to the inner integrator. They
build neighbors on the padded batch, including when a domain has no
owned atoms.

```python
from nvalchemi.distributed import DomainParallel
from nvalchemi.dynamics import NVE

inner = NVE(model, dt=0.5, hooks=model.make_neighbor_hooks(), n_steps=2)
with DomainParallel(inner, cfg, n_steps=2) as simulation:
    local = simulation.partition(batch if dist.get_rank() == 0 else None)
    for _ in range(2):
        local, _ = simulation.step(local)
```

Use the returned local batch each step. Migration can replace it even
at constant row counts. Change frame conditions on all ranks and supply
atomic inputs in the current local order. Keep the same atomic fields,
order, dtypes and component shapes across ranks, including empty domains.
Removing a condition uses the wrapper default, then the model default
when available. To restore an atomic field, use
`local.add_key(key, [rows], level="node")`. Missing required inputs
reject the evaluation on every rank. Correct the inputs and retry only
from the same physical state. A communication failure requires stopping
the simulation.

Spatial domains require built-in atomic fields because Toolkit 0.3.0
can drop custom node keys when rebuilding local and halo batches.
For native spin, dedicate an unused built-in `node_attrs`
field to the Cartesian moments with shape `(N, 3)` in μB. Assign it on
the original `AtomicData` before batching and pass
`magnetic_moments_key="node_attrs"` when constructing the wrapper on
every rank. Keep any other use of that field separate. For explicit
atomic parameters, likewise use an unused built-in field such as
`aparam_key="node_embeddings"`. The frame field `spin` holds the multiplicity.

For collective freezing, supply the actual `domain=cfg` and
`freeze=True` to the wrapper on every rank. Use the same destination
and task. The mesh leader publishes one program after every rank accepts
it. Reuse a frozen program only if it declares the required domain entry.

## Supply the model and conditions

Evaluate the source `.pt` checkpoint directly or supply a `.pt2`
program with a compatible neighbor input. Check the declared entry,
device, precision and required outputs before reusing an export.
A program that only builds neighbors internally cannot accept a
caller-supplied list. See `dp skills read deepmd-freeze`.

With `freeze=True`, check the saved `.pt2` path, task and compression
settings. Preserve earlier exports before repeating a run. Compare
energy, forces and stress on the same frames against the source
checkpoint before timing. A successful load alone does not establish
prediction agreement.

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

For fixed charge tables, any supplied charge and multiplicity must
match the stored state.
See `dp skills read deepmd-predict references/model-artifacts.md`.

Match training widths and units. Override parameter field names with
`fparam_key`, `aparam_key` and `magnetic_moments_key`. For nonmagnetic models retaining descriptor
weights, call `model.compute_embeddings(batch)` after building neighbors.
The call writes `batch.node_embeddings` and their per-system sums in
`batch.graph_embeddings`. Check the condition keys before calling it.
In particular, `aparam_key="node_embeddings"` uses one of these output
fields as input. Use a separate batch with a nonconflicting field
mapping for the embedding calculation.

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
