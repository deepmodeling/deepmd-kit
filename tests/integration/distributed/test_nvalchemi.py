# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spatially partitioned message passing and force return on two GPUs."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.integration.distributed.two_ranks import (
    spawn_two_ranks,
)


def _halo_prediction(rank: int) -> None:
    from ase import (
        Atoms,
    )
    from nvalchemi.data import (
        AtomicData,
        Batch,
    )
    from nvalchemi.distributed import (
        DistributedModel,
        DomainConfig,
        ShardedBatch,
    )
    from nvalchemi.hooks import (
        HookContext,
    )
    from nvalchemi.neighbors import (
        compute_neighbors,
    )
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )

    from deepmd.integrations.nvalchemi import (
        DeePMDModelWrapper,
    )
    from tests.cases.model_inputs.dpa4 import (
        THREE_BLOCK_CONFIG,
        three_block_model,
    )

    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("domain",))
    config = deepcopy(THREE_BLOCK_CONFIG)
    for block in ("descriptor", "fitting_net"):
        config[block]["precision"] = "float64"
    with DeePMDModelWrapper(
        three_block_model("plain", config, device=default_device()), compute_stress=True
    ) as model:
        domain = DomainConfig(
            mesh=mesh,
            cutoff=model.rcut,
            grid_dims=(2, 1, 1),
            require_nondegenerate=True,
        )
        # Atoms swap owners, then one crosses back. The outer pair
        # interacts across a cell face. Separating the rows leaves no edges.
        atoms = Atoms("CONCCONC", cell=[24, 8, 8], pbc=True)
        atoms.positions[:, 0] = [0.25, 4.2, 7.7, 11.6, 13, 15.2, 19.8, 23.2]
        with DistributedModel(model, domain) as distributed:
            for x, y, gap in (
                (11.6, 13.0, 0.3),
                (12.2, 11.0, 0.3),
                (12.2, 13.0, 0.3),
                (11.6, 13.0, 3.7),
            ):
                atoms.positions[3:5, 0] = x, y
                atoms.positions[1::2, 1] = gap
                data = AtomicData.from_atoms(
                    atoms, device=model.device, dtype=torch.float64
                )
                whole = Batch.from_data_list([data])
                whole.charge = whole.positions.new_zeros((1, 1))
                whole.spin = whole.positions.new_ones((1, 1))
                compute_neighbors(whole, config=model.model_config.neighbor_config)
                reference = model(whole)
                shard = ShardedBatch.from_batch(
                    whole if rank == 0 else None, mesh, domain
                )
                result = distributed(shard)
                owned = (whole.positions[:, 0] >= 12) == rank
                torch.testing.assert_close(
                    result["forces"], reference["forces"][owned], atol=1e-10, rtol=1e-10
                )
                for key in ("energy", "stress"):
                    torch.testing.assert_close(
                        result[key], reference[key], atol=1e-10, rtol=1e-10
                    )

            # An empty staging buffer still owns its matrix capacity.
            buffer = Batch.empty_like(whole)
            (hook,) = model.make_neighbor_hooks()
            hook(HookContext(batch=buffer), hook.stage)
            assert buffer.neighbor_matrix.shape == whole.neighbor_matrix.shape
            buffer.put(whole, torch.tensor([True], device=model.device))
            torch.testing.assert_close(model(buffer), reference)

            # Reenter the first group while another group uses the same
            # wrapper. Neither scope owns the other group's halo routing.
            with DistributedModel(model, domain) as other:
                other(shard)
                torch.testing.assert_close(distributed(shard), result)

            # A single rank changing a frame condition or rejecting local input
            # must leave all ranks able to submit the next valid step.
            padded = shard.padded_batch
            # A tensor borrowed through DLPack has an independent version counter.
            torch.from_dlpack(padded.charge).fill_(rank)
            with pytest.raises(ValueError, match="frame conditions"):
                distributed(shard)
            padded.charge.zero_()
            with (
                model.narrowed_outputs({"energy"} if rank else set()),
                pytest.raises(ValueError, match="outputs"),
            ):
                distributed(shard)
            for name in ("positions", "num_neighbors"):
                original = padded[name]
                if rank == 0:
                    padded[name] = original.float()
                with pytest.raises(ValueError, match=r"dtype|num_neighbors|rank 0"):
                    distributed(shard)
                padded[name] = original

            # The final frame has no edges. Its sentinel is invalid only
            # while it lies within the reported neighbor count.
            matrix = padded.neighbor_matrix
            counts = padded.num_neighbors
            assert counts[0] == 0
            matrix[0, 0] = len(matrix)
            for count, field in (
                (matrix.shape[1] + 1, "num_neighbors"),
                (1, "neighbor_matrix"),
            ):
                if rank == 0:
                    counts[0] = count
                with pytest.raises(ValueError, match=field):
                    distributed(shard)
            counts[0] = 0
            torch.testing.assert_close(distributed(shard), result)

    _spin_trajectory(rank, mesh, config)
    _open_system(rank, mesh, config)


def _spin_trajectory(
    rank: int, mesh: torch.distributed.DeviceMesh, config: dict
) -> None:
    from ase import (
        Atoms,
    )
    from nvalchemi.data import (
        AtomicData,
        Batch,
    )
    from nvalchemi.distributed import (
        DistributedModel,
        DomainConfig,
        DomainParallel,
    )
    from nvalchemi.dynamics import (
        NVE,
    )

    from deepmd.integrations.nvalchemi import (
        DeePMDModelWrapper,
    )
    from tests.cases.model_inputs.dpa4 import (
        three_block_model,
    )

    # The central pair exchanges owners while the outer pair crosses the
    # periodic face. In the second box, separate lanes allow two isolated
    # atoms to move farther than the halo width without crossing any cutoff.
    # Rank zero sees a vacant domain, then just a copy, then a new owner.
    config = deepcopy(config)
    config["fitting_net"].update(numb_fparam=1, default_fparam=[0.25], numb_aparam=1)
    potential = three_block_model("spin", config, device=default_device())
    with DeePMDModelWrapper(
        potential,
        magnetic_moments_key="node_attrs",
        fparam_key="graph_embeddings",
        aparam_key="node_embeddings",
        default_aparam=[0.5],
        compute_stress=True,
    ) as model:
        domain = DomainConfig(mesh=mesh, cutoff=model.rcut, grid_dims=(2, 1, 1))
        for box, positions, moving, counts in (
            (
                [24, 8, 8],
                [0.004, 4.2, 9.7, 11.996, 12.004, 15.2, 19.8, 23.996],
                {0: -1, 3: 1, 4: -1, 7: 1},
                (4, 4, 4),
            ),
            (
                [60, 16, 16],
                [29.9, 43.0, 44.5, 45.1, 45.7, 49.3, 50.4, 52.2],
                {0: 530, 1: -530},
                (1, 0, 0, 0, 1),
            ),
        ):
            atoms = Atoms("CONCONNC", cell=box, pbc=True)
            atoms.positions[:, 0] = positions
            if counts[0] == 1:
                atoms.positions[1, 1] = 5.1
                atoms.positions[2:, 1] = 10.0
            else:
                atoms.positions[1::2, 1] = 1.35
            atoms.positions += [0, 1.1, 1.2]
            data = AtomicData.from_atoms(
                atoms, device=model.device, dtype=torch.float64
            )
            data.velocities = torch.zeros_like(data.positions)
            data.velocities[list(moving), 0] = data.positions.new_tensor(
                list(moving.values())
            )
            data.forces = torch.zeros_like(data.positions)
            # The model does not consume partial charges. Use them as stable IDs.
            data.charges = torch.arange(
                len(atoms), dtype=data.dtype, device=data.device
            )
            data.node_attrs = (
                torch.arange(24, dtype=data.dtype, device=data.device).reshape(8, 3)
                / 24
            )
            data.charge = data.positions.new_zeros((1, 1))
            data.spin = data.positions.new_full((1, 1), 2)
            data.graph_embeddings = data.positions.new_ones((1, 1))
            data.node_embeddings = data.charges[:, None] / 8
            reference = Batch.from_data_list([data])
            serial = NVE(
                model, dt=0.08, hooks=model.make_neighbor_hooks(), n_steps=len(counts)
            )
            inner = NVE(
                model, dt=0.08, hooks=model.make_neighbor_hooks(), n_steps=len(counts)
            )
            with DomainParallel(inner, domain, n_steps=len(counts)) as simulation:
                local = simulation.partition(
                    Batch.from_data_list([data]) if not rank else None
                )
                original = local.charges.clone()
                for step, count in enumerate(counts):
                    # Drop both levels of conditioning just as ownership
                    # changes. The serial trajectory supplies explicit defaults.
                    if step == 1:
                        for key in (
                            "charge",
                            "spin",
                            "graph_embeddings",
                            "node_embeddings",
                        ):
                            del local[key]
                        reference.charge.zero_()
                        reference.spin.fill_(1)
                        reference.graph_embeddings.fill_(0.25)
                        reference.node_embeddings.fill_(0.5)
                    else:
                        local.charge = local.positions.new_full((1, 1), step + 1)
                        reference.charge.fill_(step + 1)
                    if step == 2:
                        local.spin = local.positions.new_full((1, 1), 3)
                        local.graph_embeddings = local.positions.new_full((1, 1), 1.5)
                        local.add_key("node_embeddings", [local.charges[:, None] / 4])
                        reference.spin.fill_(3)
                        reference.graph_embeddings.fill_(1.5)
                        reference.node_embeddings.copy_(data.charges[:, None] / 4)
                    local, _ = simulation.step(local)
                    serial.step(reference)
                    ids = local.charges.long()
                    assert torch.isfinite(local.charges).all()
                    assert torch.equal(local.charges, ids)
                    ownership = (
                        ids[:, None] == torch.arange(8, device=ids.device)
                    ).sum(0)
                    torch.distributed.all_reduce(ownership, group=mesh.get_group())
                    assert torch.equal(ownership, torch.ones_like(ownership))
                    assert len(ids) == (8 - count if rank else count)
                    if step == 1:
                        assert not torch.equal(original, local.charges)
                    torch.testing.assert_close(
                        local.node_attrs, reference.node_attrs[ids]
                    )
                    torch.testing.assert_close(
                        local.atomic_numbers, reference.atomic_numbers[ids].long()
                    )
                    for name in ("positions", "velocities", "forces"):
                        torch.testing.assert_close(
                            local[name], reference[name][ids], atol=1e-10, rtol=1e-10
                        )
                    for name in ("magnetic_forces", "magnetic_mask"):
                        torch.testing.assert_close(
                            inner._last_outputs[name],
                            serial._last_outputs[name][ids],
                            atol=1e-10,
                            rtol=1e-10,
                        )
                    torch.testing.assert_close(
                        local.energy, reference.energy, atol=1e-10, rtol=1e-10
                    )

                # A rank missing mandatory moments must never reuse the last
                # accepted halo or allow the other rank to publish its forces.
                previous = local.forces.clone()
                if not rank:
                    del local["node_attrs"]
                with pytest.raises(ValueError, match="atomic fields"):
                    simulation.step(local)
                torch.testing.assert_close(local.forces, previous, atol=0, rtol=0)

    # A multi-row default has no stable identity after migration.
    with (
        DeePMDModelWrapper(
            potential, magnetic_moments_key="node_attrs", default_aparam=[0.2, 0.8]
        ) as model,
        DistributedModel(model, domain) as distributed,
    ):
        whole = Batch.from_data_list([data])
        with pytest.raises(ValueError, match="aparam"):
            distributed.from_batch(whole if not rank else None)

    # A custom node property can disappear during halo reconstruction.
    # An available default must never hide the loss of an explicit input.
    with (
        DeePMDModelWrapper(
            potential, magnetic_moments_key="node_attrs", default_aparam=[0.5]
        ) as model,
        DistributedModel(model, domain) as distributed,
    ):
        whole = Batch.from_data_list([data])
        whole.add_key("aparam", [data.node_embeddings])
        with pytest.raises(ValueError, match="built-in atomic field for aparam"):
            distributed.from_batch(whole if not rank else None)


def _open_clusters(
    rank: int, mesh: torch.distributed.DeviceMesh, config: dict, *, freeze: bool
) -> None:
    from contextlib import (
        ExitStack,
    )

    from ase import (
        Atoms,
    )
    from nvalchemi.data import (
        AtomicData,
        Batch,
    )
    from nvalchemi.distributed import (
        DistributedModel,
        DomainConfig,
        ShardedBatch,
    )
    from nvalchemi.neighbors import (
        compute_neighbors,
    )

    from deepmd.integrations.nvalchemi import (
        DeePMDModelWrapper,
    )
    from deepmd.integrations.nvalchemi.domain import (
        open_box,
    )
    from tests.cases.model_inputs.dpa4 import (
        three_block_model,
    )

    # Neither cluster enters the other domain's halo. The two domains
    # have different numbers of sources and share a single charge constraint.
    atoms = Atoms("CONCONNC", pbc=False)
    atoms.positions[:, 0] = [4.1, 5.3, 6.4, 15.7, 17.3, 18.5, 19.8, 21.1]
    atoms.positions[1::2, 1] = 1.35
    atoms.positions += [0, 1.1, 1.2]
    data = AtomicData.from_atoms(atoms, device=default_device(), dtype=torch.float64)
    data.charge = data.positions.new_ones((1, 1))
    data.spin = data.positions.new_ones((1, 1))
    source = three_block_model("plain", config, device=default_device())
    with ExitStack() as resources:
        model = resources.enter_context(DeePMDModelWrapper(source, compute_stress=True))
        domain = DomainConfig(
            mesh=mesh,
            cutoff=model.rcut,
            grid_dims=(2, 1, 1),
            require_nondegenerate=True,
        )
        whole, origin = open_box(Batch.from_data_list([data]), margin=20.0)
        torch.testing.assert_close(whole.positions + origin, data.positions)
        x = whole.positions[:, 0].clone()
        split = whole.cell[0, 0, 0] / 2
        compute_neighbors(whole, config=model.model_config.neighbor_config)
        expected = model(whole)
        wrappers = (model,)
        if freeze:
            path = Path("open.pt2")
            staged = resources.enter_context(
                DeePMDModelWrapper(
                    source,
                    domain=domain,
                    freeze=True,
                    dynamic_charge_spin=True,
                    destination=path,
                    compute_stress=True,
                )
            )
            reopened = resources.enter_context(
                DeePMDModelWrapper(path, domain=domain, compute_stress=True)
            )
            assert staged.session.deployed and reopened.session.deployed
            for entry in staged.artifact.info.entries:
                assert entry.boundary == "open" and entry.remote_sources
            wrappers = (staged, reopened)

        for wrapper in wrappers:
            with DistributedModel(wrapper, domain) as distributed:
                # Rigid translations empty each rank in turn without changing
                # the open-system reference or admitting ghosts at the split.
                for shift in (0, 15, 0, -15, 0):
                    whole.positions[:, 0] = x + shift
                    owned = (whole.positions[:, 0] >= split) == rank
                    shard = ShardedBatch.from_batch(
                        whole if not rank else None, mesh, domain
                    )
                    result = distributed(shard)
                    assert shard.n_owned == len(shard.padded_batch.positions)
                    torch.testing.assert_close(
                        result["energy"], expected["energy"], atol=1e-10, rtol=1e-10
                    )
                    torch.testing.assert_close(
                        result["forces"],
                        expected["forces"][owned],
                        atol=1e-10,
                        rtol=1e-10,
                    )
                    assert not result["stress"].any()
                    with wrapper.narrowed_outputs({"forces"}):
                        force_only = distributed(shard)
                    assert set(force_only) == {"forces"}
                    torch.testing.assert_close(force_only["forces"], result["forces"])


def _open_system(rank: int, mesh: torch.distributed.DeviceMesh, config: dict) -> None:
    from ase import (
        Atoms,
    )
    from nvalchemi.data import (
        AtomicData,
        Batch,
    )
    from nvalchemi.distributed import (
        DistributedModel,
        DomainConfig,
        ShardedBatch,
    )
    from nvalchemi.neighbors import (
        compute_neighbors,
    )

    from deepmd.integrations.nvalchemi import (
        DeePMDModelWrapper,
    )
    from deepmd.integrations.nvalchemi.domain import (
        open_box,
    )
    from tests.cases.compositions.long_range import (
        long_range_config,
    )
    from tests.cases.model_inputs.dpa4 import (
        three_block_model,
    )

    for kernel in ("les", "sog"):
        for constraint in (None, {"source": "charge_spin"}):
            definition = dict(config, long_range=long_range_config(kernel, constraint))
            _open_clusters(rank, mesh, definition, freeze=False)

    # A rigid translation outside the initial partition box must preserve
    # the edge between atoms on opposite sides of the split.
    atoms = Atoms("CONC", pbc=False)
    atoms.positions[:, 0] = [0.0, 11.8, 12.2, 24.0]
    with DeePMDModelWrapper(
        three_block_model("plain", config, device=default_device())
    ) as model:
        domain = DomainConfig(
            mesh=mesh,
            cutoff=model.rcut,
            grid_dims=(2, 1, 1),
            require_nondegenerate=True,
        )
        data = AtomicData.from_atoms(
            atoms, device=default_device(), dtype=torch.float64
        )
        physical = Batch.from_data_list([data])
        compute_neighbors(physical, config=model.model_config.neighbor_config)
        reference = model(physical)
        assert reference["forces"][1].abs().max() > 1e-6
        for y, margin in ((0, 3), (-7, 8)):
            data.positions[:, 1] = y
            boxed, origin = open_box(Batch.from_data_list([data]), margin=margin)
            torch.testing.assert_close(boxed.positions + origin, data.positions)
            with DistributedModel(model, domain) as distributed:
                shard = ShardedBatch.from_batch(
                    boxed if not rank else None, mesh, domain
                )
                result = distributed(shard)
                torch.testing.assert_close(
                    result["forces"],
                    reference["forces"].chunk(2)[rank],
                    atol=1e-10,
                    rtol=1e-10,
                )
                torch.testing.assert_close(
                    result["energy"], reference["energy"], atol=1e-10, rtol=1e-10
                )


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(default_device()) or torch.cuda.device_count() < 2,
    reason="Requires two NVIDIA GPUs and a CUDA target",
)
def test_repartitioned_frames_match_single_domain(tmp_path: Path) -> None:
    """Repartitioned frames preserve forces, energy and stress across a domain boundary."""
    pytest.importorskip("nvalchemi")
    if not all(is_nv_available(torch.device("cuda", i)) for i in range(2)):
        pytest.skip("Requires NVALCHEMI and Warp support on both GPUs")
    spawn_two_ranks(_halo_prediction, tmp_path, device="cuda", timeout=60)


def _deploy_clusters(rank: int, kernel: str, constrained: bool) -> None:
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )

    from tests.cases.compositions.long_range import (
        long_range_config,
    )
    from tests.cases.model_inputs.dpa4 import (
        THREE_BLOCK_CONFIG,
    )

    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("domain",))
    config = deepcopy(THREE_BLOCK_CONFIG)
    for block in ("descriptor", "fitting_net"):
        config[block]["precision"] = "float64"
    constraint = {"source": "charge_spin"} if constrained else None
    config["long_range"] = long_range_config(kernel, constraint)
    _open_clusters(rank, mesh, config, freeze=True)


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(default_device()) or torch.cuda.device_count() < 2,
    reason="Requires two NVIDIA GPUs and a CUDA target",
)
@pytest.mark.parametrize("kernel", ["les", "sog"])
@pytest.mark.parametrize("constrained", [False, True])
def test_deployed_open_domains(tmp_path: Path, kernel: str, constrained: bool) -> None:
    """A reopened program returns remote-source gradients without any halo rows."""
    pytest.importorskip("nvalchemi")
    if not all(is_nv_available(torch.device("cuda", i)) for i in range(2)):
        pytest.skip("Requires NVALCHEMI and Warp support on both GPUs")
    spawn_two_ranks(_deploy_clusters, tmp_path, kernel, constrained, device="cuda")
