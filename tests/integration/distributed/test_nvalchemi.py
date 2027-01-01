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

from deepmd.execution.neighbor.nvalchemi.runtime import (
    is_nv_available,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from .ddp_launcher import (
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
    from nvalchemi.neighbors import (
        compute_neighbors,
    )
    from torch.distributed.device_mesh import (
        init_device_mesh,
    )

    from deepmd.integrations.nvalchemi import (
        DeePMDModelWrapper,
    )

    from ...cases.models.canonical import (
        _CONFIG,
        _model,
    )

    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("domain",))
    config = deepcopy(_CONFIG)
    for block in ("descriptor", "fitting_net"):
        config[block]["precision"] = "float64"
    with DeePMDModelWrapper(_model("plain", config), compute_stress=True) as model:
        domain = DomainConfig(
            mesh=mesh,
            cutoff=model.rcut,
            grid_dims=(2, 1, 1),
            require_nondegenerate=True,
        )
        # The fourth atom crosses the domain boundary. The outer pair
        # interacts across a cell face. Separating the rows leaves no edges.
        atoms = Atoms("CONCCONC", cell=[24, 8, 8], pbc=True)
        atoms.positions[:, 0] = [0.25, 4.2, 7.7, 11.6, 13, 15.2, 19.8, 23.2]
        with DistributedModel(model, domain) as distributed:
            for x, gap in ((11.6, 0.3), (12.2, 0.3), (11.6, 3.7)):
                atoms.positions[3, 0] = x
                atoms.positions[1::2, 1] = gap
                data = AtomicData.from_atoms(
                    atoms, device=model.device, dtype=torch.float64
                )
                whole = Batch.from_data_list([data])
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


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(DEVICE) or torch.cuda.device_count() < 2,
    reason="Requires two NVIDIA GPUs and a CUDA target",
)
def test_repartitioned_frames_match_single_domain(tmp_path: Path) -> None:
    """Repartitioned frames preserve forces, energy and stress across a domain boundary."""
    pytest.importorskip("nvalchemi")
    if not all(is_nv_available(torch.device("cuda", i)) for i in range(2)):
        pytest.skip("Requires NVALCHEMI and Warp support on both GPUs")
    spawn_two_ranks(_halo_prediction, tmp_path, device="cuda")
