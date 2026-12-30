# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check deployment metadata, predictions and inspection without portable weights."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
)
from deepmd.export.serialization import (
    deserialize_to_file,
)
from deepmd.infer import (
    DeepPot,
)

from .metadata import (
    check_metadata_only,
    strip_extra,
)


@pytest.fixture(scope="module")
def sea_pte(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, EnergyModel]:
    descriptor = DescrptSeA(4.0, 0.5, [6, 6], seed=0)
    fitting = EnergyFittingNet(
        2, descriptor.get_dim_out(), mixed_types=descriptor.mixed_types(), seed=7
    )
    model = (
        EnergyModel(descriptor, fitting, type_map=["O", "H"]).to(torch.float64).eval()
    )
    path = tmp_path_factory.mktemp("sea") / "model.pte"
    deserialize_to_file(str(path), {"model": model.serialize()})
    return path, model


def test_metadata_only_pte(
    sea_pte: tuple[Path, EnergyModel], tmp_path: Path, deterministic_reductions: None
) -> None:
    path, model = sea_pte
    stripped = tmp_path / "stripped.pte"
    strip_extra(path, stripped)
    coords = np.random.default_rng(42).random((1, 5, 3)) * 6.0
    cells = np.eye(3).reshape(1, 9) * 12.0
    types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    check_metadata_only(path, stripped, model, (coords, cells, types))


def test_missing_metadata_json_is_rejected(
    sea_pte: tuple[Path, EnergyModel], tmp_path: Path
) -> None:
    broken = tmp_path / "no_metadata.pte"
    strip_extra(sea_pte[0], broken, "metadata.json")
    with pytest.raises(ValueError, match=r"missing 'metadata\.json'"):
        DeepPot(broken)
