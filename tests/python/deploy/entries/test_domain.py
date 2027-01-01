# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the native domain exchange of a generated harmonic program."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.deploy.package import (
    open_package,
)
from deepmd.execution.exchange.rows import (
    SingleDomain,
)
from tests.support.deployment.energy.domain import main as harmonic_program


class Mirror(SingleDomain):
    def __init__(self) -> None:
        self.transfers: list[str] = []

    def read_rows(self, rows: torch.Tensor) -> torch.Tensor:
        self.transfers.append("read")
        return rows.flip(0)

    def add_to_owners(self, rows: torch.Tensor) -> torch.Tensor:
        self.transfers.append("add")
        return rows.flip(0)

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        self.transfers.append("sum")
        return share.clone()


@pytest.mark.native_cpu_ci
def test_native_domain_transport(tmp_path: Path) -> None:
    """Return each endpoint once through the SDK, including empty domains."""
    path = tmp_path / "pairs.pt2"
    harmonic_program(path)
    with open_package(path) as package:
        entry = package.info.entries[0]
        cutoff = package.info.cutoff
        run = package.native_program().bind(entry, torch.device("cpu"))

    # Two owners read each other through copies in reverse order. For
    # E = |x1 - x0|² / 2, both endpoints contribute half of each force.
    cell = 20 * torch.eye(3, dtype=torch.float64)[None]
    for count, distance in ((2, 1), (0, 0), (2, 6)):
        partition = Mirror()
        positions = cell.new_zeros((1, 2 * count, 3))
        positions[:, 1:3, 0] = distance
        args = [
            positions,
            torch.zeros((1, 2 * count), dtype=torch.int64),
            cell,
            torch.arange(count + 1),
            torch.tensor([2, 3])[:count],
            torch.zeros((count, 3), dtype=torch.int64),
        ]
        result = run(args, ("force",), partition)
        assert set(result) == {"force", "valid:force"}
        valid = distance < cutoff
        assert result["valid:force"].tolist() == [[valid] * count]
        force = distance if valid else 0
        expected = cell.new_tensor([[[force, 0, 0], [-force, 0, 0]]])
        torch.testing.assert_close(result["force"], expected[:, :count])
        assert partition.transfers == ["read", "add", "add", "sum"]
