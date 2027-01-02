# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build a periodic harmonic pair program for MPI and simulator clients."""

import argparse
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from uuid import (
    uuid4,
)

import torch
from torch.export import (
    Dim,
    export,
)

from deepmd.deploy import manifest as declaration
from deepmd.deploy import (
    package,
)
from deepmd.execution.compile.aoti import (
    input_metadata,
)
from deepmd.execution.exchange.domain import (
    DomainProgram,
)
from deepmd.execution.runtime.torch_version import (
    TORCH_VERSION,
)

_CUTOFF = 6.0


class _HarmonicPairs(torch.nn.Module):
    """Each directed edge contributes one quarter of its squared length."""

    def forward(
        self,
        positions: torch.Tensor,
        atom_types: torch.Tensor,
        cell: torch.Tensor,
        offsets: torch.Tensor,
        source: torch.Tensor,
        image_shifts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = positions[0]
        edges = torch.arange(source.numel(), device=source.device)
        center = torch.searchsorted(offsets, edges, right=True) - 1
        delta = x[source] - x[center] + image_shifts.to(x.dtype) @ cell[0]
        square = delta.square().sum(1, keepdim=True)
        # The hard cutoff makes the force undefined at exactly that distance.
        boundary = torch.zeros_like(atom_types[0]).index_add(
            0, center, square[:, 0].eq(_CUTOFF**2).long()
        )
        active = square < _CUTOFF**2
        delta = delta.masked_fill(~active, 0)
        # Each center keeps half of its harmonic energy and divides the rest
        # among its neighbors. The complete directed graph counts it once.
        local = torch.cat((0.25 * square, active.to(x.dtype)), dim=1)
        local = torch.zeros_like(x[:, :2]).index_add(
            0, center, local.masked_fill(~active, 0)
        )
        domain = DomainProgram(offsets.numel() - 1, x.shape[0])
        neighbors = domain.exchange(local)[source]
        weight = active / neighbors[:, 1:].clamp_min(1)
        energy = 0.5 * (local[:, 0].sum() + (neighbors[:, :1] * weight).sum())
        # Return the derivative of the energy share to the center before
        # distributing its coordinate derivatives to both edge endpoints.
        owned = torch.arange(x.shape[0], device=x.device) < domain.owned
        partial = owned[:, None].to(x.dtype).index_add(0, source, weight)
        response = 0.5 * torch.ops.deepmd_domain.add_to_owners(partial)
        gradient = response[center] * (0.5 * delta)
        force = torch.zeros_like(x).index_add(0, center, gradient)
        force = force.index_add(0, source, -gradient)
        return {
            "energy": energy.view(1),
            "force": force[None],
            "virial": -(delta.T @ gradient)[None],
            "valid:force": atom_types.ge(0) & boundary.eq(0),
        }


@torch.no_grad()
def _compile(device: str, inputs: tuple[declaration.TensorSpec, ...]) -> bytes:
    # Two owned centers read from four slots through three directed edges.
    slots = Dim("slots", min=0)
    boundaries = Dim("boundaries", min=1)
    edges = Dim("edges", min=0)
    example = (
        torch.arange(12, dtype=torch.float64).reshape(1, 4, 3) / 4,
        torch.tensor([[0, 1, 0, 1]]),
        20 * torch.eye(3, dtype=torch.float64)[None],
        torch.tensor([0, 1, 3]),
        torch.tensor([2, 0, 3]),
        torch.zeros((3, 3), dtype=torch.int64),
    )
    arguments = tuple(value.to(device) for value in example)
    graph = export(
        _HarmonicPairs(),
        arguments,
        dynamic_shapes=(
            {1: slots},
            {1: slots},
            {},
            {0: boundaries},
            {0: edges},
            {0: edges},
        ),
        strict=False,
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "pairs.pt2"
        names = tuple(slot.name for slot in inputs)
        torch._inductor.aoti_compile_and_package(
            graph,
            package_path=str(path),
            inductor_configs={
                "aot_inductor.metadata": input_metadata(names, arguments)
            },
        )
        return path.read_bytes()


def main(path: Path, device: str = "cpu") -> None:
    inputs = declaration.frame_inputs("float64", periodic=True, candidates=True)
    program = _compile(device, inputs)
    entry = declaration.Entry(
        entry_id="entry_1",
        device=device,
        boundary="periodic",
        layout="domain",
        frame_count=1,
        slot_count=0,
        edge_count=0,
        inputs=inputs,
        outputs=(
            declaration.TensorSpec("energy", "float64", (), "eV"),
            declaration.TensorSpec(
                "force", "float64", ("atom", "xyz"), "eV/Å", "valid:force"
            ),
            declaration.TensorSpec("virial", "float64", ("xyz", "xyz"), "eV"),
        ),
        exchange={"force": "add_to_owners", "virial": "frame_sum"},
        program="data/deepmd/programs/entry_1.pt2",
        size=len(program),
        torch_version=TORCH_VERSION.public,
    )
    info = declaration.Manifest(uuid4().hex, None, ("O", "H"), _CUTOFF, (entry,))
    package.write(path, info, (program,))
    assert package.inspect(path) == info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    main(args.path, args.device)
