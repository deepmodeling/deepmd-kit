# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select the potential and execution layout for a simulation."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)
from urllib.parse import (
    quote,
)

from deepmd.integrations.potential.outputs import (
    POTENTIAL_OUTPUTS,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import torch

    from deepmd.deploy.freezer import (
        Artifact,
        SelectedSource,
    )


def select_potential(
    source: str | Path | torch.nn.Module,
    destination: str | Path | None,
    *,
    task: str | None,
    host: str,
    scope: str,
) -> tuple[SelectedSource, Path, tuple[str, ...]]:
    """Pin the chosen source and resolve the output name before generation."""
    from deepmd.deploy.freezer import (
        select_source,
    )

    selected = select_source(source, task=task)
    if destination is None:
        if not isinstance(source, (str, Path)):
            raise ValueError("Freezing an in-memory model requires a destination.")
        # Preserve the spelling of the caller's link even for shared weights.
        path = Path(source)
        if path.is_dir():
            path /= selected.file.path.name
        elif path.suffix != ".pt":
            path = Path(f"{path}.pt")
        suffix = "" if selected.task is None else f".{quote(selected.task, safe='')}"
        destination = path.with_name(f"{path.stem}-{host}_{scope}{suffix}.pt2")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"Automatic output {destination} already exists. "
                "Load that program or supply an explicit destination."
            )
    outputs = tuple(
        name for name in POTENTIAL_OUTPUTS if name in selected.model.output_specs
    )
    return selected, Path(destination), outputs


def freeze_potential(
    source: str | Path | torch.nn.Module,
    destination: str | Path | None,
    *,
    task: str | None,
    host: str,
    candidates: bool,
    device: str | torch.device | None,
    accept: Callable[[Artifact], None],
    dynamic_charge_spin: bool,
) -> Artifact:
    """Select the single-system outputs and accept the staged program."""
    from deepmd import (
        deploy,
        execution,
    )
    from deepmd.tensors.device import (
        resolve_device,
    )

    selected, destination, outputs = select_potential(
        source, destination, task=task, host=host, scope="single"
    )
    request = execution.Request(outputs=outputs)
    target = execution.Target(
        resolve_device(device), "candidates" if candidates else "padded"
    )
    return deploy.freeze(
        selected,
        destination,
        entries=((request, target),),
        compression="auto",
        dynamic_charge_spin=dynamic_charge_spin,
        accept=accept,
    )
