# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate and publish one program for the simulation group."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import torch
import torch.distributed as dist

from deepmd import (
    execution,
)

from .domain import (
    RemoteSources,
    agree,
    model_signature,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.deploy.freezer import (
        Artifact,
        DomainCheck,
        StagedArtifact,
    )
    from deepmd.deploy.manifest import (
        Entry,
        Manifest,
    )

    from .model import (
        DeePMDModelWrapper,
    )


def _broadcast[T](group: dist.ProcessGroup, value: T) -> T:
    message = [value]
    dist.broadcast_object_list(message, group_src=0, group=group)
    return message[0]


class _TrialPartition(RemoteSources):
    """All other owners supply halo rows as well as long-range sources."""

    @property
    def remote(self) -> RemoteSources:
        return self

    def frame_sum(self, share: torch.Tensor, /) -> torch.Tensor:
        result = share.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(result, group=self.group)
        return result


def _verify_domain(model: DeePMDModelWrapper, entry: Entry, trial: DomainCheck) -> None:
    """Check a real inter-domain read and its transpose against the original rows."""
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.execution.geometry.candidates import (
        build_candidates,
    )

    group = model.domain.mesh.get_group()
    rank = group.rank()
    count = trial.positions.shape[1]
    # The first neighboring pair crosses the split. Any excess ranks still
    # participate in every exchange with an empty block of owned rows.
    ids = torch.arange(count, device=trial.positions.device, dtype=torch.int64)
    blocks = [ids[i :: group.size()] for i in range(group.size())]
    owned = blocks[rank]
    order = torch.cat([owned, *blocks[:rank], *blocks[rank + 1 :]])
    partition = _TrialPartition.from_counts(group, [len(block) for block in blocks])
    device = model.device
    ready = None
    try:
        conditions = {}
        for slot in entry.conditions:
            values = trial.conditions[slot.name]
            if "atom" in slot.axes:
                values = values.index_select(1, order)
            conditions[slot.name] = values.to(device)
        frames = AtomicFrames(
            trial.positions.index_select(1, order).to(device),
            trial.types.index_select(1, order).to(device),
            pbc=trial.cell is not None,
            cell=None if trial.cell is None else trial.cell.to(device),
            conditions=conditions,
        )
        offsets, source, shifts = build_candidates(frames, model.rcut)
        offsets = offsets[: len(owned) + 1]
        end = int(offsets[-1])
        evaluate = model.session.prepare(
            outputs=tuple(trial.outputs), target=model._target
        )
        ready = entry.entry_id
    finally:
        agree(group, ready, "domain verification inputs")

    accepted = None
    try:
        result = evaluate(
            frames,
            offsets=offsets,
            source=source[:end],
            image_shifts=shifts[:end],
            partition=partition,
        )
        for name, (value, mask, bound) in trial.outputs.items():
            if "atom" in entry.output_specs[name].axes:
                value = value.index_select(1, owned)
                mask = mask.index_select(1, owned)
            torch.testing.assert_close(result.valid(name).cpu(), mask)
            torch.testing.assert_close(
                result[name].cpu(), value, atol=bound, rtol=bound
            )
        accepted = entry.entry_id
    finally:
        agree(group, accepted, "domain verification outputs")


def _accept(
    model: DeePMDModelWrapper,
    stage: tuple[Path, str, tuple[DomainCheck, ...]],
    accept: Callable[[Artifact], None],
) -> Manifest:
    """Load one pinned generation on every rank before the publisher returns."""
    from tempfile import (
        TemporaryDirectory,
    )

    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.deploy.package import (
        inspect,
    )

    group = model.domain.mesh.get_group()
    path, identity, trials = stage
    # Staging directories need not be shared between nodes. Send the file
    # only when some member cannot open the writer's temporary path.
    visible = [None] * group.size()
    dist.all_gather_object(visible, path.is_file(), group=group)
    accepted = None
    try:
        with ExitStack() as local:
            if not all(visible):
                payload = None
                try:
                    if group.rank() == 0:
                        payload = path.read_bytes()
                finally:
                    payload = _broadcast(group, payload)
                if payload is None:
                    raise ValueError("The writer could not read the staged program.")
                if not visible[group.rank()]:
                    directory = local.enter_context(TemporaryDirectory())
                    path = Path(directory) / "model.pt2"
                    path.write_bytes(payload)
            info = inspect(path)
            if info.identity != identity:
                raise ValueError("NVALCHEMI domains received different programs.")
            # The session pins the file for all subsequent reads.
            accept(Artifact(path, info))
        accepted = model_signature(model)
    finally:
        agree(group, accepted, "model, outputs or acceptance of the staged program")
    if group.size() > 1:
        for entry, trial in zip(info.entries, trials, strict=True):
            _verify_domain(model, entry, trial)
    return info


def freeze_domain(
    model: DeePMDModelWrapper,
    source: str | Path | torch.nn.Module,
    destination: str | Path | None,
    *,
    task: str | None,
    device: str | torch.device | None,
    accept: Callable[[Artifact], None],
    dynamic_charge_spin: bool,
) -> Artifact:
    """Publish from the mesh leader after every rank accepts the same program."""
    from deepmd import (
        deploy,
        infer,
    )
    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.integrations.potential.freeze import (
        select_potential,
    )
    from deepmd.tensors.device import (
        resolve_device,
    )

    config = model.domain
    group = config.mesh.get_group()
    signature = None
    try:
        selected, path, outputs = select_potential(
            source, destination, task=task, host="nvalchemi", scope="domain"
        )
        target = execution.Target(resolve_device(device), "domain")
        with infer.open_session(selected.model, device=target.device) as session:
            signature = (
                session.state_digest(),
                selected.task,
                outputs,
                path.absolute(),
                target.device.type,
                config.grid_dims,
                config.effective_ghost_width(),
                dynamic_charge_spin,
            )
    finally:
        agree(group, signature, "model, task, destination or execution target")

    def inspect_stage(staged: StagedArtifact) -> None:
        stage = _broadcast(
            group, (staged.path.absolute(), staged.identity, staged.domain_checks)
        )
        _accept(model, stage, accept)

    # The leader sends a stage, then a publication decision. A failure before
    # the callback sends only the failure decision, releasing waiting readers.
    final = None
    if group.rank() == 0:
        try:
            artifact = deploy.freeze(
                selected,
                path,
                entries=((execution.Request(outputs=outputs), target),),
                compression="auto",
                dynamic_charge_spin=dynamic_charge_spin,
                accept=inspect_stage,
            )
            final = artifact.path
        finally:
            _broadcast(group, final)
        return artifact

    stage = _broadcast(group, None)
    if stage is None:
        raise RuntimeError("NVALCHEMI program generation failed on the writer.")
    try:
        info = _accept(model, stage, accept)
    finally:
        final = _broadcast(group, None)
    if final is None:
        raise RuntimeError("NVALCHEMI program publication failed on the writer.")
    return Artifact(final, info)
