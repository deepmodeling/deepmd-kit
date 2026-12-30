# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the charge-state update program to the constants of the host trace."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from deepmd.export.snapshot import (
        ExportSnapshot,
    )


class ChargeStateRebuild(torch.nn.Module):
    """Rebuild both parts of a conditioned readout from one frame state."""

    def __init__(
        self, descriptor: torch.nn.Module, long_range: torch.nn.Module | None
    ) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.long_range = long_range

    @classmethod
    def for_model(
        cls, snapshot: ExportSnapshot, metadata: dict[str, Any]
    ) -> ChargeStateRebuild | None:
        """Detect tables bound to one charge state in the learned term of the model."""
        if not metadata["has_chg_spin_ebd"] or metadata["dim_chg_spin"] != 0:
            return None
        parts = (
            snapshot.route.parts
            if snapshot.route is not None
            else snapshot.model.atomic_model.fused_decomposition()
        )
        if parts is None or parts[0] is None:
            return None
        learned, _ = parts
        descriptor = learned.descriptor
        constants = getattr(descriptor, "charge_state_constants", None)
        if constants is None or not constants():
            return None
        if metadata["has_comm_artifact"]:
            raise ValueError(
                "A separate MPI program has independent constants and cannot "
                "share charge-state updates. For single-rank inference, "
                "use dp freeze --single-rank."
            )
        long_range = learned.long_range
        if long_range is not None and not long_range.charge_state_constants():
            long_range = None
        return cls(descriptor, long_range)

    def forward(self, charge_spin: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return descriptor tables followed by any long-range constants."""
        tables = self.descriptor.rebuild_charge_state(charge_spin)
        if self.long_range is None:
            return tables
        return (*tables, *self.long_range.rebuild_charge_state(charge_spin))

    def constants(self, program: torch.export.ExportedProgram) -> list[str]:
        """Map rebuild outputs to lifted constants by identity before device transfer.

        Independently mutable tables can have identical shape and contents.
        make_fx retains the tensors of the tracing model, including buffers
        lifted positionally. Empty outputs do not update a constant.
        """
        names = {id(tensor): name for name, tensor in program.state_dict.items()}
        artifacts = list(self.descriptor.charge_state_constants())
        if self.long_range is not None:
            artifacts.extend(self.long_range.charge_state_constants())
        result = []
        for i, tensor in enumerate(artifacts):
            if not tensor.numel():
                result.append("")
            elif (name := names.get(id(tensor))) is not None:
                result.append(name)
            else:
                raise RuntimeError(
                    f"Charge-state output {i} has no corresponding lifted constant"
                )
        return result

    def export(self, device: torch.device) -> torch.export.ExportedProgram:
        """Trace the independent rebuild program on the primary lower's host tensors."""
        sample = torch.tensor(
            [self.descriptor.get_default_chg_spin()],
            dtype=torch.float32,
            device="cpu",
        )
        program = torch.export.export(self, (sample,))
        if device.type != "cpu":
            from deepmd.execution.programs.archive import (
                place_program,
            )

            program = place_program(program, device, set())
        return program
