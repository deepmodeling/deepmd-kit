# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    abstractmethod,
)
from typing import (
    Any,
    ClassVar,
    NoReturn,
)

from deepmd.config.model import (
    FITTING_TYPE_ALIASES,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.binding import (
    AtomicComponent,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
)


class BaseFitting(NativeOP, AtomicComponent, registry="fitting"):
    """Define the features, outputs and state of an atomic fitting network."""

    _aliases = FITTING_TYPE_ALIASES

    full_graph_head: ClassVar[bool] = False
    """Whether the head accepts ragged batches with full cutoff neighborhoods."""

    requires_rotation: ClassVar[bool] = False
    """Whether the fitting requires the descriptor rotation matrix."""

    uses_output_statistics: bool = True
    """Whether the atomic model fits and applies per-output calibration."""

    vacuum_ref: bool = False
    """Whether every atom is referenced to the isolated atom of its type.

    A fitting that sets it takes the vacuum descriptor of every type in
    its forward; the default holds for fittings without the option.
    """

    def needs_vacuum_descriptor(self) -> bool:
        """Whether the forward takes the vacuum descriptor of every type from the descriptor."""
        return False

    @abstractmethod
    def output_def(self) -> FittingOutputDef:
        """Return the quantities predicted by this fitting network."""
        pass

    @abstractmethod
    def call(
        self,
        descriptor: Array,
        atype: Array,
        gr: Array | None = None,
        g2: Array | None = None,
        h2: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
    ) -> dict[str, Array]:
        """Calculate fitting."""
        pass

    def compute_output_stats(self, merged: Any) -> NoReturn:
        """Update the output bias for fitting net."""
        raise NotImplementedError

    def reinit_exclude(self, exclude_types: list[int] = []) -> None:
        """Reinitialize the per-type output exclusion list.

        Concrete default for fittings without exclusion support: an
        empty list is a no-op; a non-empty list raises, because
        silently ignoring a requested exclusion would degrade the
        model without any signal.

        Parameters
        ----------
        exclude_types
            Atom types whose fitting output is excluded.

        Raises
        ------
        NotImplementedError
            If ``exclude_types`` is non-empty and this fitting does
            not support atom-type exclusion.
        """
        if exclude_types:
            raise NotImplementedError(
                "this fitting does not support atom-type exclusion"
            )

    @abstractmethod
    def get_type_map(self) -> list[str]:
        """Get the name to each type of atoms."""
        pass

    @abstractmethod
    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        pass

    @abstractmethod
    def serialize(self) -> dict:
        """Serialize this fitting network to a portable record."""
        pass
