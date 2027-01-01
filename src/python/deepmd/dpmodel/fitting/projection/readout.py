# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
    Iterator,
)
from typing import (
    Any,
    ClassVar,
)

from deepmd.dpmodel.definition.names import (
    FITTING_TYPE_ALIASES,
)
from deepmd.dpmodel.definition.registry import (
    AtomicComponent,
)
from deepmd.dpmodel.elements.output_bias import (
    add_type_bias,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
)
from deepmd.tensors.array_api import (
    Array,
)


class BaseFitting(Module, AtomicComponent, registry="fitting"):
    """Define the features, outputs and state of an atomic fitting network."""

    _aliases = FITTING_TYPE_ALIASES

    full_graph_head: ClassVar[bool] = False
    """Whether the head accepts ragged batches with full cutoff neighborhoods."""

    requires_rotation: ClassVar[bool] = False
    """Whether the fitting requires the descriptor rotation matrix."""

    uses_output_scale: ClassVar[bool] = False
    """Whether calibration multiplies raw outputs by the fitted deviation."""

    uses_output_statistics: bool = True
    """Whether the atomic model estimates and stores output statistics."""

    calibrate_output: Callable[[Array, Array, Array, Array], Array] | None = (
        staticmethod(add_type_bias)
    )
    """Map (prediction, types, bias, std) to physical units, or None for raw outputs."""

    vacuum_ref: bool = False
    """Whether every atom is referenced to the isolated atom of its type.

    A fitting that sets it takes the vacuum descriptor of every type in
    its forward; the default holds for fittings without the option.
    """

    @property
    def allows_preset_bias(self) -> bool:
        """Whether the fitted output can carry an assigned bias."""
        return self.uses_output_statistics and self.calibrate_output is not None

    def parameter_types(self) -> Iterator[tuple[Array, set[int], set[int]]]:
        """Yield fitting parameters and their site types for values and responses.

        The first set selects the sites whose predictions can depend on the
        parameter. The second selects the sites whose geometry derivatives
        can depend on it. Omitted parameters use ordinary autograd participation.
        """
        return iter(())

    def needs_vacuum_descriptor(self) -> bool:
        """Whether the head needs a descriptor for each isolated reference atom."""
        return False

    def _affine_descriptor(self) -> bool:
        """Whether the response reads only descriptor variations at fixed conditions."""
        return False

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> dict[str, Array]:
        """Predict the quantities declared by this fitting network."""

    @abstractmethod
    def output_def(self) -> FittingOutputDef:
        """Return the quantities predicted by this fitting network."""

    def get_dim_fparam(self) -> int:
        """Return the number of conditioning values per frame."""
        return 0

    def get_dim_aparam(self) -> int:
        """Return the number of conditioning values per atom."""
        return 0

    def has_default_fparam(self) -> bool:
        """Whether omitted frame parameters have a default."""
        return False

    def get_default_fparam(self) -> list[float] | None:
        """Return the default frame parameters when configured."""
        return None

    def get_sel_type(self) -> list[int]:
        """Return the contributing types, or an empty list for all types."""
        return []

    def get_distinguish_types(self) -> bool:
        """Whether to estimate output statistics separately for each type."""
        return True

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: StatCache | None = None,
    ) -> None:
        """Calibrate inputs for heads that normalize dataset conditions."""

    def reinit_exclude(self, exclude_types: list[int] | None = None) -> None:
        """Reject excluded types unless the head implements an exclusion mask."""
        if exclude_types:
            raise NotImplementedError(
                f"{type(self).__name__} does not support excluded types."
            )

    @abstractmethod
    def get_type_map(self) -> list[str]:
        """Return the element names in type order."""

    def validate_type_map(self, type_map: list[str]) -> None:
        """Check element requirements before remapping any part of a model."""
        if not type_map:
            raise ValueError("A fitting requires at least one type.")

    @abstractmethod
    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder fitting state by element. Built-in heads supply their own defaults."""

    @abstractmethod
    def serialize(self) -> dict:
        """Serialize this fitting network to a portable record."""
