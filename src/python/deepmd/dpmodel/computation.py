# SPDX-License-Identifier: LGPL-3.0-or-later
"""Direct predictions and the physical responses defined by a model."""

from collections.abc import (
    Callable,
    Mapping,
)
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
)

from deepmd.quantities import (
    Array,
    Output,
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )


@dataclass(frozen=True, slots=True)
class Response:
    """Identify the source of a negative first derivative or energy curvature."""

    source: str
    kind: Literal["force", "virial", "hessian", "hvp"]


@dataclass(slots=True)
class DirectValues:
    """One evaluation, before physical derivatives and output selection."""

    outputs: dict[str, Output] = field(default_factory=dict)
    features: dict[str, Array] = field(default_factory=dict)
    output_validity: dict[str, Array] = field(default_factory=dict)
    feature_validity: dict[str, Array] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Computation:
    """The selected function reads current model state on every call.

    A deterministic computation may be replayed at both displaced geometries
    of a force difference with the same parameters and external conditions.
    With a local neighborhood, compute receives the graph, node types and
    source slot indices after the frames. Contact history observes the
    central neighborhood once, independently of displaced evaluations.
    """

    compute: (
        Callable[[AtomicFrames], DirectValues]
        | Callable[[AtomicFrames, "NeighborGraph", Array, Array], DirectValues]
    )
    frame_requirements: FrameRequirements = field(default_factory=FrameRequirements)
    deterministic: bool = False
    type_map: tuple[str, ...] | None = None
    neighborhood: (
        Callable[[Array, Array, Array | None], tuple["NeighborGraph", Array, Array]]
        | None
    ) = None
    observe_contacts: Callable[["NeighborGraph", Array], None] | None = None


class Model(Protocol):
    """Physical quantities and simultaneous computations offered by a model."""

    output_specs: Mapping[str, QuantitySpec]
    feature_specs: Mapping[str, QuantitySpec]
    responses: Mapping[str, Response]

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        """Select the calculation shared by the requested values."""
        ...
