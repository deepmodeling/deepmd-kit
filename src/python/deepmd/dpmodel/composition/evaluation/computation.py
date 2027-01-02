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
    Any,
    Literal,
    Protocol,
)

import numpy as np

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    Array,
    Output,
    QuantitySpec,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    FrameExchange,
)
from deepmd.tensors.array_api import (
    xp_uniform,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.conditions.charge_state import (
        ChargeStateSource,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        CandidateSearch,
    )


@dataclass(frozen=True, slots=True)
class Response:
    """Identify the source of a negative first derivative or energy curvature."""

    source: str
    kind: Literal["force", "force_mag", "virial", "atom_virial", "hessian", "hvp"]
    site: str | None = None


@dataclass(slots=True)
class DirectValues:
    """One evaluation, before physical derivatives and output selection."""

    outputs: dict[str, Output] = field(default_factory=dict)
    features: dict[str, Array] = field(default_factory=dict)
    output_validity: dict[str, Array] = field(default_factory=dict)
    feature_validity: dict[str, Array] = field(default_factory=dict)
    output_contributions: dict[str, Array] = field(default_factory=dict)
    feature_contributions: dict[str, Array] = field(default_factory=dict)


@dataclass(slots=True)
class FeatureOutputs:
    """Features produced by a single learned term on its physical graph.

    The contributing rows of a frame sum may exclude real atoms that still
    have valid local features. Only a feature-only request stops before
    evaluating the final prediction.
    """

    names: tuple[str, ...]
    only: bool
    values: dict[str, Array] = field(default_factory=dict)
    contributors: Array | None = None

    @property
    def needs_fitting(self) -> bool:
        return "atomic_feature" in self.names or "structural_feature" in self.names


class Neighborhood(Protocol):
    """Build one selected graph and map the physical rows to input slots."""

    def __call__(
        self, frames: AtomicFrames, *, candidates: "CandidateSearch | None" = None
    ) -> tuple["NeighborGraph", Array, Array]: ...


class GraphComputation(Protocol):
    """Evaluate the graph with optional differentiable interaction geometry."""

    def __call__(
        self,
        frames: AtomicFrames,
        graph: "NeighborGraph",
        nodes: Array,
        index: Array,
        *,
        exchange: FrameExchange | None = None,
        bind_topologies: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        mat_draws: tuple[Array | None, ...] | None = None,
    ) -> DirectValues: ...


def sample_mat(
    terms: tuple[bool, ...],
    like: Array,
    nframes: int,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[Array | None, ...]:
    """Draw once per physical frame and expert term in learned-term order."""
    return tuple(
        xp_uniform(like, nframes, rng=rng) if active else None for active in terms
    )


@dataclass(frozen=True, slots=True)
class Computation:
    """The selected function reads current model state on every call.

    A deterministic computation may be replayed at both displaced geometries
    of a force difference with the same parameters and external conditions.
    With a local neighborhood, compute receives the graph, node types and
    physical slot indices after the frames. Contact history observes the
    central neighborhood once, independently of displaced evaluations.
    A magnetic model selects active rows by physical type, including sites
    where the moment vanishes. A paired-site calculation also provides
    its Cartesian offsets in Å, with the same shape as the positions,
    so an external neighbor search can cover both displaced endpoints.
    Boundaries list the accepted values of the periodic flag. A local
    cutoff in Å permits external candidates, with stable site identities
    for bounded neighborhoods. Frame size limits count real atoms only.
    Single-precision outputs depend on float32 arithmetic even when both
    the parameters and the delivered results have double precision.
    A training computation declares whether any differentiable descriptor
    region accepts the precision selected by the training schedule.
    Operation precisions identify internal dtypes required independently
    of the input arrays and model state, such as a frame sum in float64.
    Edge geometry exposes the active views and vector precisions consumed
    by local terms when checking finite differences.
    """

    compute: Callable[[AtomicFrames], DirectValues] | GraphComputation
    frame_requirements: FrameRequirements = field(default_factory=FrameRequirements)
    deterministic: bool = False
    type_map: tuple[str, ...] | None = None
    boundaries: tuple[bool, ...] = (False,)
    topologies: tuple[str, ...] = ()
    cutoff: float | None = None
    bounded_neighbors: bool = False
    min_frame_size: int = 0
    max_frame_size: int | None = None
    charge_state_source: "ChargeStateSource | None" = None
    mat_terms: tuple[bool, ...] = ()
    neighborhood: Neighborhood | None = None
    virial_geometry: (
        Callable[
            [AtomicFrames, "NeighborGraph", Array],
            tuple["NeighborGraph", Array | None, Array | None],
        ]
        | None
    ) = None
    single_precision_outputs: frozenset[str] = frozenset()
    training_autocast: bool = False
    magnetic_mask: Callable[[Array], Array] | None = None
    site_offsets: Callable[[AtomicFrames], Array] | None = None
    observe_contacts: Callable[["NeighborGraph", Array], None] | None = None
    operation_precisions: Mapping[str, str] = field(default_factory=dict)
    edge_geometry: (
        Callable[["NeighborGraph", Array], list[tuple["NeighborGraph", str | None]]]
        | None
    ) = None

    @property
    def fixed_charge_spin(self) -> tuple[float, float] | None:
        """Return the declared restriction, including for dynamic embeddings."""
        source = self.charge_state_source
        return None if source is None else source.fixed_charge_spin

    def draw_mat(
        self, like: Array, nframes: int, *, rng: np.random.Generator | None = None
    ) -> tuple[Array | None, ...] | None:
        """Sample one routing decision for the prediction and its parameter pullback."""
        if not self.mat_terms:
            return None
        return sample_mat(self.mat_terms, like, nframes, rng=rng)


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
