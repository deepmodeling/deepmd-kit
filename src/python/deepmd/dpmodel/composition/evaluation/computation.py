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

import array_api_compat

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    Array,
    Output,
    QuantitySpec,
)
from deepmd.tensors.array_api import (
    xp_uniform,
)

if TYPE_CHECKING:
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


class RowExchange(Protocol):
    """Refresh halo features with an adjoint that accumulates on their owners."""

    def exchange(self, rows: Array, /) -> Array:
        """Exchange a contiguous matrix of owned and halo features."""
        ...


class FrameExchange(RowExchange, Protocol):
    """Share the long-range interactions of one partitioned frame."""

    owned: int

    def frame_sum(self, share: Array) -> Array:
        """Sum shares of the same physical frame across all domains."""
        ...

    def sum_sources(
        self, owned: Array, interaction: Callable[[Array, Array, bool], Array]
    ) -> Array:
        """Sum each owned target's interactions with all sources in the frame."""
        ...


@dataclass(frozen=True, slots=True)
class SiteExchange:
    """Map each physical communication row to one real and one virtual site.

    The two columns of ``pairs`` index the descriptor's node table, excluding
    isolated reference rows. The transport retains physical atom order.
    """

    physical: RowExchange
    pairs: Array

    def exchange(self, rows: Array, /) -> Array:
        """Exchange both sites together, leaving isolated reference rows local."""
        xp = array_api_compat.array_namespace(rows)
        # Keep an explicit atom axis even when a domain has no rows.
        paired = rows[self.pairs]
        shape = (self.pairs.shape[0], 2 * rows.shape[1])
        received = self.physical.exchange(xp.reshape(paired, shape))
        result = xp.astype(rows, rows.dtype, copy=True)
        result[self.pairs] = xp.reshape(received, paired.shape)
        return result


def has_local_mapping(exchange: RowExchange) -> bool:
    """Whether every image has an owner in the same batch."""
    physical = exchange.physical if isinstance(exchange, SiteExchange) else exchange
    return getattr(physical, "owner_index", None) is not None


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
    terms: tuple[bool, ...], like: Array, nframes: int
) -> tuple[Array | None, ...]:
    """Draw once per physical frame and expert term in learned-term order."""
    return tuple(xp_uniform(like, nframes) if active else None for active in terms)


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
    fixed_charge_spin: tuple[float, float] | None = None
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

    def draw_mat(self, like: Array, nframes: int) -> tuple[Array | None, ...] | None:
        """Sample one routing decision for the prediction and its parameter pullback."""
        if not self.mat_terms:
            return None
        return sample_mat(self.mat_terms, like, nframes)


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
