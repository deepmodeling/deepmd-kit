# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from deepmd.dpmodel.definition.registry import (
    PluginRegistry,
    PluginVariant,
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


class BaseLongRange(Module, PluginVariant, PluginRegistry, registry="long_range"):
    """Long-range contribution to the atomic energy of a descriptor-fitting model.

    A long-range module declares the topologies (:meth:`required_topologies`),
    optional degree-one Cartesian features (:meth:`requires_l1`) and frame
    charge/spin conditioning (:meth:`uses_charge_spin`) it reads, and returns
    an extensive energy per node with shape ``(N, 1)`` in eV. The atomic model
    validates these requirements at assembly time and adds the contribution to
    the energy fitting on physical nodes before output statistics and masks, so
    forces, virials and exact second derivatives follow by differentiating one
    complete potential with respect to descriptor features and topology leaves.

    Implementations own the attribution of their energy to nodes and must keep
    masked nodes (``node_mask == False``, including padding and non-owned halo
    rows) inactive so they neither generate interactions nor leak energy onto
    owned atoms. When combined with a vacuum-referenced fitting, the atomic
    model subtracts only local isolated-atom references, so an isolated
    non-periodic atom with no active pairs contributes zero long-range energy.
    """

    @abstractmethod
    def required_topologies(self) -> tuple[str, ...]:
        """Unique, non-empty topology names read beside the neighbor graph."""

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the topologies, by name; none by default."""
        return {}

    def requires_invariant(self) -> bool:
        """Whether the interaction energy depends on the scalar node features."""
        return True

    def requires_l1(self) -> bool:
        """Whether the interaction reads Cartesian features of shape (N, 3, C)."""
        return False

    def _couples_frame(self) -> bool:
        """Whether a single interaction reads features across the entire frame."""
        return True

    def _cancelled_parameters(self) -> set[Array]:
        """Return parameters eliminated by exact constraints on the interaction."""
        return set()

    @abstractmethod
    def uses_charge_spin(self) -> bool:
        """Whether the module reads the frame-level charge/spin condition."""

    @abstractmethod
    def forward(
        self,
        descriptor: Array,
        atype: Array,
        node_mask: Array,
        n_node: Array,
        topologies: dict[str, Any],
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        l1: Array | None = None,
    ) -> Array:
        """Evaluate the atomic energy of the module on the flat node axis.

        Parameters
        ----------
        descriptor
            Invariant node features with shape ``(N, dim_descrpt)``.
        atype
            Node types with shape ``(N,)``; invalid nodes carry any valid
            type.
        node_mask
            Nodes carrying fields with shape ``(N,)``: the real and owned
            nodes.
        n_node
            Per-frame node counts with shape ``(nf,)``.
        topologies
            The topologies of :meth:`required_topologies` by name.
        fparam
            Frame parameters with shape ``(nf, numb_fparam)``, defaults
            resolved.
        aparam
            Atomic parameters with shape ``(N, numb_aparam)``.
        charge_spin
            Total charge and spin multiplicity with shape ``(nf, 2)``,
            including any configured defaults.
        l1
            Requested Cartesian features with shape ``(N, 3, C1)``.

        Returns
        -------
        Array
            The atomic energy with shape ``(N, 1)``, in eV.
        """

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: StatCache | None = None,
    ) -> None:
        """Compute all network and topology statistics of the module."""
        self.compute_network_input_stats(merged, protection, stat_file_path)

    def compute_network_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: StatCache | None = None,
    ) -> None:
        """Compute the input statistics of the networks of the module."""

    def validate_type_map(self, type_map: list[str]) -> None:
        """Check the element requirements of type-dependent readouts."""

    def change_type_map(self, type_map: list[str]) -> None:
        """Remap the type-dependent state of the module to a new type map."""

    def set_case_embd(self, case_idx: int) -> None:
        """Select the case embedding of the networks of the module."""

    def fold_charge_state(self, charge_spin: list[float]) -> None:
        """Specialize the module to one frame charge/spin condition.

        Called when the descriptor of the model is compressed, which folds
        the condition into its tables, for a module whose
        :meth:`uses_charge_spin` holds.

        Raises
        ------
        NotImplementedError
            If the module cannot be specialized.
        """
        raise NotImplementedError(
            "Compression requires folding the charge and spin multiplicity "
            f"into the model. {type(self).__name__} does not support this operation."
        )

    def charge_state_constants(self) -> list[Array]:
        """The tensors that carry the folded charge/spin condition.

        A deployment that serves another condition writes the outputs of
        :meth:`rebuild_charge_state` over them, in this order.
        """
        return []

    def rebuild_charge_state(self, charge_spin: Array) -> list[Array]:
        """Build the tensors of :meth:`charge_state_constants` for a condition.

        Parameters
        ----------
        charge_spin
            The condition with shape ``(1, 2)``.
        """
        return []

    @abstractmethod
    def serialize(self) -> dict:
        """Serialize the module to a dict."""

    @classmethod
    def deserialize(cls, data: dict) -> "BaseLongRange":
        """Restore a long-range contribution from its registered model type."""
        implementation = cls.get_class_by_type(data["type"])
        if implementation is cls:
            raise NotImplementedError(f"Not implemented in class {cls.__name__}")
        return implementation.deserialize(data)
