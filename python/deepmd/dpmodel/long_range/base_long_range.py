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

from deepmd.config.model import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.plugin import (
    PluginRegistry,
    PluginVariant,
)


def check_long_range_support(descriptor: Any) -> None:
    """Admit only the descriptors whose combination with long-range modules is validated.

    Each module declares which graph features it requires from the descriptor.

    Parameters
    ----------
    descriptor
        The descriptor of the atomic model receiving the long-range module.

    Raises
    ------
    NotImplementedError
        If the descriptor is not among the validated ones.
    """
    from deepmd.dpmodel.descriptor.dpa4 import (
        DescrptDPA4,
    )
    from deepmd.dpmodel.descriptor.dpa4c import (
        DescrptDPA4C,
    )

    if not isinstance(descriptor, (DescrptDPA4, DescrptDPA4C)):
        raise NotImplementedError(
            "long-range modules are currently validated with the DPA4 and "
            f"DPA4C descriptors only, got {type(descriptor).__name__}"
        )


class BaseLongRange(NativeOP, PluginVariant, PluginRegistry, registry="long range"):
    """Long-range contribution to the atomic energy of a descriptor-fitting model.

    A long-range module reads the requested descriptor features and
    the topologies it declares, and returns an energy per
    node in eV. The atomic model adds it to the output of its energy
    fitting before the output statistics and masks, so every consumer of
    the atomic model sees one complete potential. The module owns the
    attribution of its energy to the nodes; the per-frame energy is their
    sum.
    """

    @abstractmethod
    def required_topologies(self) -> tuple[str, ...]:
        """Names of the topologies the module reads beside the neighbor graph."""

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the topologies, by name; none by default."""
        return {}

    def requires_l1(self) -> bool:
        """Whether the interaction reads Cartesian features of shape (N, 3, C)."""
        return False

    @abstractmethod
    def uses_charge_spin(self) -> bool:
        """Whether the module reads the frame-level charge/spin condition."""

    def call(self, *args: Any, **kwargs: Any) -> Array:
        return self.call_graph(*args, **kwargs)

    @abstractmethod
    def call_graph(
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
            Frame charge/spin condition with shape ``(nf, 2)``, defaults
            resolved, when the model takes one.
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
        stat_file_path: DPPath | None = None,
    ) -> None:
        """Compute all network and topology statistics of the module."""
        self.compute_network_input_stats(merged, protection, stat_file_path)

    def compute_network_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: DPPath | None = None,
    ) -> None:
        """Compute the input statistics of the networks of the module."""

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
            f"{type(self).__name__} cannot be specialized to a charge/spin "
            "condition, which the compression of the model requires"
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
