# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit state declarations for shared NumPy and trainable components."""

from collections.abc import (
    Iterable,
)
from types import (
    ModuleType,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
)

from deepmd.components import (
    PluginRegistry,
    PluginVariant,
    j_get_type,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.nn.expert_route import (
        ExpertScenario,
    )


class AtomicComponent(PluginVariant, PluginRegistry):
    """A descriptor or fitting network with optional task and element weights.

    The portable registry selects the physical definition. A trainable
    registry binds that same definition to the implementation that owns
    the parameters. Both construction and record loading use this lookup.
    """

    # Level zero binds the complete component. Partial sharing requires
    # a component-specific binding in the trainable implementation.
    shared_levels: ClassVar[tuple[int, ...]] = (0,)

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls is cls._registry_owner:
            cls = cls.get_class_by_type(j_get_type(kwargs, cls._registry_name))
        return object.__new__(cls)

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        """Read the component type from a portable record."""
        if cls is cls._registry_owner:
            return cls.get_class_by_type(data["type"]).deserialize(data)
        raise NotImplementedError(f"Not implemented in class {cls.__name__}")

    def has_experts(self) -> bool:
        """Whether the forward accepts expert conditions for task-dependent weights."""
        return False

    def has_expert_router(self) -> bool:
        """Whether a learned router combines experts for each condition."""
        return False

    def router_reads_state(self) -> bool:
        """Whether routing depends on the electronic state of the frame."""
        return False

    def slot_elements(self) -> list[str] | None:
        """Return elements in slot order, or None without element increments."""
        return None

    def merge_experts(self, scenario: "ExpertScenario") -> Self:
        """Fold task and expert increments into the weights for one scenario.

        A component without experts already uses the same weights for every
        scenario. Components with experts may retain the selected elements'
        increments after folding the router.
        """
        return self

    def expert_options(self) -> dict[str, Any]:
        """Return the expert configuration of the current weights."""
        return {}

    def branch_local_parameters(self) -> list[Any]:
        """Return the parameters each task retains when sharing this component."""
        return []

    def element_banks(self) -> tuple[list[Any], list[int]]:
        """Return element-specific weights and the slot of every atom type.

        Slot zero has no row. A positive slot z selects row z - 1, so only
        rows corresponding to elements in the batch need gradient reduction.
        """
        return [], []


def layers(owner: Any) -> ModuleType:
    """Select the network constructors of a component or its class."""
    provider = getattr(owner, "_network_layers", None)
    if provider is not None:
        return provider()
    from deepmd.dpmodel.nn import (
        network,
    )

    return network


def set_buffer(owner: Any, name: str, value: Any, *, persistent: bool = True) -> None:
    """Store an array that follows its component without an optimizer slot."""
    bind = getattr(owner, "_bind_buffer", None)
    if bind is None:
        setattr(owner, name, value)
    else:
        bind(name, value, persistent)


def set_parameter(owner: Any, name: str, value: Any, *, trainable: bool = True) -> None:
    """Declare an optimizer parameter with the given training policy."""
    bind = getattr(owner, "_bind_parameter", None)
    if bind is None:
        setattr(owner, name, value)
    else:
        bind(name, value, trainable)


def set_module(owner: Any, name: str, child: Any) -> None:
    """Attach a child whose trainable state belongs to this component."""
    register = getattr(owner, "add_module", None)
    if register is None:
        setattr(owner, name, child)
    else:
        register(name, child)


def module_list(owner: Any, items: Iterable) -> Any:
    """Register ordered child modules with their numeric checkpoint keys."""
    return getattr(owner, "_module_list", list)(items)


def buffer_list(owner: Any, items: Iterable) -> Any:
    """Bind a sequence of persistent non-parameter tensors."""
    return getattr(owner, "_buffer_list", list)(items)


def parameter_list(owner: Any, items: Iterable, *, trainable: bool = True) -> Any:
    """Bind a sequence of homogeneous weight tensors."""
    bind = getattr(owner, "_parameter_list", None)
    if bind is None:
        return list(items)
    return bind(items, trainable)
