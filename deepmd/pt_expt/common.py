# SPDX-License-Identifier: LGPL-3.0-or-later
"""Module construction and state management for PyTorch models.

This module provides the core infrastructure for automatically wrapping dpmodel
classes (array_api_compat-based) as PyTorch modules. The key insight is to
detect attributes by their **value type** rather than by hard-coded names:

- numpy arrays → torch buffers (persistent, unless the owning class lists the
  array in ``CONFIG_DERIVED_ARRAYS``)
- dpmodel objects → pt_expt torch.nn.Module wrappers (via registry lookup)
- None values → clear existing buffers

This eliminates the need to manually enumerate attribute names in each wrapper's
__setattr__ method, making the codebase more maintainable when dpmodel adds
new attributes.
"""

from collections.abc import (
    Callable,
    Iterable,
    Iterator,
)
from functools import (
    cache,
    wraps,
)
from itertools import (
    chain,
)
from typing import (
    Any,
    TypeVar,
    overload,
)

import numpy as np
import torch

from deepmd.dpmodel.atomic_model import (
    BaseAtomicModel,
    DPAtomicModel,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.descriptor.base_descriptor import BaseDescriptor as BaseDescriptorDP
from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
from deepmd.dpmodel.model.spin_model import SpinModel as SpinModelDP
from deepmd.utils.plugin import (
    check_graph_implementation,
)

# ---------------------------------------------------------------------------
# dpmodel → pt_expt converter registry
# ---------------------------------------------------------------------------
_Component = TypeVar("_Component")
_DPMODEL_TO_PT_EXPT: dict[type, Callable[[Any], torch.nn.Module | NativeOP]] = {}


def register_dpmodel_mapping(
    dpmodel_cls: type[_Component],
    converter: Callable[[_Component], torch.nn.Module | NativeOP],
) -> None:
    """Register an exact-type converter for a dpmodel component.

    The converter produces a PyTorch module for stateful components. Stateless
    operations can keep their original implementation.
    """
    _DPMODEL_TO_PT_EXPT[dpmodel_cls] = converter


@cache
def _register_converters() -> None:
    """Register built-in converters before wrapping a model component."""
    from deepmd.dpmodel.neighbor.env_mat import (
        EnvMat,
    )
    from deepmd.pt_expt.neighbor import (  # noqa: F401
        contact_clamp,
        exclude_mask,
    )
    from deepmd.pt_expt.nn import (  # noqa: F401
        inner_potential,
        network,
        type_embed,
    )

    # EnvMat is stateless and needs no PyTorch wrapper.
    register_dpmodel_mapping(EnvMat, lambda v: v)


def try_convert_module(value: Any) -> torch.nn.Module | NativeOP | None:
    """Convert a component by exact type, auto-wrapping unregistered NativeOPs.

    Registered components such as exclusion masks need not inherit NativeOP.
    Return None for values that require no conversion.
    """
    _register_converters()
    converter = _DPMODEL_TO_PT_EXPT.get(type(value))
    if converter is not None:
        return converter(value)
    if isinstance(value, NativeOP):
        return _auto_wrap_native_op(value)
    return None


# Cache of auto-wrapped classes so each dpmodel class is wrapped at most once.
_AUTO_WRAPPED_CLASSES: dict[type, type] = {}


def auto_wrapped_class(cls: type) -> type:
    """Return the cached ``torch_module`` auto-wrap of a dpmodel class.

    The backend binds child deserialization before applying ``torch_module``.
    The wrapped class is cached per dpmodel type.

    Invariant: construct this wrapped class directly whenever live,
    constructor-supplied components must retain non-serialized runtime
    state. Converting a populated raw dpmodel instance instead goes
    through the ``serialize()``/``deserialize()`` round-trip of
    ``_auto_wrap_native_op``, which preserves only the portable record.

    Parameters
    ----------
    cls : type
        The dpmodel NativeOP class to wrap.

    Returns
    -------
    type
        The ``torch_module``-wrapped subclass.
    """
    if cls not in _AUTO_WRAPPED_CLASSES:
        namespace: dict[str, Any] = {}
        if issubclass(cls, DPAtomicModel):
            from deepmd.pt_expt.descriptor import (
                BaseDescriptor,
            )
            from deepmd.pt_expt.runtime.precision import (
                descriptor_amp_context,
            )

            namespace["base_descriptor_cls"] = BaseDescriptor
            namespace["_descriptor_amp_context"] = staticmethod(descriptor_amp_context)
        if hasattr(cls, "_deserialize_child"):
            namespace["_deserialize_child"] = staticmethod(_deserialize_atomic_child)
        wrapped = type(cls.__name__, (cls,), namespace)
        _AUTO_WRAPPED_CLASSES[cls] = torch_module(wrapped)
    return _AUTO_WRAPPED_CLASSES[cls]


def _deserialize_atomic_child(data: dict) -> torch.nn.Module:
    """Validate each child against the capabilities of its PyTorch descriptor."""
    child_cls = BaseAtomicModel.get_class_by_type(data["type"])
    return auto_wrapped_class(child_cls).deserialize(data)


def _auto_wrap_native_op(value: NativeOP) -> torch.nn.Module:
    """Restore registered model types in the backend and wrap other NativeOPs.

    Parameters
    ----------
    value : NativeOP
        The dpmodel object to wrap.

    Returns
    -------
    torch.nn.Module
        The wrapped pt_expt module, deserialized from value's serialized state.
    """
    if isinstance(value, (BaseModelDP, SpinModelDP)):
        from deepmd.pt_expt.model import (
            BaseModel,
        )

        return BaseModel.deserialize(value.serialize())
    if isinstance(value, BaseDescriptorDP):
        from deepmd.pt_expt.descriptor import (
            BaseDescriptor,
        )

        return BaseDescriptor.deserialize(value.serialize())
    cls = type(value)
    wrapped_cls = auto_wrapped_class(cls)
    if not (hasattr(value, "serialize") and hasattr(wrapped_cls, "deserialize")):
        raise TypeError(
            f"Cannot auto-wrap {cls.__name__}: "
            "it must implement serialize()/deserialize() or be explicitly "
            "registered via register_dpmodel_mapping()."
        )
    return wrapped_cls.deserialize(value.serialize())


class BufferList(torch.nn.Module):
    """Hold tensors as persistent buffers behind the interface of a list.

    An index table moves with its module and enters the ``state_dict``, but no
    optimizer updates it, which makes it a buffer rather than a parameter. The
    entries are registered under their positions, the keys a
    ``torch.nn.ParameterList`` uses.

    Parameters
    ----------
    tensors : Iterable[torch.Tensor]
        The entries, in order.
    """

    def __init__(self, tensors: Iterable[torch.Tensor]) -> None:
        super().__init__()
        for index, tensor in enumerate(tensors):
            self.register_buffer(str(index), tensor)

    def __len__(self) -> int:
        return len(self._buffers)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._buffers[str(range(len(self))[index])]

    def __iter__(self) -> Iterator[torch.Tensor]:
        return iter(self._buffers.values())


def _try_convert_list(name: str, value: list) -> torch.nn.Module | None:
    """Try to convert a plain list to ModuleList, ParameterList or BufferList.

    Returns the converted container, or None if no conversion is needed
    (e.g., empty list, list of scalars/strings).
    """
    if not value:
        return None
    # List of (torch.nn.Module | NativeOP | None) with at least one module-like
    # entry → ModuleList (None entries are preserved: optional sub-modules such
    # as per-degree activations/norms are None when disabled).  Plain NativeOP
    # entries are converted first.
    if any(isinstance(v, (torch.nn.Module, NativeOP)) for v in value) and all(
        v is None or isinstance(v, (torch.nn.Module, NativeOP)) for v in value
    ):
        converted = []
        for v in value:
            if v is None or isinstance(v, torch.nn.Module):
                converted.append(v)
                continue
            c = try_convert_module(v)
            if c is None:
                raise TypeError(
                    f"Failed to convert {type(v).__name__} "
                    f"in list attribute '{name}'. Please call "
                    f"register_dpmodel_mapping for this type."
                )
            converted.append(c)
        return torch.nn.ModuleList(converted)
    # List of numpy arrays → ParameterList, or BufferList when every array is
    # an index table: a module's parameters are what an optimizer receives, and
    # sharded optimizers require them to share one floating-point type.
    if all(isinstance(v, np.ndarray) for v in value):
        from deepmd.pt_expt.kernels.utils import (
            parameter_device,
        )

        tensors = [torch.as_tensor(v, device=parameter_device()) for v in value]
        if not any(t.is_floating_point() or t.is_complex() for t in tensors):
            return BufferList(tensors)
        return torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    t, requires_grad=t.is_floating_point() or t.is_complex()
                )
                for t in tensors
            ]
        )
    return None


def _module_buffer_device(obj: torch.nn.Module, name: str) -> torch.device:
    """Device for a numpy array assigned as a buffer on ``obj``.

    Prefer the existing buffer of the same name when it already holds a
    tensor, then any parameter or non-None buffer on the module, then
    the current parameter device. Assignments after ``Module.to`` therefore keep residency
    with the module rather than jumping back to the process default device.
    """
    from deepmd.pt_expt.kernels.utils import (
        parameter_device,
    )

    if "_buffers" in obj.__dict__:
        existing = obj._buffers.get(name)
        if existing is not None:
            return existing.device
    for tensor in obj.parameters():
        return tensor.device
    for tensor in obj.buffers():
        if tensor is not None:
            return tensor.device
    return parameter_device()


def dpmodel_setattr(obj: torch.nn.Module, name: str, value: Any) -> tuple[bool, Any]:
    """Common __setattr__ logic for pt_expt wrappers around dpmodel classes.

    This function implements automatic attribute detection by value type, eliminating
    the need to hard-code attribute names in each wrapper's __setattr__ method. It
    handles three cases:

    1. **numpy arrays → torch buffers**: State such as statistics (davg, dstd) that
       is saved in state_dict and moved with .to(device). An array the owning
       class lists in ``CONFIG_DERIVED_ARRAYS`` becomes a NON-persistent buffer
       instead: it is either rebuilt by ``__init__`` from the configuration or
       resolved at export time, so adopting a stored copy would let a
       checkpoint override the value the model builds for itself.
    2. **None values → clear buffers**: Setting an existing buffer to None.
    3. **dpmodel objects → pt_expt modules**: Nested dpmodel objects like
       AtomExcludeMaskDP or NetworkCollectionDP are converted to their pt_expt
       wrappers via the registry.

    Parameters
    ----------
    obj : torch.nn.Module
        The pt_expt wrapper object whose attribute is being set. Must be a
        torch.nn.Module (caller should verify this).
    name : str
        The attribute name being set.
    value : Any
        The value being assigned. This function inspects the type to determine
        how to handle it.

    Returns
    -------
    handled : bool
        True if the attribute has been fully set (caller should NOT call
        super().__setattr__). False if the caller should forward the (possibly
        converted) value to super().__setattr__(name, value).
    value : Any
        The value to use. May be converted (e.g., dpmodel object → pt_expt module)
        or unchanged (e.g., scalar, list, or unregistered object).

    Notes
    -----
    **Why this design is safe:**

    - In dpmodel, all persistent arrays use `self.xxx = np.array(...)`. Scalars
      use `.item()`, lists use `.tolist()`. So `isinstance(value, np.ndarray)`
      reliably identifies buffer-worthy attributes.
    - A numpy array becomes a buffer on the module's current device (see
      :func:`_module_buffer_device`), not unconditionally on ``env.DEVICE``, so
      a later assignment after ``Module.to`` does not pull tensors back to the
      process default device.
    - torch.Tensor values assigned to existing buffers fall through to
      torch.nn.Module.__setattr__, which correctly updates them.
    - Exact-type converters take precedence over automatic wrapping of
      unregistered NativeOP instances.
    - The function checks `"_buffers" in obj.__dict__` to ensure the object has
      been initialized as a torch.nn.Module before attempting buffer operations.

    **Usage pattern:**

    Typical wrapper classes use this three-line pattern:

    >>> class MyWrapper(MyDPModel, torch.nn.Module):
    ...     def __setattr__(self, name, value):
    ...         handled, value = dpmodel_setattr(self, name, value)
    ...         if not handled:
    ...             super().__setattr__(name, value)

    Examples
    --------
    >>> # Case 1: numpy array → buffer
    >>> obj.davg = np.array([1.0, 2.0])  # becomes torch.Tensor buffer
    >>>
    >>> # Case 2: clear buffer
    >>> obj.davg = None  # sets buffer to None
    >>>
    >>> # Case 3: dpmodel object → pt_expt module
    >>> obj.emask = AtomExcludeMaskDP(...)  # becomes AtomExcludeMask module
    """
    # numpy array → torch buffer
    if isinstance(value, np.ndarray) and "_buffers" in obj.__dict__:
        tensor = torch.as_tensor(value, device=_module_buffer_device(obj, name))
        if name in obj._buffers:
            obj._buffers[name] = tensor
            return True, tensor
        # If the attribute already exists as a regular attribute (e.g. set to
        # None during __init__ and later reassigned as an ndarray in
        # deserialize), remove it first so register_buffer doesn't conflict.
        if hasattr(obj, name) and name not in obj._buffers:
            delattr(obj, name)
        obj.register_buffer(
            name,
            tensor,
            persistent=name not in getattr(type(obj), "CONFIG_DERIVED_ARRAYS", ()),
        )
        return True, tensor

    # clear an existing buffer to None
    if value is None and "_buffers" in obj.__dict__ and name in obj._buffers:
        obj._buffers[name] = None
        return True, None

    # list of modules / NativeOP / numpy arrays → ModuleList / ParameterList /
    # BufferList
    if isinstance(value, list) and "_modules" in obj.__dict__:
        converted_list = _try_convert_list(name, value)
        if converted_list is not None:
            return False, converted_list

    # dpmodel object → pt_expt module (uses auto-wrap for unregistered NativeOP)
    if "_modules" in obj.__dict__:
        if not isinstance(value, torch.nn.Module):
            converted = try_convert_module(value)
            if converted is not None:
                return False, converted

    return False, value


def register_buffer_replacing_slot(
    obj: torch.nn.Module, name: str, tensor: torch.Tensor
) -> None:
    """Register a buffer, replacing a same-named plain attribute if present.

    Some dpmodel base ``__init__``s declare a capability slot such as
    ``self.type_embd_data = None`` so its presence is a class property
    rather than a runtime accident (issue #5897). A torch-native
    compression path may later want to store the real value as a
    persistent buffer via ``torch.nn.Module.register_buffer`` directly
    (bypassing ``__setattr__``/``dpmodel_setattr``, e.g. because the
    value is already a computed ``torch.Tensor`` rather than a
    ``np.ndarray``). ``register_buffer`` raises ``KeyError`` if the name
    already exists as a plain (non-buffer) attribute, so remove it first.

    Parameters
    ----------
    obj : torch.nn.Module
        The pt_expt wrapper object to register the buffer on.
    name : str
        The buffer name.
    tensor : torch.Tensor
        The tensor value to store as a buffer.
    """
    if hasattr(obj, name) and name not in obj._buffers:
        delattr(obj, name)
    torch.nn.Module.register_buffer(obj, name, tensor)


def promote_buffers(
    module: torch.nn.Module, names: Iterable[str], trainable: bool
) -> None:
    """Re-register float buffers of a module as parameters.

    ``dpmodel_setattr`` registers every numpy attribute as a buffer; the
    learned ones among them are promoted here once the module is built or
    loaded.

    Parameters
    ----------
    module : torch.nn.Module
        The module that owns the buffers.
    names : Iterable[str]
        Names of the buffers; a name without a float buffer is skipped.
    trainable : bool
        Whether the parameters require gradients.
    """
    for name in names:
        buf = module._buffers.get(name)
        if buf is None or not buf.is_floating_point():
            continue
        del module._buffers[name]
        setattr(module, name, torch.nn.Parameter(buf, requires_grad=trainable))


def promote_trainable_tree(
    module: torch.nn.Module, attributes: dict[str, tuple[str, ...]]
) -> torch.nn.Module:
    """Expose learned arrays as parameters after construction or deserialization.

    Explicit parameter names on the owner take priority over the class table.
    Promotion precedes recursive freezing so a frozen parent covers every
    parameter in its subtree, including lists of learned matrices.
    """
    for child in module.modules():
        names = getattr(
            child, "parameter_names", attributes.get(type(child).__name__, ())
        )
        if names:
            promote_buffers(child, names, bool(getattr(child, "trainable", True)))
    for child in module.modules():
        if not getattr(child, "trainable", True):
            child.requires_grad_(False)
    return module


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def module_tensor_versions(module: torch.nn.Module) -> list[tuple[int, int]] | None:
    """Identify the current parameters and buffers without reading device data.

    Replacing a tensor changes its identity and an in-place update advances
    its version. Inference tensors have no version counter and cannot
    participate in a cache of derived weights.
    """
    versions = []
    for tensor in chain(module.parameters(), module.buffers()):
        if tensor.is_inference():
            return None
        versions.append((id(tensor), tensor._version))
    return versions


_Packed = TypeVar("_Packed")


def cached_inference_weights(
    owner: torch.nn.Module,
    prepare: Callable[[], _Packed],
    *,
    device: torch.device,
    layout: tuple[Any, ...],
    dependencies: tuple[torch.nn.Module, ...] = (),
) -> _Packed:
    """Reuse one set of derived weights on an evaluation module.

    The layout identifies all non-tensor choices, including requested
    features. Independent modules that contribute to the same packing,
    such as a pair potential, participate in the version check. Derived
    tensors are never registered as model parameters or buffers.
    """
    sources = (owner, *dependencies)
    key = []
    for module in sources:
        versions = None if module.training else module_tensor_versions(module)
        if versions is None:
            owner.__dict__.pop("_inference_weights", None)
            return prepare()
        key.append((id(module), versions))
    stamp = (device, layout, key)
    entry = owner.__dict__.get("_inference_weights")
    if entry is not None and entry[0] == stamp:
        return entry[1]

    # Drop stale tensors before preparing another device or a wider layout.
    owner.__dict__.pop("_inference_weights", None)
    del entry
    weights = prepare()
    owner.__dict__["_inference_weights"] = (stamp, weights)
    return weights


@overload
def to_torch_array(array: np.ndarray) -> torch.Tensor: ...


@overload
def to_torch_array(array: None) -> None: ...


@overload
def to_torch_array(array: torch.Tensor) -> torch.Tensor: ...


def to_torch_array(array: Any) -> torch.Tensor | None:
    """Convert input to a torch tensor on the pt_expt device.

    This utility function handles conversion from various array-like types (numpy
    arrays, torch tensors on different devices, etc.) to torch tensors on the
    configured parameter device.

    Parameters
    ----------
    array : Any
        The input to convert. Can be:
        - None (returns None)
        - torch.Tensor (moves to pt_expt device)
        - numpy array or array-like (converts to torch.Tensor on pt_expt device)

    Returns
    -------
    torch.Tensor or None
        The input as a torch tensor on the pt_expt device (env.DEVICE), or None
        if the input was None.

    Notes
    -----
    This function uses the same deferred import pattern as dpmodel_setattr to
    avoid circular dependencies. The env module determines the target device
    (typically CPU for pt_expt).

    Examples
    --------
    >>> import numpy as np
    >>> arr = np.array([1.0, 2.0, 3.0])
    >>> tensor = to_torch_array(arr)
    >>> tensor.device
    device(type='cpu')  # or whatever env.DEVICE is set to
    """
    from deepmd.pt_expt.kernels.utils import (
        parameter_device,
    )

    if array is None:
        return None
    if torch.is_tensor(array):
        return array.to(device=parameter_device())
    return torch.as_tensor(array, device=parameter_device())


def check_graph_model(cls: type) -> None:
    """Require a model to implement the graph lower or delegate its full interface."""
    graph = getattr(cls, "forward_common_lower_graph", None)
    if (
        (not callable(graph) and not hasattr(cls, "graph_model"))
        or getattr(graph, "__isabstractmethod__", False)
        or any(
            callable(getattr(cls, method, None))
            for method in (
                "call_lower",
                "call_common_lower",
                "forward_lower",
                "forward_common_lower",
            )
        )
    ):
        raise TypeError(
            f"PT-expt model {cls.__name__} must implement forward_common_lower_graph "
            "without a fixed-width neighbor-list lower."
        )


def torch_module(module: type) -> type[torch.nn.Module]:
    """Convert a dpmodel component to a torch.nn.Module.

    This decorator wraps a dpmodel class to make it a PyTorch module, handling
    initialization, attribute setting, and method delegation automatically.

    Atomic models consume graphs and invoke descriptor ``call_graph``
    methods. Standalone descriptor calls accept explicit neighbor rows
    and expose per-slot features through the shared ``call`` interface.

    Parameters
    ----------
    module : type
        The dpmodel component class to wrap.

    Returns
    -------
    type[torch.nn.Module]
        The torch.nn.Module with auto-generated delegation methods if applicable.

    Examples
    --------
    >>> @torch_module
    ... class MyModule(NativeOP):
    ...     pass  # forward() auto-generated from call() if it exists
    """
    if issubclass(module, (BaseModelDP, SpinModelDP)):
        check_graph_model(module)

    @wraps(module, updated=())
    class TorchModule(module, torch.nn.Module):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            torch.nn.Module.__init__(self)
            module.__init__(self, *args, **kwargs)
            # Convert any plain lists built incrementally during __init__.
            # (list.append() bypasses __setattr__, so dpmodel_setattr never
            # sees the complete list; we scan __dict__ here to catch them.)
            for name in list(self.__dict__):
                value = self.__dict__[name]
                if isinstance(value, list):
                    converted = _try_convert_list(name, value)
                    if converted is not None:
                        setattr(self, name, converted)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            # Ensure torch.nn.Module.__call__ drives forward() for export/tracing.
            return torch.nn.Module.__call__(self, *args, **kwargs)

        def __setattr__(self, name: str, value: Any) -> None:
            handled, value = dpmodel_setattr(self, name, value)
            if not handled:
                super().__setattr__(name, value)

        def train(self, mode: bool = True) -> "TorchModule":
            if mode:
                self.__dict__.pop("_inference_weights", None)
            return super().train(mode)

        def _load_from_state_dict(
            self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
        ) -> None:
            # A non-persistent buffer is configuration-derived: ``__init__``
            # already rebuilt it, so any archived copy is discarded rather than
            # reported as an unexpected key. This keeps checkpoints written
            # while the buffer was still persistent loadable, and keeps a
            # checkpoint from a differently configured model (e.g. a spin-free
            # pretraining, whose spin gate is all zero) from overriding it.
            for name in self._non_persistent_buffers_set:
                state_dict.pop(prefix + name, None)
            super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # Bias calibration evaluates all sampled frames in gradient-free batches.
    if hasattr(module, "_get_forward_wrapper_func"):

        def _get_forward_wrapper_func(
            self: Any, *, atomic_forward: Callable | None = None
        ) -> Callable:
            from deepmd.pt_expt.infer.auto_batch_size import (
                batch_stat_forward,
            )

            forward = module._get_forward_wrapper_func(
                self, atomic_forward=atomic_forward
            )
            return batch_stat_forward(forward)

        TorchModule._get_forward_wrapper_func = _get_forward_wrapper_func

    if issubclass(module, BaseAtomicModel):
        check_graph_implementation(module, "forward_atomic_graph", ("forward_atomic",))
        check_graph_implementation(
            module, "forward_common_atomic_graph", ("forward_common_atomic",)
        )
        # Both atomic entry points consume the same graph. The common entry
        # additionally applies masks, calibration and output statistics.
        TorchModule.forward_atomic = module.forward_atomic_graph
        TorchModule.forward_common_atomic = module.forward_common_atomic_graph
        TorchModule.forward = TorchModule.call = module.forward_common_atomic_graph
    elif hasattr(module, "call") and "forward" not in module.__dict__:
        TorchModule.forward = NativeOP.__call__

    # Auto-register dpmodel base → pt_expt converter so that auto-wrapped
    # parent objects (e.g. atomic models) get pt_expt sub-components instead
    # of generic dpmodel wrappers (which lack methods like enable_compression).
    if hasattr(TorchModule, "deserialize"):
        for base in module.__bases__:
            if (
                base is not NativeOP
                and issubclass(base, NativeOP)
                and hasattr(base, "serialize")
                and base not in _DPMODEL_TO_PT_EXPT
            ):
                # Capture TorchModule in closure via default arg
                def _converter(
                    v: NativeOP, _cls: type = TorchModule
                ) -> torch.nn.Module:
                    return _cls.deserialize(v.serialize())

                _DPMODEL_TO_PT_EXPT[base] = _converter

    return TorchModule
