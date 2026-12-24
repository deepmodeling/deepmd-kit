# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common utilities for the pt_expt backend.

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
    wraps,
)
from itertools import (
    chain,
)
from typing import (
    Any,
    overload,
)

import numpy as np
import torch

from deepmd.dpmodel.common import (
    NativeOP,
)

# ---------------------------------------------------------------------------
# dpmodel → pt_expt converter registry
# ---------------------------------------------------------------------------
_DPMODEL_TO_PT_EXPT: dict[type[NativeOP], Callable[[NativeOP], torch.nn.Module]] = {}
"""Registry mapping dpmodel classes to their pt_expt converter functions.

This registry is populated at module import time via `register_dpmodel_mapping`
calls in each pt_expt wrapper module (e.g., exclude_mask.py, network.py). When
dpmodel_setattr encounters a dpmodel object, it looks up the object's type in
this registry to find the appropriate converter.

Examples of registered mappings:
- AtomExcludeMaskDP → lambda v: AtomExcludeMask(v.ntypes, exclude_types=...)
- NetworkCollectionDP → lambda v: NetworkCollection.deserialize(v.serialize())
"""


def register_dpmodel_mapping(
    dpmodel_cls: type[NativeOP], converter: Callable[[NativeOP], torch.nn.Module]
) -> None:
    """Register a converter that turns a dpmodel instance into a pt_expt Module.

    This function is called at module import time by each pt_expt wrapper to
    register how dpmodel objects should be converted when they're assigned as
    attributes. The converter is a callable that takes a dpmodel instance and
    returns the corresponding pt_expt torch.nn.Module wrapper.

    Parameters
    ----------
    dpmodel_cls : type[NativeOP]
        The dpmodel class to register (e.g., AtomExcludeMaskDP, NetworkCollectionDP).
        This is the key used for lookup in dpmodel_setattr.
    converter : Callable[[NativeOP], torch.nn.Module]
        A callable that converts a dpmodel instance to a pt_expt module.
        Common patterns:
        - Reconstruct from constructor args: lambda v: PtExptClass(v.ntypes, ...)
        - Round-trip via serialization: lambda v: PtExptClass.deserialize(v.serialize())

    Notes
    -----
    This function must be called AFTER the pt_expt wrapper class is defined but
    BEFORE dpmodel_setattr might encounter instances of dpmodel_cls. In practice,
    this means calling it immediately after the wrapper class definition at module
    import time.

    Examples
    --------
    >>> register_dpmodel_mapping(
    ...     AtomExcludeMaskDP,
    ...     lambda v: AtomExcludeMask(
    ...         v.ntypes, exclude_types=list(v.get_exclude_types())
    ...     ),
    ... )
    """
    _DPMODEL_TO_PT_EXPT[dpmodel_cls] = converter


def try_convert_module(value: Any) -> torch.nn.Module | None:
    """Convert a dpmodel object to its pt_expt wrapper.

    This function looks up the exact type of *value* in the _DPMODEL_TO_PT_EXPT
    registry. If a converter is found, it invokes it to produce a torch.nn.Module
    wrapper.  Otherwise, if *value* is a ``NativeOP``, it is automatically
    wrapped via ``_auto_wrap_native_op`` so that internal helper classes
    (e.g. ``RepformerLayer``, ``DescrptBlockRepformers``) don't need explicit
    registrations.

    Returns None only for non-NativeOP values.

    Parameters
    ----------
    value : Any
        The value to potentially convert. Typically a dpmodel object like
        AtomExcludeMaskDP or NetworkCollectionDP.

    Returns
    -------
    torch.nn.Module or None
        The converted pt_expt module if a converter is registered for value's
        type or if the value is a NativeOP (auto-wrapped), otherwise None.

    Notes
    -----
    For explicitly registered types, exact type matching is used (not isinstance
    checks).  For unregistered types, isinstance(value, NativeOP) triggers the
    auto-wrap fallback.

    The function is called by dpmodel_setattr when it encounters an object that
    might be a dpmodel instance. If conversion succeeds, the caller should use
    the converted module instead of the original value.
    """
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

    Creates a subclass with a generic ``forward`` that delegates to ``call``,
    then applies ``torch_module`` to get full ``__setattr__`` / post-init
    list conversion.  The wrapped class is cached per dpmodel type.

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
        namespace: dict[str, Any] = {
            "forward": lambda self, *args, **kwargs: self.call(*args, **kwargs)
        }
        if hasattr(cls, "_descriptor_amp_context"):
            from deepmd.pt_expt.utils.amp import (
                descriptor_amp_context,
            )

            namespace["_descriptor_amp_context"] = staticmethod(descriptor_amp_context)
        wrapped = type(cls.__name__, (cls,), namespace)
        _AUTO_WRAPPED_CLASSES[cls] = torch_module(wrapped)
    return _AUTO_WRAPPED_CLASSES[cls]


def _auto_wrap_native_op(value: NativeOP) -> torch.nn.Module:
    """Auto-wrap any NativeOP as a torch.nn.Module via ``torch_module``.

    Parameters
    ----------
    value : NativeOP
        The dpmodel object to wrap.

    Returns
    -------
    torch.nn.Module
        The wrapped pt_expt module, deserialized from value's serialized state.
    """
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
        from deepmd.pt_expt.utils import env  # deferred - avoids circular import

        tensors = [torch.as_tensor(v, device=env.DEVICE) for v in value]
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
    ``env.DEVICE``. Assignments after ``Module.to`` therefore keep residency
    with the module rather than jumping back to the process default device.
    """
    from deepmd.pt_expt.utils import env  # deferred - avoids circular import

    if "_buffers" in obj.__dict__:
        existing = obj._buffers.get(name)
        if existing is not None:
            return existing.device
    for tensor in obj.parameters():
        return tensor.device
    for tensor in obj.buffers():
        if tensor is not None:
            return tensor.device
    return env.DEVICE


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
    - dpmodel objects are identified by registry lookup (exact type match), so
      only explicitly registered types are converted.
    - The function checks `"_buffers" in obj.__dict__` to ensure the object has
      been initialized as a torch.nn.Module before attempting buffer operations.

    **Circular import resolution:**

    Device resolution and related helpers defer
    ``from deepmd.pt_expt.utils import env`` so this module does not import
    ``utils`` at load time (common.py → utils/__init__.py → exclude_mask.py →
    common.py). The import is cached after the first call.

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
    pt_expt backend's configured device.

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
    from deepmd.pt_expt.utils import env  # deferred - avoids circular import

    if array is None:
        return None
    if torch.is_tensor(array):
        return array.to(device=env.DEVICE)
    return torch.as_tensor(array, device=env.DEVICE)


def torch_module(
    module: type[NativeOP],
) -> type[torch.nn.Module]:
    """Convert a NativeOP to a torch.nn.Module.

    This decorator wraps a NativeOP class to make it a PyTorch module, handling
    initialization, attribute setting, and method delegation automatically.

    **Auto-generated methods:**

    - If the wrapped class has a ``call()`` method but does not explicitly define
      ``forward()``, a ``forward()`` method will be auto-generated that delegates
      to ``call()``.
    - If the wrapped class has a ``call_lower()`` method but does not explicitly
      define ``forward_lower()``, a ``forward_lower()`` method will be auto-generated
      that delegates to ``call_lower()``.
    - Explicit ``forward()`` or ``forward_lower()`` definitions in the wrapped class
      are always respected and will not be overridden.

    Parameters
    ----------
    module : type[NativeOP]
        The NativeOP to convert.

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

    # A statistics prediction covers every frame of a sampled system, and the
    # reference rows of a vacuum reference beside them; evaluate it in bounded,
    # gradient-free inference batches.
    if hasattr(module, "_get_forward_wrapper_func"):

        def _get_forward_wrapper_func(self: Any) -> Callable:
            from deepmd.pt_expt.utils.stat import (
                batch_stat_forward,
            )

            return batch_stat_forward(module._get_forward_wrapper_func(self))

        TorchModule._get_forward_wrapper_func = _get_forward_wrapper_func

    # Auto-generate forward -> call redirect if not explicitly defined
    if hasattr(module, "call") and "forward" not in module.__dict__:

        def forward(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN001
            return self.call(*args, **kwargs)

        TorchModule.forward = forward

    # Auto-generate forward_lower -> call_lower redirect if not explicitly defined
    if hasattr(module, "call_lower") and "forward_lower" not in module.__dict__:

        def forward_lower(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN001
            return self.call_lower(*args, **kwargs)

        TorchModule.forward_lower = forward_lower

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


# Import utils to trigger dpmodel→pt_expt converter registrations
# This must happen after the functions above are defined to avoid circular imports
def _ensure_registrations() -> None:
    """Import pt_expt.utils modules to register converters.

    This function is called on module import to ensure all dpmodel→pt_expt
    converters are registered before any descriptors/fittings try to use them.
    """
    # Import triggers registration of NetworkCollection, ExcludeMask, EnvMat
    from deepmd.pt_expt import utils  # noqa: F401


_ensure_registrations()
