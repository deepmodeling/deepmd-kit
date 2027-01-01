# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compilation of differentiable predictions and task-local readouts."""

from __future__ import (
    annotations,
)

import dataclasses
from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Protocol,
)

import torch
from torch._functorch import (
    config,
)

from deepmd.dpmodel.neighbor.topology.reciprocal import (
    PME_MESH,
    GroupedMesh,
)
from deepmd.execution.compile.fx import (
    differentiable_graph,
    graph_decompositions,
)
from deepmd.execution.geometry.topology import (
    flatten_topologies,
)
from deepmd.execution.runtime.cache import (
    BoundedCache,
)
from deepmd.execution.runtime.precision import (
    evaluation_amp_enabled,
    training_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )


# A retained readout can consume its saved tensors in multiple pullbacks.
# Each patch owns a context variable, shared across calls and local to each thread.
retain_saved_tensors = config.patch(donated_buffer=False)


class StateSlot(NamedTuple):
    """One live parameter or buffer, bound once per owning module."""

    path: str
    storage: dict[str, torch.Tensor]
    name: str


def has_module_hooks(*modules: torch.nn.Module) -> bool:
    """Whether any module carries a forward or backward autograd hook."""
    return any(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        for module in modules
    )


def module_slots(
    module: torch.nn.Module,
) -> tuple[tuple[StateSlot, ...], tuple[str, ...]]:
    """Bind every parameter and buffer slot on unique child modules.

    Traversing ``named_modules`` visits each submodule once even when a
    collection exposes multiple views, while ``remove_duplicate=False``
    retains tied parameter and buffer attributes on distinct slots.
    """
    slots: list[StateSlot] = []
    parameter_names: list[str] = []
    for path, sub in module.named_modules():
        for name, _ in sub.named_parameters(recurse=False, remove_duplicate=False):
            qualified = f"{path}.{name}" if path else name
            slots.append(StateSlot(qualified, sub._parameters, name))
            parameter_names.append(qualified)
        for name, _ in sub.named_buffers(recurse=False, remove_duplicate=False):
            qualified = f"{path}.{name}" if path else name
            slots.append(StateSlot(qualified, sub._buffers, name))
    return tuple(slots), tuple(parameter_names)


def slot_values(slots: tuple[StateSlot, ...]) -> tuple[torch.Tensor, ...]:
    """Read the active branch after contact observation and bias updates."""
    return tuple(slot.storage[slot.name] for slot in slots)


@contextmanager
def bind_state(
    slots: tuple[StateSlot, ...], values: tuple[torch.Tensor, ...]
) -> Iterator[None]:
    """Bind FX inputs to the same module slots that supply runtime values."""
    originals = slot_values(slots)
    try:
        for slot, value in zip(slots, values, strict=True):
            slot.storage[slot.name] = value
        yield
    finally:
        for slot, value in zip(slots, originals, strict=True):
            slot.storage[slot.name] = value


@contextmanager
def _trace_mode(*, grad_enabled: bool) -> Iterator[None]:
    """Leave inference mode and pin autograd state for symbolic tracing."""
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            yield
    else:
        with torch.set_grad_enabled(grad_enabled):
            yield


def trace_precision(
    device: torch.device,
) -> tuple[torch.dtype | None, torch.dtype | None, str, bool]:
    """Identify the casting and matrix multiplication choices recorded by FX."""
    autocast = (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else None
    )
    return (
        training_dtype(),
        autocast,
        torch.get_float32_matmul_precision(),
        evaluation_amp_enabled(),
    )


def input_signature(
    *fields: torch.Tensor | None,
    grad_enabled: bool = True,
) -> tuple[tuple[torch.dtype, bool] | None, ...]:
    """Trace casts, optional fields and the inputs requiring a pullback."""
    return tuple(
        (x.dtype, grad_enabled and x.requires_grad) if x is not None else None
        for x in fields
    )


def match_sample_args(
    sample: tuple[torch.Tensor | None, ...],
    actual: tuple[torch.Tensor | None, ...],
    *,
    grad_enabled: bool,
) -> tuple[torch.Tensor | None, ...]:
    """Align synthetic trace placeholders to each call's dtype and grad contract.

    Each continuous placeholder becomes an independent leaf whose
    ``requires_grad`` matches the runtime tensor when autograd is enabled.
    """
    matched: list[torch.Tensor | None] = []
    for index, (example, source) in enumerate(zip(sample, actual, strict=True)):
        if source is None:
            matched.append(None)
            continue
        if example is None:
            raise ValueError(
                f"Compiled program received an unexpected tensor at input slot {index}."
            )
        if example.is_inference():
            example = example.clone()
        if example.dtype != source.dtype:
            example = example.to(source.dtype)
        if example.is_floating_point() or example.is_complex():
            example = example.detach().requires_grad_(
                grad_enabled and source.requires_grad
            )
        matched.append(example)
    return tuple(matched)


def topology_inputs(
    topologies: dict[str, Topology], *, detach_leaves: bool = False
) -> tuple[torch.Tensor, ...]:
    """Flatten topology fields, detaching only internal derivative leaves."""
    if detach_leaves:
        topologies = {
            name: dataclasses.replace(
                topology,
                **{key: getattr(topology, key).detach() for key in topology.LEAVES},
            )
            for name, topology in topologies.items()
        }
    return flatten_topologies(topologies)


def has_differentiable_input(
    tensors: tuple[torch.Tensor | None, ...],
    topologies: dict[str, Topology] | None = None,
    probes: torch.Tensor | None = None,
    *,
    detach_topology_leaves: bool = False,
) -> bool:
    """Whether any batch input retains an outer autograd dependency."""
    return (
        any(t is not None and t.requires_grad for t in tensors)
        or (
            bool(topologies)
            and any(
                t.requires_grad
                for t in topology_inputs(
                    topologies, detach_leaves=detach_topology_leaves
                )
            )
        )
        or (probes is not None and probes.requires_grad)
    )


def pme_mesh_regimes(topologies: dict[str, Topology]) -> tuple[str, ...]:
    """Specialize on the FFT branches, leaving grid sizes and row maps dynamic."""
    mesh = topologies.get(PME_MESH)
    if isinstance(mesh, GroupedMesh):
        return tuple(group.regime() for group in mesh.groups)
    return () if mesh is None else (mesh.regime(),)


class GraphCompiler(Protocol):
    """Lower an FX program without changing its derivative contract.

    The returned callable accepts the FX inputs. For a full Hessian,
    ``direction_arg`` identifies the slot of a single Cartesian direction.
    The callable replaces this slot with the keyword arguments
    ``node_index``, ``nf``, ``nloc`` and ``dtype`` to assemble the Hessian.
    """

    def __call__(
        self,
        graph: torch.fx.GraphModule,
        /,
        *,
        device: torch.device,
        training: bool,
        direction_arg: int | None,
    ) -> Callable: ...


class TensorProgram(NamedTuple):
    """A tensor function and representative inputs at a compilation boundary.

    Joint programs bind live state explicitly and differentiate the source
    function. A forward trace can capture parameters directly when its
    gradient boundaries are known.
    """

    fn: Callable
    sample: tuple[torch.Tensor | None, ...]
    joint: bool
    bounded: bool = False
    direction_arg: int | None = None

    def compile(
        self,
        compiler: GraphCompiler | None,
        *,
        device: torch.device,
        training: bool,
        actual: tuple[torch.Tensor | None, ...] | None = None,
    ) -> Callable:
        """Pass differentiable FX graphs to a single code generator.

        A joint program supplies separate forward and backward graphs when
        ``training`` is enabled, or a forward-only graph otherwise.
        The default compiler uses Inductor on the execution device.
        """
        if compiler is None:
            from deepmd.execution.compile.inductor import (
                compile_inductor,
            )

            compiler = compile_inductor
        sample = self.sample
        with _trace_mode(grad_enabled=training):
            if actual is not None:
                if self.direction_arg is not None:
                    i = self.direction_arg
                    actual = (*actual[:i], sample[i], *actual[i:])
                sample = match_sample_args(sample, actual, grad_enabled=training)
            if self.joint:
                return _compile_joint(
                    self.fn, sample, compiler, device=device, training=training
                )

            from torch.fx.experimental.proxy_tensor import (
                make_fx,
            )

            traced = make_fx(
                self.fn,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
                decomposition_table=graph_decompositions(
                    compute_hessian=self.direction_arg is not None, bounded=self.bounded
                ),
            )(*sample)
            return compiler(
                differentiable_graph(traced),
                device=device,
                training=training,
                direction_arg=self.direction_arg,
            )


def _compile_joint(
    fn: Callable,
    sample: tuple[torch.Tensor | None, ...],
    compiler: GraphCompiler,
    *,
    device: torch.device,
    training: bool,
) -> Callable:
    """Differentiate an extension before tracing its parameter pullback.

    A forward FX trace can lose intentional gradient boundaries such as
    operations inside no_grad. AOTAutograd differentiates the original
    function while those boundaries and custom backward rules are active.
    All parameters and buffers are explicit inputs of this function.
    """
    from functorch.compile import (
        aot_function,
        make_boxed_func,
    )
    from torch._subclasses.fake_tensor import (
        FakeTensorMode,
    )
    from torch.fx.experimental.symbolic_shapes import (
        ShapeEnv,
    )

    def lower(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        compiled = compiler(graph, device=device, training=training, direction_arg=None)

        def run(*args: Any) -> Any:
            return (graph if tracing else compiled)(*args)

        return make_boxed_func(run)

    # Trace with independent symbolic axes without evaluating a synthetic
    # batch or changing model state. Inductor sees only physical inputs.
    tracing = True
    program = aot_function(fn, fw_compiler=lower, dynamic=True)
    with (
        retain_saved_tensors,
        FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True) as mode,
    ):
        program(*(mode.from_tensor(x) if x is not None else None for x in sample))
    tracing = False
    return program


class CompiledRegion:
    """Compile the differentiable part of one task adjoining a CUDA descriptor."""

    def __init__(self, compiler: GraphCompiler | None = None) -> None:
        self._compiler = compiler
        self._graphs: BoundedCache[tuple, Callable] = BoundedCache()
        self._readout: torch.nn.Module | None = None
        self._slots: tuple[StateSlot, ...] = ()
        self._parameter_names: tuple[str, ...] = ()

    def readout_slots(
        self, module: torch.nn.Module
    ) -> tuple[tuple[StateSlot, ...], tuple[str, ...]]:
        """Bind named slots once and read their current tensors on each call.

        Keeping the owning modules allows bias replacement and resharding to
        update existing traces. A different readout requires a separate trace.
        """
        if module is not self._readout:
            self.clear()
            self._slots, self._parameter_names = module_slots(module)
            self._readout = module
        return self._slots, self._parameter_names

    def clear(self) -> None:
        """Release compiled training graphs at the precision boundary."""
        self._graphs.clear()

    def run(
        self,
        key: tuple,
        trace: Callable[[], TensorProgram],
        first: torch.Tensor,
        *inputs: torch.Tensor | None,
    ) -> Any:
        """Pass live task inputs through the cached derivative contract."""
        from deepmd.execution.compile.aoti import (
            live_graph_tracing,
        )

        grad_enabled = torch.is_grad_enabled()
        actual = (first, *inputs)
        key = (
            first.device,
            grad_enabled,
            trace_precision(first.device),
            input_signature(*actual, grad_enabled=grad_enabled),
            key,
        )
        graph = self._graphs.get(key)
        # AOTAutograd may specialize lazily. A retained long-range pullback
        # needs each of its saved tensors for every subsequent invocation.
        with live_graph_tracing, retain_saved_tensors:
            if graph is not None:
                return graph(*actual)
            with _trace_mode(grad_enabled=grad_enabled):
                program = trace()
            graph = program.compile(
                self._compiler,
                device=first.device,
                training=grad_enabled,
                actual=actual,
            )
            result = graph(*actual)
        self._graphs[key] = graph
        return result
