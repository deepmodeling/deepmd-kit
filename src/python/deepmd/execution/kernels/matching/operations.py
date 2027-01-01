# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select implementations for the live components of one evaluation."""

from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.compile.capture import (
    has_module_hooks,
)
from deepmd.execution.kernels.graph.tabulation import (
    TABULATED_DESCRIPTORS,
    tabulate_points,
)
from deepmd.execution.kernels.readout.fitting import (
    evaluate_fitting,
)
from deepmd.execution.runtime.precision import (
    _autocast_dtype,
    _descriptor_autocast,
)


def _descriptor(descriptor: BaseDescriptor, *args: Any, **kwargs: Any) -> Any:
    with _descriptor_autocast(descriptor.training):
        return descriptor(*args, **kwargs)


def choose(
    component: torch.nn.Module,
    equation: Callable,
    *,
    device: torch.device | None = None,
    deployment_operators: set[str] | None = None,
    domain: bool = False,
    reference: bool = False,
) -> Callable:
    """Return a callable that reads the original parameters and execution mode."""
    if reference and type(component) not in (DescrptDPA4, DescrptDPA4C, DescrptHybrid):
        return equation
    if type(component) is EnergyFittingNet:
        if (
            getattr(equation, "__func__", None) is not EnergyFittingNet.call_graph
            or equation.__self__ is not component
            or has_module_hooks(*component.modules())
        ):
            return equation
        return partial(evaluate_fitting, component)
    if not isinstance(component, BaseDescriptor) or equation is not component:
        return equation
    # A direct graph kernel may bypass both the module call and operations
    # inside the descriptor. Keep the selected equation for an observed tree.
    if (
        has_module_hooks(*component.modules())
        or getattr(component.forward, "__func__", None) is not type(component).forward
        or getattr(component.call_graph, "__func__", None)
        is not type(component).call_graph
    ):
        return equation if component.manages_amp else partial(_descriptor, component)
    if type(component) is DescrptDPA4C:
        if reference:
            return partial(
                component.call_graph, edge_dtype=_autocast_dtype(component.training)
            )
        from deepmd.execution.kernels.dpa4c.selection import (
            bind_descriptor,
        )

        return partial(bind_descriptor(component), component)
    if type(component) is DescrptDPA4:
        if reference:
            from deepmd.dpmodel.descriptor.dpa4.network.functions import (
                DPA4Functions,
            )

            functions = DPA4Functions(autocast_dtype=_autocast_dtype)
        else:
            from deepmd.execution.kernels.dpa4.selection import (
                select_functions,
            )

            if device is None:
                device = next(component.parameters()).device
            functions = select_functions(
                component,
                device=device,
                deployment=deployment_operators is not None,
                operators=deployment_operators,
                domain=domain,
            )
        return partial(component.call_graph, functions=functions)
    if type(component) is DescrptDPA3:
        from deepmd.execution.kernels.device.nv.graph.gather import (
            gather_features,
        )

        return partial(_descriptor, component, gather=gather_features)
    if type(component) is DescrptHybrid:
        children = tuple(
            choose(
                child,
                child,
                device=device,
                deployment_operators=deployment_operators,
                reference=reference,
            )
            for child in component.descrpt_list
        )
        return partial(component, children=children)
    if type(component) in TABULATED_DESCRIPTORS and component.compress:
        return partial(_descriptor, component, lookup=tabulate_points)
    if not component.manages_amp:
        return partial(_descriptor, component)
    return equation
