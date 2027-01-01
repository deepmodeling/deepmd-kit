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

from deepmd.dpmodel.descriptor import (
    BaseDescriptor,
    DescrptDPA3,
    DescrptDPA4,
    DescrptDPA4C,
    DescrptHybrid,
)
from deepmd.dpmodel.fitting import (
    EnergyFittingNet,
)
from deepmd.execution.kernels.fitting.graph import (
    evaluate_fitting,
)
from deepmd.execution.kernels.tabulation import (
    TABULATED_DESCRIPTORS,
    tabulate_points,
)
from deepmd.execution.runtime.precision import (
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
    deployment: bool = False,
) -> Callable:
    """Return a callable that reads the original parameters and execution mode."""
    if type(component) is EnergyFittingNet:
        return partial(evaluate_fitting, component)
    if type(component) is DescrptDPA4C:
        from deepmd.execution.kernels.dpa4c.selection import (
            bind_descriptor,
        )

        return partial(bind_descriptor(component), component)
    if type(component) is DescrptDPA4:
        from deepmd.execution.kernels.dpa4.selection import (
            bind_descriptor,
        )

        if device is None:
            device = next(component.parameters()).device
        implementation = bind_descriptor(
            component, device=device, deployment=deployment
        )
        return partial(implementation, component)
    if type(component) is DescrptDPA3:
        from deepmd.execution.kernels.matching.repflow import (
            gather_features,
        )

        return partial(_descriptor, component, gather=gather_features)
    if type(component) is DescrptHybrid:
        children = tuple(
            choose(child, child, device=device, deployment=deployment)
            for child in component.descrpt_list
        )
        return partial(component, children=children)
    if type(component) in TABULATED_DESCRIPTORS and component.compress:
        return partial(_descriptor, component, lookup=tabulate_points)
    if isinstance(component, BaseDescriptor) and not component.manages_amp:
        return partial(_descriptor, component)
    return equation
