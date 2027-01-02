# SPDX-License-Identifier: LGPL-3.0-or-later
import io
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)


def export_save_load_and_compare(
    fn: Callable[..., Any],
    inputs: tuple,
    eager_outputs: torch.Tensor | tuple,
    dynamic_shapes: tuple,
    rtol: float = 0.0,
    atol: float = 1e-12,
    *,
    extra_inputs: tuple,
) -> torch.nn.Module:
    """Compare eager execution with the symbolic trace and the reloaded program.

    Parameters
    ----------
    fn : callable
        The function to trace (same one used for eager and concrete make_fx).
    inputs : tuple of torch.Tensor
        Input tensors for the function.
    eager_outputs : torch.Tensor or tuple of torch.Tensor
        Reference outputs from eager execution.
    dynamic_shapes : tuple
        Dynamic shape specs for torch.export.export.
    rtol, atol : float
        Tolerances for torch.testing.assert_close.
    extra_inputs : tuple
        A second batch with different dynamic dimensions.

    Returns
    -------
    loaded_module : torch.nn.Module
        The reloaded component for further checks with different input shapes.
    """
    traced = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(*inputs)
    torch.testing.assert_close(traced(*inputs), eager_outputs, rtol=rtol, atol=atol)
    exported = torch.export.export(
        traced,
        inputs,
        dynamic_shapes=dynamic_shapes,
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    )
    with io.BytesIO() as stream:
        torch.export.save(exported, stream)
        stream.seek(0)
        loaded = torch.export.load(stream).module()

    torch.testing.assert_close(loaded(*inputs), eager_outputs, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        loaded(*extra_inputs), fn(*extra_inputs), rtol=rtol, atol=atol
    )
    return loaded
