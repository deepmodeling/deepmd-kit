# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify model state and predictions after reopening a statistics cache."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.dpmodel.options.model.composition import (
    model_args,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.prepare.stat_cache import (
    StatFileSpec,
    open_stat_file,
)


def no_sampling() -> list[dict]:
    raise AssertionError("Loading saved statistics must not sample training data")


def check_cached_statistics(
    config: dict,
    sample: dict,
    inputs: dict[str, np.ndarray],
    fields: tuple[str, ...],
    tmp_path: Path,
) -> BaseModel:
    """Reopen the cache with an independent model initialized from the same seed."""
    definition = model_args().normalize_value(config)
    model = build(deepcopy(definition))
    restored = build(definition)
    data = {key: to_torch_tensor(np.asarray(value)) for key, value in sample.items()}
    filename = str(tmp_path / "stats.h5")
    with open_stat_file(StatFileSpec(filename)) as root:
        model.compute_or_load_stat(lambda: [data], stat_file_path=root)
    with open_stat_file(StatFileSpec(filename, "read")) as root:
        restored.compute_or_load_stat(no_sampling, stat_file_path=root)
    torch.testing.assert_close(
        model.state_dict(), restored.state_dict(), rtol=1e-10, atol=1e-10
    )
    args = {key: to_torch_tensor(value) for key, value in inputs.items()}
    request = frozenset(fields)
    expected = forward_graph(model, **args, request=request)
    actual = forward_graph(restored, **args, request=request)
    for key in fields:
        assert torch.isfinite(expected[key]).all()
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-10, atol=1e-10)
    return restored
