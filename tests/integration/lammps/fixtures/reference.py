# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference evaluations for the LAMMPS integration tests."""

from __future__ import (
    annotations,
)

from concurrent.futures import (
    ProcessPoolExecutor,
)
from functools import (
    cache,
)
from multiprocessing import (
    get_context,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import pytest

from tests.support.deployment.artifacts.predictions import (
    predict,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

    import numpy as np

    from deepmd.infer import (
        Session,
    )


@cache
def _reference(model: Path) -> Session:
    """Keep each immutable program open for the module's worker lifetime."""
    from deepmd.infer import (
        open_session,
    )

    return open_session(model)


def _evaluate(model: Path, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
    values = predict(
        _reference(model), *args, outputs=("energy", "force", "virial"), **kwargs
    )
    return dict(values)


@pytest.fixture(scope="module")
def reference_eval() -> Iterator[Callable[..., dict[str, np.ndarray]]]:
    """Keep Python's operator registry separate from the LAMMPS SDK build."""
    # Fork would inherit the SDK's registered PyTorch schemas.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:

        def evaluate(model: Path, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
            return worker.submit(_evaluate, model, *args, **kwargs).result()

        yield evaluate
