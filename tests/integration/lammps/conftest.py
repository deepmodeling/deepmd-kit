# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference evaluations for the LAMMPS integration tests."""

from collections.abc import (
    Callable,
    Iterator,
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
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest


@cache
def _reference(model: Path) -> Callable[..., tuple[np.ndarray, ...]]:
    """Load each immutable test archive once in the module's worker process."""
    from deepmd.infer import (
        DeepPot,
    )

    return DeepPot(str(model)).eval


def _evaluate(model: Path, *args: Any, **kwargs: Any) -> tuple[np.ndarray, ...]:
    return _reference(model)(*args, **kwargs)


@pytest.fixture(scope="module")
def reference_eval() -> Iterator[Callable[..., tuple[np.ndarray, ...]]]:
    """Keep Python's operator registry separate from the LAMMPS SDK build."""
    # Fork would inherit the SDK's registered PyTorch schemas.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:

        def evaluate(model: Path, *args: Any, **kwargs: Any) -> tuple[np.ndarray, ...]:
            return worker.submit(_evaluate, model, *args, **kwargs).result()

        yield evaluate


@pytest.fixture(scope="module")
def water_data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two water molecules with one O-H bond across the periodic seam."""
    from .systems import (
        write_water,
    )

    return write_water(tmp_path_factory.mktemp("water"), extra_type=False)


@pytest.fixture(scope="module")
def oxygen_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the six oxygen sites used by the parameterized models."""
    from ...cases.data import (
        water,
    )
    from .systems import (
        write_lmp_data,
    )

    path = tmp_path_factory.mktemp("oxygen") / "data.lmp"
    write_lmp_data(water.BOX, water.COORD, np.ones(len(water.COORD), dtype=int), path)
    return path
