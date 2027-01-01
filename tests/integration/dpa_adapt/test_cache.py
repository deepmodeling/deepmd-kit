# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical inputs and source identity across cache hits and bundle reloads."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)
from shutil import (
    copyfile,
)

import numpy as np
import pytest

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.quantities import (
    ModelOutputs,
    QuantitySpec,
)
from dpa_adapt import (
    DPARegressor,
    FittedRegressor,
    extract_descriptors,
)
from dpa_adapt.data import (
    DPADataError,
)
from dpa_adapt.features import (
    pool_descriptors,
)

pytestmark = pytest.mark.cpu_ci


def test_pool_only_valid_atoms() -> None:
    values = np.array([[2.0], [100], [4], [-2], [0]])
    mask = np.array([True, False, True, True, False])
    result = ModelOutputs(
        {"descriptor": values},
        {"descriptor": QuantitySpec(("atom", 1))},
        {"descriptor": mask},
        slot_offsets=np.array([0, 3, 5]),
    )
    expected = [[3, np.sqrt(2), 4, 2], [-2, 0, -2, -2]]
    np.testing.assert_allclose(pool_descriptors(result, "mean+std+max+min"), expected)
    np.testing.assert_allclose(pool_descriptors(result, "sum"), [[6], [-2]])
    mask[3] = False
    with pytest.raises(DPADataError, match="valid descriptor"):
        pool_descriptors(result, "mean")


def test_shared_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pretrained: str,
    systems_npy: list[str],
) -> None:
    """A cache hit bypasses the backbone, never the source or label checks."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    calls = []
    predict = infer.Session.predict
    from unittest.mock import (
        Mock,
    )

    decode = Mock(wraps=checkpoint.read)
    monkeypatch.setattr(checkpoint, "read", decode)

    def record(session: infer.Session, *args: object, **kwargs: object) -> ModelOutputs:
        calls.append(session.task)
        return predict(session, *args, **kwargs)

    monkeypatch.setattr(infer.Session, "predict", record)
    first, second = systems_npy
    x = extract_descriptors([first, second, first], pretrained, "source")
    assert calls == ["selected", "selected"]
    assert decode.call_count == 1
    np.testing.assert_array_equal(x[:2], x[-2:])
    cache = tmp_path / "dpa_adapt" / "desc_cache"
    paths = sorted(cache.glob("*.npy"))
    assert len(paths) == 2
    folder = Path(first) / "set.000"
    np.save(folder / "fparam.npy", [[1.0], [2.0]])
    np.save(folder / "gap.npy", [3.0, 4.0])
    fit = DPARegressor(pretrained, "selected", predictor="ridge", fparam_dim=1).fit(
        first, target_key="gap"
    )
    original = fit.predict(first).predictions
    np.save(folder / "fparam.npy", [[2.0], [1.0]])
    assert not np.array_equal(original, fit.predict(first).predictions)
    assert len(calls) == 2

    path = fit.save(tmp_path / "fit.pth")
    copy = tmp_path / "copy.pt"
    copyfile(pretrained, copy)
    loaded = FittedRegressor.load(path, pretrained=copy)
    np.testing.assert_array_equal(
        loaded.predict(first).predictions, fit.predict(first).predictions
    )
    assert len(calls) == 2
    assert decode.call_count == 1
    # A readable but malformed block must not change the fitted feature width.
    for file in paths:
        np.save(file, np.zeros((len(np.load(file)), 1)))
    restored = extract_descriptors([first, second], pretrained, "source")
    np.testing.assert_array_equal(restored, x[:3])
    assert len(calls) == 4

    coords = np.load(folder / "coord.npy")
    coords[0, 3] += 0.5
    np.save(folder / "coord.npy", coords)
    changed = extract_descriptors(first, pretrained, "source")
    assert len(calls) == 5 and not np.array_equal(changed, x[:2])
    stat = Path(pretrained).stat()
    content = Path(pretrained).read_bytes()
    Path(pretrained).write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    os.utime(pretrained, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    for request in (lambda: fit.predict(first), lambda: FittedRegressor.load(path)):
        with pytest.raises(DPADataError, match="backbone"):
            request()
    copy.unlink()
    with pytest.raises(FileNotFoundError):
        loaded.predict(first)


def test_cache_modules_do_not_import_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import dpa_adapt.data.desc_cache, dpa_adapt.features; "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
    )
