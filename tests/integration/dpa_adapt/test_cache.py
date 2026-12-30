# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor identity, invalidation and reuse across adaptation workflows."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPAFineTuner,
    DPAPredictor,
    extract_descriptors,
)
from dpa_adapt.data.desc_cache import (
    _cache_dir,
    _system_fingerprint,
    descriptor_key,
    descriptor_path,
    save_descriptors,
)
from dpa_adapt.data.loader import (
    load_data,
)
from dpa_adapt.descriptors import (
    cache_descriptors,
)

from .systems import (
    write_system,
)


@pytest.mark.parametrize(
    ("field", "value"), [("atom_names", ["Cu", "O"]), ("nopbc", True)]
)
def test_system_identity(tmp_path: Path, field: str, value: list[str] | bool) -> None:
    (system,) = load_data(write_system(tmp_path / "sys"))
    path = descriptor_path(system, "model")
    assert descriptor_path(system, "model") == path
    system.data[field] = value
    assert descriptor_path(system, "model") != path


def test_descriptor_identity(tmp_path: Path) -> None:
    """A different checkpoint, element order, pooling or task invalidates a hit."""
    checkpoints = [tmp_path / f"source-{index}.pt" for index in range(2)]
    for path in checkpoints:
        path.touch()
    source, other = map(str, checkpoints)
    key = descriptor_key(source)
    assert key == descriptor_key(source)
    assert key != descriptor_key(other)
    assert key != descriptor_key(source, pooling="mean+std")
    assert descriptor_key(source, "a") != descriptor_key(source, "b")
    assert descriptor_key(source, type_map=("H", "O")) != descriptor_key(
        source, type_map=("O", "H")
    )
    checkpoints[0].write_bytes(b"replacement")
    updated = descriptor_key(source)
    assert key != updated

    # A replacement checkpoint can retain the original size and timestamp.
    stat = checkpoints[0].stat()
    checkpoints[1].write_bytes(b"replacement".upper())
    os.utime(checkpoints[1], ns=(stat.st_atime_ns, stat.st_mtime_ns))
    checkpoints[1].replace(checkpoints[0])
    assert updated != descriptor_key(source)


def test_shared_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, descriptor_session: Mock
) -> None:
    """Extract once for training, shuffled requests and lazy cross-validation."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    first, second = load_data(
        [
            write_system(tmp_path / "first", nframes=2),
            write_system(tmp_path / "second", nframes=4),
        ]
    )
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    source = str(checkpoint)
    expected = extract_descriptors([first, second], source)
    assert descriptor_session.call_count == 1
    assert descriptor_session.return_value.eval_descriptor.call_count == 2
    descriptor_session.reset_mock()
    reordered = extract_descriptors([second, first, second], source)
    np.testing.assert_array_equal(
        reordered, np.concatenate([expected[2:], expected[:2], expected[2:]])
    )
    tuner = DPAFineTuner(source, predictor="ridge")
    tuner.fit([first, second], labels=np.arange(len(expected)))
    fitted = tuner.predict([second, first, second]).predictions
    bundle = tuner.freeze(str(tmp_path / "predictor.pth"))
    restored = DPAPredictor(bundle).predict([second, first, second]).predictions
    np.testing.assert_array_equal(fitted, restored)
    paths = cache_descriptors([first, second], source)
    cache = tmp_path / "dpa_adapt" / "desc_cache"
    assert all(path.is_relative_to(cache) for path in paths)
    descriptor_session.assert_not_called()

    second.data["coords"][0, 1, 0] += 0.5
    updated = cache_descriptors([first, second], source)
    assert updated[0] == paths[0] and updated[1] != paths[1]
    assert updated[1].is_file()
    descriptor_session.assert_called_once()
    descriptor_session.return_value.eval_descriptor.assert_called_once()

    # A truncated result must not propagate to a cross-validation fold.
    descriptor_session.reset_mock()
    updated[0].write_bytes(b"")
    repaired = cache_descriptors([first, second], source)
    np.testing.assert_array_equal(np.load(repaired[0]), expected[:2])
    descriptor_session.return_value.eval_descriptor.assert_called_once()


def test_descriptor_cache_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, descriptor_session: Mock
) -> None:
    """A v1 descriptor with the correct shape must not supply a current row."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (system,) = load_data(write_system(tmp_path / "sys"))
    checkpoint = tmp_path / "source.pt"
    checkpoint.touch()
    source = str(checkpoint)
    stale = np.full((3, 8), -1.0)

    # Populate the exact legacy v1 layout and key format on disk.
    resolved = checkpoint.resolve()
    stat = resolved.stat()
    revision = (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    v1_key = json.dumps((str(resolved), revision, None, "descriptor", "mean", ()))
    v1_fp = hashlib.sha1(
        f"{_system_fingerprint(system)}|{v1_key}".encode()
    ).hexdigest()[:16]
    v1_path = _cache_dir() / "per_system" / f"{v1_fp}.npy"
    save_descriptors(v1_path, stale)

    fresh = extract_descriptors(system, source)
    descriptor_session.assert_called_once()
    assert np.all(fresh != stale)
    descriptor_session.reset_mock()
    np.testing.assert_array_equal(extract_descriptors(system, source), fresh)
    descriptor_session.assert_not_called()


def test_cache_modules_do_not_import_torch() -> None:
    """Importing descriptor caching helpers must not trigger PyTorch initialization."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import dpa_adapt.data.desc_cache, dpa_adapt.descriptors; "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
    )
