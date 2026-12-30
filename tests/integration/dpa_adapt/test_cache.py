# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for descriptor cache (desc_cache.py)."""

import os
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
)
from dpa_adapt.data.loader import (
    load_data,
)
from dpa_adapt.descriptors import (
    cache_descriptors,
)


def _make_system(tmp_path, name="sys", natoms=2, nframes=3, elements=None):
    """Create a minimal deepmd/npy system dir and load it via dpdata."""
    if elements is None:
        elements = ["H", "O"]
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "type.raw").write_text(
        "\n".join(str(i % len(elements)) for i in range(natoms)) + "\n"
    )
    (root / "type_map.raw").write_text("\n".join(elements) + "\n")
    sd = root / "set.000"
    sd.mkdir(exist_ok=True)
    np.save(sd / "coord.npy", np.random.default_rng().random((nframes, natoms * 3)))
    np.save(sd / "box.npy", np.tile(np.eye(3).ravel(), (nframes, 1)))
    return load_data(str(root))[0]


class TestSystemFingerprint:
    def test_same_data_same_fp(self, tmp_path):
        s = _make_system(tmp_path, "s1")
        fp1 = _system_fingerprint(s)
        fp2 = _system_fingerprint(s)
        assert fp1 == fp2
        s.data["nopbc"] = True
        assert _system_fingerprint(s) != fp1

    def test_different_data_different_fp(self, tmp_path):
        s1 = _make_system(tmp_path, "s1", nframes=3)
        s2 = _make_system(tmp_path, "s2", nframes=5)
        assert _system_fingerprint(s1) != _system_fingerprint(s2)

    def test_different_elements_different_fp(self, tmp_path):
        s1 = _make_system(tmp_path, "s1", elements=["H", "O"])
        s2 = _make_system(tmp_path, "s2", elements=["Cu", "O"])
        assert _system_fingerprint(s1) != _system_fingerprint(s2)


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
    first = _make_system(tmp_path, "first", nframes=2)
    second = _make_system(tmp_path, "second", nframes=4)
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
    assert all(path.parent.parent == _cache_dir() for path in paths)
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
