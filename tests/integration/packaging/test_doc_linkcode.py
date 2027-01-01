# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source links for objects documented through their public import paths."""

import pytest

from deepmd.data import (
    open_dataset,
)
from deepmd.structures import (
    AtomicFrames,
)
from doc import (
    conf,
)


@pytest.mark.cpu_ci
def test_source_links(monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "1f94e04b7f596c309b7efab4e7630ed78e85a1f1"
    monkeypatch.setattr(conf, "_revision", lambda: revision)
    prefix = f"https://github.com/deepmodeling/deepmd-kit/blob/{revision}/src/python/"
    for module, name, obj in (
        ("deepmd.data", "open_dataset", open_dataset),
        ("deepmd.structures", "AtomicFrames.nframes", AtomicFrames.nframes.fget),
    ):
        info = {"module": module, "fullname": name}
        url = conf.linkcode_resolve("py", info)
        assert url is not None
        path = obj.__module__.replace(".", "/")
        assert url.startswith(f"{prefix}{path}.py#L{obj.__code__.co_firstlineno}-L")
    missing = {"module": "deepmd.data", "fullname": "unknown"}
    assert conf.linkcode_resolve("py", missing) is None
