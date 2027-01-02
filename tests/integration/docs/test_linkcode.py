# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source links for objects documented through their public import paths."""

import shutil
from pathlib import (
    Path,
)

import pytest

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.data import (
    open_dataset,
)
from doc.sphinx import (
    conf,
)
from tools.build.resources import (
    select,
)


@pytest.mark.cpu_ci
def test_source_links(monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "1f94e04b7f596c309b7efab4e7630ed78e85a1f1"
    monkeypatch.setattr(conf, "_revision", lambda: revision)
    prefix = f"https://github.com/deepmodeling/deepmd-kit/blob/{revision}/src/python/"
    for module, name, obj in (
        ("deepmd.data", "open_dataset", open_dataset),
        ("deepmd.atomistic.frames", "AtomicFrames.nframes", AtomicFrames.nframes.fget),
    ):
        info = {"module": module, "fullname": name}
        url = conf.linkcode_resolve("py", info)
        assert url is not None
        path = obj.__module__.replace(".", "/")
        assert url.startswith(f"{prefix}{path}.py#L{obj.__code__.co_firstlineno}-L")
    missing = {"module": "deepmd.data", "fullname": "unknown"}
    assert conf.linkcode_resolve("py", missing) is None


@pytest.mark.cpu_ci
def test_missing_guide_page(tmp_path: Path) -> None:
    """Enumerating fewer files must not conceal a broken read command."""
    for source in select(conf.ROOT):
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(conf.ROOT / source, target)
    (tmp_path / "skills/deepmd-train/references/restart.md").unlink()
    with pytest.raises(ValueError, match=r"restart\.md referenced by .*\.md"):
        select(tmp_path)
