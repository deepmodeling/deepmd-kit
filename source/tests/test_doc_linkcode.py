# SPDX-License-Identifier: LGPL-3.0-or-later
"""Permanent source links from Sphinx AutoAPI metadata."""

import subprocess
from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import pytest

from doc import (
    github_linkcode,
)

COMMIT = "1f94e04b7f596c309b7efab4e7630ed78e85a1f1"


@pytest.fixture(autouse=True)
def isolate_linkcode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(github_linkcode, "_source_locations", {})
    monkeypatch.setattr(github_linkcode, "_unresolved_source_objects", set())
    github_linkcode.get_git_commit.cache_clear()
    yield
    github_linkcode.get_git_commit.cache_clear()


def test_source_links(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    monkeypatch.setattr(github_linkcode, "REPOSITORY_ROOT", root.resolve())
    monkeypatch.setenv("READTHEDOCS_GIT_COMMIT_HASH", COMMIT)
    metadata = {
        "pkg": {"file_path": root / "pkg/__init__.py"},
        "pkg.api": {"original_path": "pkg.impl.func"},
        "pkg.Widget": {"original_path": "pkg.impl.Widget"},
        "pkg.Widget.spin": {},
        "pkg.Widget.ATTR": {},
        "pkg.impl": {"file_path": root / "pkg/a b.py"},
        "pkg.impl.func": {"from_line_no": 5, "to_line_no": 5},
        "pkg.impl.Widget": {"from_line_no": 7},
        "pkg.impl.Widget.spin": {"from_line_no": 8, "to_line_no": 10},
        "pkg.external": {"file_path": tmp_path / "external.py"},
        "pkg.external.value": {"from_line_no": 1},
        "pkg.cycle": {"original_path": "pkg.cycle"},
        "pkg.dangling": {"original_path": "pkg.missing"},
    }
    objects = {
        name: SimpleNamespace(id=name, obj=obj) for name, obj in metadata.items()
    }
    app = SimpleNamespace(env=SimpleNamespace(autoapi_all_objects=objects))
    github_linkcode.collect_autoapi_source_locations(app)

    prefix = f"https://github.com/deepmodeling/deepmd-kit/blob/{COMMIT}/pkg"
    for fullname, path in {
        "api": "a%20b.py#L5",
        "Widget": "a%20b.py#L7",
        "pkg.Widget.spin": "a%20b.py#L8-L10",
        "unknown": "__init__.py",
    }.items():
        info = {"module": "pkg", "fullname": fullname}
        assert github_linkcode.linkcode_resolve("py", info) == f"{prefix}/{path}"

    # Only unknown names can fall back to the importing module.
    for fullname in ("Widget.ATTR", "external.value", "cycle", "dangling"):
        info = {"module": "pkg", "fullname": fullname}
        assert github_linkcode.linkcode_resolve("py", info) is None
    assert github_linkcode.linkcode_resolve("cpp", {"module": "pkg"}) is None
    assert github_linkcode.linkcode_resolve("py", {"module": ""}) is None


def test_invalid_autoapi_metadata() -> None:
    for env in (
        SimpleNamespace(),
        SimpleNamespace(autoapi_all_objects={}),
        SimpleNamespace(autoapi_all_objects={"pkg": SimpleNamespace(obj={})}),
    ):
        with pytest.raises(RuntimeError):
            github_linkcode.collect_autoapi_source_locations(SimpleNamespace(env=env))


def test_checkout_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("READTHEDOCS_GIT_COMMIT_HASH", raising=False)
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: f"{COMMIT.upper()}\n"
    )
    assert github_linkcode.get_git_commit() == COMMIT


def test_missing_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> str:
        raise subprocess.CalledProcessError(1, ["git"])

    monkeypatch.delenv("READTHEDOCS_GIT_COMMIT_HASH", raising=False)
    monkeypatch.setattr(subprocess, "check_output", fail)
    assert github_linkcode.get_git_commit() is None


def test_invalid_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("READTHEDOCS_GIT_COMMIT_HASH", "main")
    assert github_linkcode.get_git_commit() is None
