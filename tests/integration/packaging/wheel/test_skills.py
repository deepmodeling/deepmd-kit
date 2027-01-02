# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline access to installed guides and runnable examples."""

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import (
    PathDistribution,
)
from pathlib import (
    Path,
)
from typing import (
    BinaryIO,
)

import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.files import (
    resources,
)

pytestmark = pytest.mark.cpu_ci


def test_read_offline(tmp_path: Path) -> None:
    """The CLI uses the installed index without a runtime or a home cache."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from deepmd.cli.main import main; "
            "main(['skills', 'list']); main(['skills', 'read', 'deepmd-train']); "
            "assert 'torch' not in sys.modules and 'yaml' not in sys.modules",
        ],
        cwd=tmp_path,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    guide = resources.resource("_skills/deepmd-train/SKILL.md").read_text(
        encoding="utf-8"
    )
    assert result.stdout.endswith(guide)
    lines = result.stdout.removesuffix(guide).splitlines()
    assert lines == sorted(lines)
    assert any(line.startswith("dp skills read deepmd-train  ") for line in lines)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    metadata = tmp_path / "deepmd_kit-4.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: deepmd-kit\nVersion: 4.0\n")
    monkeypatch.setattr(
        resources, "distribution", lambda name: PathDistribution(metadata)
    )
    package = tmp_path / "deepmd"
    guide = package / "_skills/guide"
    guide.mkdir(parents=True)
    index = {
        "guides": {
            "guide": {
                "description": "Read this.",
                "files": ["SKILL.md", "references/page.md"],
            }
        },
        "examples": {"water": ["quickstart/README.md", "data/sample"]},
    }
    (guide.parent / "index.json").write_text(json.dumps(index))
    return package


def test_reference_paths(package: Path) -> None:
    """A listed guide is discoverable even if one of its pages is missing."""
    assert list(resources.list_skills()) == [("guide", "Read this.")]
    with pytest.raises(ValueError, match=r"4\.0.*SKILL\.md"):
        resources.read_skill("guide")
    guide = package / "_skills/guide"
    (guide / "SKILL.md").write_text("installed")
    (guide / "private").write_text("unlisted")
    assert resources.read_skill("guide") == "installed"
    for name, path in (
        ("../guide", "SKILL.md"),
        ("guide", "private"),
        ("guide", "references/../SKILL.md"),
        ("guide", str(guide / "SKILL.md")),
        ("guide", "references\\page.md"),
    ):
        with pytest.raises(ValueError):
            resources.read_skill(name, path)
    (guide / "references").mkdir()
    (guide / "references/page.md").symlink_to(guide.parent / "index.json")
    with pytest.raises(ValueError, match=r"page\.md"):
        resources.read_skill("guide", "references/page.md")


def test_water_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed water workflow is independent of the original files."""
    monkeypatch.chdir(tmp_path)
    main(["skills", "example", "water"])
    water = Path("water")
    index = json.loads(resources.resource("_skills/index.json").read_bytes())
    files = {p.relative_to(water).as_posix() for p in water.rglob("*") if p.is_file()}
    assert files == set(index["examples"]["water"])
    for name in files:
        assert (water / name).read_bytes() == resources.resource(
            f"_examples/{name}"
        ).read_bytes()
    guide = water / "quickstart/README.md"
    guide.write_text("user notes")
    with pytest.raises(SystemExit) as error:
        main(["skills", "example", "water"])
    assert error.value.code == 2
    assert guide.read_text() == "user notes"
    assert (
        resources.resource("_examples/quickstart/README.md").read_text() != "user notes"
    )


def test_incomplete_example(package: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an incomplete source before creating any destination entries."""
    parent = package.parent
    water = parent / "water"
    source = package / "_examples"
    (source / "quickstart").mkdir(parents=True)
    (source / "quickstart/README.md").write_text("example")
    with pytest.raises(ValueError, match="sample"):
        resources.copy_example("water", parent)
    assert not water.exists()
    (source / "data").mkdir()
    (source / "data/sample").write_text("water")

    def fail_copy(reader: BinaryIO, writer: BinaryIO) -> None:
        writer.write(reader.read(1))
        (water / "user.txt").write_text("keep")
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match=r"README\.md.*disk full"):
        resources.copy_example("water", parent)
    assert list(water.iterdir()) == [water / "user.txt"]
    assert (water / "user.txt").read_text() == "keep"
