# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline access to packaged guides, data and runnable examples."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    resources,
)
from deepmd.cli import (
    skills,
)
from deepmd.cli.main import (
    main,
)
from tools.build_backend.config import (
    read_pyproject,
)

from ...cases.paths import (
    REPO_ROOT,
)

pytestmark = pytest.mark.cpu_ci


def test_read_offline(tmp_path: Path) -> None:
    """Reading an installed guide needs neither a runtime nor a home cache."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from deepmd.cli.main import main; "
            "main(['skills', 'list']); main(['skills', 'read', 'deepmd-train']); "
            "assert 'torch' not in sys.modules",
        ],
        cwd=tmp_path,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    guide = (REPO_ROOT / "skills" / "deepmd-train" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert result.stdout.endswith(guide)
    listing = dict(
        line.split(maxsplit=1)
        for line in result.stdout.removesuffix(guide).splitlines()
    )
    assert listing["deepmd-train"]
    assert listing["deepmd-freeze"]
    assert not list(tmp_path.iterdir())


def test_resource_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The installed guide takes precedence over a source checkout."""
    package = tmp_path / "src" / "python" / "deepmd"
    package.mkdir(parents=True)
    monkeypatch.setattr(resources, "__file__", str(package / "skills.py"))
    (tmp_path / "pyproject.toml").touch()
    for action in (["list"], ["read", "deepmd-train"], ["example", "water"]):
        with pytest.raises(SystemExit) as error:
            main(["skills", *action])
        assert error.value.code == 2
        captured = capsys.readouterr()
        assert not captured.out
        assert "installation or source checkout" in captured.err
        assert "Traceback" not in captured.err

    for root, text in ((tmp_path / "skills", "source"), (package / "_skills", "wheel")):
        guide = root / "guide"
        guide.mkdir(parents=True)
        (guide / "SKILL.md").write_text(text)
        assert skills.read_skill("guide") == text


def test_reference_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, path in (
        ("../deepmd-train", "SKILL.md"),
        ("missing", "SKILL.md"),
        ("deepmd-train", "../README.md"),
        ("deepmd-train", "/etc/passwd"),
        ("deepmd-train", "..\\README.md"),
        ("deepmd-train", "C:/file"),
        ("deepmd-train", "SKILL.md\0"),
    ):
        with pytest.raises(ValueError):
            skills.read_skill(name, path)

    package = tmp_path / "package"
    guide = package / "_skills" / "guide"
    guide.mkdir(parents=True)
    (guide / "SKILL.md").write_text("guide")
    private = tmp_path / "private.txt"
    private.write_text("outside")
    alias = tmp_path / "alias"
    alias.symlink_to(package, target_is_directory=True)
    monkeypatch.setattr(resources, "__file__", str(alias / "skills.py"))
    assert skills.read_skill("guide") == "guide"
    (guide / "escape.md").symlink_to(private)
    with pytest.raises(ValueError):
        skills.read_skill("guide", "escape.md")


def test_water_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The offline copy contains the water workflows and preserves user changes."""
    monkeypatch.chdir(tmp_path)
    main(["skills", "example", "water"])
    source = REPO_ROOT / "examples"
    includes = read_pyproject()["tool"]["scikit-build"]["sdist"]["include"]
    expected = {
        name.removeprefix("/examples/")
        for name in includes
        if name.startswith("/examples/")
    }
    water = Path("water")
    files = [p for p in water.rglob("*") if p.is_file()]
    assert {p.relative_to(water).as_posix() for p in files} == expected
    for path in files:
        assert path.read_bytes() == (source / path.relative_to(water)).read_bytes()
    guide = water / "quickstart/README.md"
    guide.write_text("user notes")
    with pytest.raises(SystemExit) as error:
        main(["skills", "example", "water"])
    assert error.value.code == 2
    assert guide.read_text() == "user notes"


def test_water_restart_and_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed workflow preserves predictions across restart and export."""
    from deepmd.infer import (
        DeepPot,
    )

    # Each CLI invocation owns its logging handlers and random streams.
    def dp(*args: str) -> None:
        subprocess.run([sys.executable, "-m", "deepmd", *args], check=True)

    monkeypatch.chdir(tmp_path)
    dp("skills", "example", "water")
    monkeypatch.chdir("water")
    train = ["train", "quickstart/dpa4c.json"]
    dp(*train)
    curve = np.loadtxt("lcurve.out")
    np.testing.assert_array_equal(curve[:, 0], [1, 2])
    assert np.isfinite(curve).all()
    # Replay into a fresh example, keeping a curve with a later row to
    # verify that the checkpoint alone determines where training resumes.
    original_run = Path.cwd()
    replay = tmp_path / "replay"
    replay.mkdir()
    monkeypatch.chdir(replay)
    dp("skills", "example", "water")
    monkeypatch.chdir("water")
    shutil.copyfile(original_run / "model.ckpt-2.pt", "selected.pt")
    shutil.copyfile(original_run / "lcurve.out", "lcurve.out")
    dp(*train, "--restart", str(original_run / "model.ckpt-1.pt"))
    resumed_curve = np.loadtxt("lcurve.out")
    np.testing.assert_array_equal(resumed_curve[:, 0], [1, 2, 2])
    np.testing.assert_allclose(resumed_curve[-1], curve[-1])
    assert Path("model.ckpt-2.pt").is_file()

    # Each frame must reach the same detail file even across chunk boundaries.
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "192")
    guide = skills.read_skill(
        "deepmd-python-inference", "references/held-out-evaluation.md"
    )
    blocks = re.findall(
        r"<!-- held-out-test -->\s*```bash\n(.*?)```\s*<!-- /held-out-test -->",
        guide,
        re.DOTALL,
    )
    assert len(blocks) == 1
    command = blocks[0]
    assert "selected.pt" in command and "held_out/system_000" in command
    assert command.count("dp test") == 1
    command = command.replace("dp test", '"$1" -m deepmd test')
    system = Path("held_out/system_000")
    data = Path("datasets/water/tiny")
    shutil.copytree(data, system)
    shell = ["bash", "-eu", "-c", command, "test", sys.executable]
    subprocess.run(shell, check=True)
    assert subprocess.run(shell, check=False).returncode != 0

    # A distinct second system detects collisions between detail prefixes.
    labels = system / "set.000" / "energy.npy"
    second = np.load(labels) + 1
    np.save(labels, second)
    details = Path("details/selected")
    prefix = str(details / "system_001")
    dp("test", "-m", "model.ckpt-2.pt", "-s", str(system), "-d", prefix)
    original = np.loadtxt(details / "system_000.e.out")
    resumed = np.loadtxt(details / "system_001.e.out")
    np.testing.assert_allclose(original[:, 0], np.load(data / "set.000/energy.npy"))
    np.testing.assert_allclose(resumed[:, 0], second)
    np.testing.assert_allclose(original[:, 1], resumed[:, 1])
    forces = np.loadtxt(details / "system_000.f.out")
    assert forces.shape == (2 * 192, 6)
    np.testing.assert_allclose(forces, np.loadtxt(details / "system_001.f.out"))

    dp("freeze", "-c", "model.ckpt-2.pt", "-o", "model.pt2")
    dp("test", "-m", "model.pt2", "-s", str(data), "-n", "1")
    coord = np.load(data / "set.000/coord.npy")[:1]
    box = np.load(data / "set.000/box.npy")[:1]
    types = np.loadtxt(data / "type.raw", dtype=int)
    with DeepPot("model.ckpt-2.pt") as checkpoint, DeepPot("model.pt2") as archive:
        assert archive.get_type_map() == checkpoint.get_type_map() == ["O", "H"]
        reference = checkpoint.eval(coord, box, types)
        prediction = archive.eval(coord, box, types)
    # The Nano network runs in single precision. The virial accumulates
    # distance-weighted force contributions over the periodic cell.
    for actual, expected, atol in zip(
        prediction, reference, (1e-4, 1e-5, 1e-4), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)
