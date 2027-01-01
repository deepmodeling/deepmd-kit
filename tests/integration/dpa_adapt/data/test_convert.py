# SPDX-License-Identifier: LGPL-3.0-or-later
"""Structure conversion, validation, batch manifests and per-frame labels."""

import json
import logging
from pathlib import (
    Path,
)
from shutil import (
    copytree,
)

import numpy as np
import pytest

from dpa_adapt.data import (
    DPADataError,
    convert,
)
from tests.integration.dpa_adapt.fixtures.systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


_POSCAR = """\
Cu O test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
Cu O
1 1
Cartesian
0.0 0.0 0.0
1.0 1.0 1.0
"""


def _write_poscar(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_POSCAR)


@pytest.mark.parametrize(("name", "fmt"), [("POSCAR", None), ("input", "vasp/poscar")])
def test_single_structure(tmp_path: Path, name: str, fmt: str | None) -> None:
    source = tmp_path / name
    _write_poscar(source)
    out = tmp_path / "out"
    result = convert(str(source), str(out), fmt=fmt)
    assert result["method"] == "dpdata"
    assert Path(result["output_dir"]) == out
    assert (out / "type.raw").read_text().split() == ["0", "1"]
    np.testing.assert_allclose(np.load(out / "set.000/coord.npy"), [[0, 0, 0, 1, 1, 1]])


def test_conversion_protects_existing_sets(tmp_path: Path) -> None:
    source = tmp_path / "POSCAR"
    _write_poscar(source)
    out = write_system(tmp_path / "out", energy=np.arange(3))
    nested = out / "set.000/POSCAR"
    _write_poscar(nested)
    labels = out / "set.000/energy.npy"
    original = labels.read_bytes()
    with pytest.raises(FileExistsError, match="empty directory"):
        convert(str(source), str(out))
    with pytest.raises(ValueError, match="containing input"):
        convert(str(nested), str(out), overwrite=True)
    assert nested.read_text() == _POSCAR
    assert labels.read_bytes() == original


def test_convert_glob_mirrors_input_tree(tmp_path: Path) -> None:
    source = tmp_path / "in"
    out = tmp_path / "out"
    relative = [Path("a/POSCAR"), Path("b/c/POSCAR")]
    for path in relative:
        _write_poscar(source / path)
    pattern = str(source / "**" / "POSCAR")
    result = convert(pattern, str(out), fmt="vasp/poscar", type_map=["O", "Cu"])
    assert result["method"] == "batch_dpdata"
    assert result["output_dirs"] == [str(out / path) for path in relative]
    assert result["manifest"] == str(out / "manifest.json")
    manifest = json.loads(Path(result["manifest"]).read_text())
    assert manifest["fmt"] == "vasp/poscar"
    assert manifest["type_map"] == ["O", "Cu"]
    assert manifest["skipped"] == []
    assert manifest["converted"] == [
        {"input": str(source / path), "output": str(out / path)} for path in relative
    ]
    for path in relative:
        system = out / path
        assert (system / "type_map.raw").read_text().split() == ["O", "Cu"]
        assert (system / "type.raw").read_text().split() == ["1", "0"]
        assert (system / "set.000/coord.npy").is_file()


def test_single_level_glob(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    stems = ("a", "b", "c")
    for stem in stems:
        _write_poscar(source / f"{stem}.sdf")
    out = tmp_path / "out"
    (source / "b.in").write_text(_POSCAR.replace("1.0 1.0 1.0", "2.0 2.0 2.0"))
    with pytest.raises(ValueError, match=r"b\.in.*b\.sdf"):
        convert(str(source / "*"), str(out), fmt="vasp/poscar")
    assert not out.exists()
    write_system(out / "b", energy=np.arange(3))
    (out / "b" / "notes").write_text("keep")
    (out / "b" / "set.001").mkdir()
    pattern = str(source / "*.sdf")
    with pytest.raises(FileExistsError, match="empty directory"):
        convert(pattern, str(out), fmt="vasp/poscar")
    assert not (out / "a").exists()
    result = convert(
        pattern, str(out), fmt="vasp/poscar", overwrite=True, validate=False
    )
    assert result["method"] == "batch_dpdata"
    assert result["output_dirs"] == [str(out / stem) for stem in stems]
    assert (out / "b" / "notes").read_text() == "keep"
    assert not (out / "b" / "set.001").exists()
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == list(stems)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["converted"] == [
        {"input": str(source / f"{stem}.sdf"), "output": str(out / stem)}
        for stem in stems
    ]
    for stem in stems:
        assert (out / stem / "type.raw").is_file()
        assert (out / stem / "set.000/coord.npy").is_file()


def test_convert_glob_no_match(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No files matched pattern"):
        convert(str(tmp_path / "*.sdf"), str(tmp_path / "out"), fmt="vasp/poscar")


def test_convert_glob_precedes_log_creation(tmp_path: Path) -> None:
    from dpa_adapt.cli.main import (
        main,
    )

    source = tmp_path / "input.in"
    _write_poscar(source)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as result:
        main(
            [
                "data",
                "convert",
                "--input",
                str(tmp_path / "*.in"),
                "--output",
                str(out),
                "--fmt",
                "vasp/poscar",
                "--log-path",
                str(tmp_path / "trace.in"),
                "--strict",
            ]
        )
    assert result.value.code == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert [entry["input"] for entry in manifest["converted"]] == [str(source)]
    assert not manifest["skipped"]
    with pytest.raises(SystemExit) as result:
        main(
            [
                "data",
                "validate",
                "--data",
                str(out / "input*"),
                "--log-path",
                str(out / "input.log"),
            ]
        )
    assert result.value.code == 0


def test_convert_glob_bad_structure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "in"
    good = source / "good/POSCAR"
    _write_poscar(good)
    bad = source / "invalid/POSCAR"
    bad.parent.mkdir()
    bad.write_text("garbage not a poscar\n")
    pattern = str(source / "**" / "POSCAR")
    out = tmp_path / "out"

    with pytest.raises(DPADataError, match="Failed to load") as error:
        convert(pattern, str(out), fmt="vasp/poscar", strict=True)
    assert str(bad) in str(error.value)
    assert not (out / "good/POSCAR").exists()

    with caplog.at_level(logging.WARNING, logger="dpa_adapt"):
        result = convert(pattern, str(out), fmt="vasp/poscar")
    target = out / "good/POSCAR"
    assert result["output_dirs"] == [str(target)]
    assert (target / "type.raw").is_file()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["converted"] == [{"input": str(good), "output": str(target)}]
    (skipped,) = manifest["skipped"]
    assert skipped["input"] == str(bad)
    assert "Failed to load" in skipped["error"]
    assert "skipping" in caplog.text
    assert not (out / "invalid/POSCAR").exists()


def test_conversion_validation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "POSCAR"
    source.write_text(_POSCAR.replace("1.0 1.0 1.0", "NaN 1.0 1.0"))
    convert(str(source), str(tmp_path / "unchecked"), validate=False, strict=True)
    assert "non-finite" not in caplog.text
    with pytest.raises(DPADataError, match="non-finite"):
        convert(str(source), str(tmp_path / "checked"))
    assert not (tmp_path / "checked/set.000").exists()
    strict = write_system(tmp_path / "strict", energy=np.arange(3))
    with pytest.raises(DPADataError, match="non-finite"):
        convert(str(source), str(strict), strict=True, overwrite=True)
    np.testing.assert_array_equal(np.load(strict / "set.000/energy.npy"), np.arange(3))


def test_npy_column_alignment(tmp_path: Path) -> None:
    source = write_system(tmp_path / "source", nframes=2, gap=np.arange(2))
    first = source / "set.000"
    second = copytree(first, source / "set.001")
    np.save(first / "fparam.npy", np.ones((2, 1)))
    target = tmp_path / "target"
    convert(str(source), str(target), fmt="deepmd/npy", strict=True)
    for column in source.glob("set.*/*.npy"):
        assert column.read_bytes() == (target / column.relative_to(source)).read_bytes()
    assert not (target / "set.001/fparam.npy").exists()
    np.save(first / "gap.npy", np.arange(1))
    np.save(second / "gap.npy", np.arange(3))
    with pytest.raises(DPADataError, match=r"set\.000.*gap\.npy"):
        convert(str(source), str(target), fmt="deepmd/npy", strict=True, overwrite=True)
    np.testing.assert_array_equal(np.load(target / "set.000/gap.npy"), np.arange(2))


@pytest.mark.parametrize("pattern", [None, "*", "*/*"])
def test_conversion_rejects_directory_link(tmp_path: Path, pattern: str | None) -> None:
    inputs = tmp_path / "input"
    source = inputs / ("POSCAR/structure" if pattern == "*/*" else "POSCAR")
    _write_poscar(source)
    output = tmp_path / "out"
    system = write_system(output / "existing", gap=np.arange(3))
    alias = output / "POSCAR"
    alias.symlink_to(system, target_is_directory=True)
    request = str(inputs / pattern) if pattern else str(source)
    with pytest.raises(ValueError, match="must not be a link"):
        convert(request, str(output if pattern else alias), overwrite=True)
    np.testing.assert_array_equal(np.load(system / "set.000/gap.npy"), np.arange(3))
