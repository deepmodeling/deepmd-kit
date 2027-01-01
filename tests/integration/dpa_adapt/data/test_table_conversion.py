# SPDX-License-Identifier: LGPL-3.0-or-later
"""Molecular table detection and explicit conversion formats."""

import json
import sys
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)
from zipfile import (
    BadZipFile,
)

import numpy as np
import pytest

from dpa_adapt.data import (
    DPADataError,
    conversion,
    convert,
    load_data,
)
from dpa_adapt.data.systems import (
    load_labels,
)
from dpa_adapt.molecules.records import (
    is_molecular_table,
)

pytestmark = pytest.mark.cpu_ci


def test_csv_headers(tmp_path: Path) -> None:
    table = tmp_path / "data.csv"
    table.write_text("idx, smi ,target\n0,CCO,1.0\n")
    assert is_molecular_table(table)
    table.write_text("structure,target\nCCO,1.0\n")
    assert not is_molecular_table(table)
    assert is_molecular_table(table, smiles_col="structure")


@pytest.mark.parametrize("header", [b"", b"SMILES,\x00\x01\x02"])
def test_invalid_csv_headers(tmp_path: Path, header: bytes) -> None:
    table = tmp_path / "data.csv"
    table.write_bytes(header)
    assert not is_molecular_table(table)


@pytest.mark.parametrize("fmt", [None, "smiles"])
def test_xlsx_without_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str | None
) -> None:
    table = tmp_path / "data.xlsx"
    table.touch()
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    output = tmp_path / "out"
    with pytest.raises(ModuleNotFoundError, match=r"deepmd-kit\[xlsx\]") as error:
        convert(table, str(output), fmt=fmt)
    assert error.value.name == "openpyxl"
    assert not output.exists()


def test_corrupt_workbook(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    table = tmp_path / "data.xlsx"
    table.write_bytes(b"invalid workbook")
    with pytest.raises(BadZipFile):
        convert(table, str(tmp_path / "out"))


def _write_xlsx(path: Path, rows: list[list]) -> None:
    workbook = pytest.importorskip("openpyxl").Workbook()
    for row in rows:
        workbook.active.append(row)
    workbook.save(path)


def test_xlsx_with_coordinates(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    table = tmp_path / "labels.xlsx"
    rows = [
        ["SMILES", "Property", "id"],
        ["CO", 0, "a"],
        ["OC", 2, "b"],
        ["CC", 3, "c"],
    ]
    _write_xlsx(table, rows)
    for index, symbol in enumerate(["O", "O", "C"]):
        (tmp_path / f"id{index}.xyz").write_text(
            f"2\n\nC 0 0 0\n{symbol} {1.4 + index * 0.01} 0 0\n"
        )
    output = tmp_path / "data"
    options = {
        "mol_dir": str(tmp_path),
        "mol_template": "id{row}.xyz",
        "type_map": ["O", "C"],
    }
    result = convert(table, str(output), **options)
    assert result["samples_used"] == 3
    assert result["type_map"] == ["O", "C"]
    entries = json.loads(Path(result["manifest"]).read_text())["rows"]
    assert entries[0]["group"] == entries[1]["group"] == "CO"
    assert entries[0]["system"] == entries[1]["system"] != entries[2]["system"]
    for index, entry in enumerate(entries):
        root = output / entry["system"]
        assert (root / "type_map.raw").read_text().split() == ["O", "C"]
        folder = root / "set.000"
        frame = entry["frame"]
        assert np.load(folder / "stru_id.npy")[frame, 0] == index
        assert np.load(folder / "Property.npy")[frame, 0] == rows[index + 1][1]
    with pytest.raises(ValueError, match="Conflicting groups"):
        convert(table, str(output), group_col="id", overwrite=True, **options)
    _write_xlsx(table, [["SMILES", "gap", "gap"], ["O", 1, 2]])
    with pytest.raises(ValueError, match="Ambiguous column"):
        convert(str(table), str(output), property_col="gap", overwrite=True)
    assert len(list(output.glob("*/*/set.000"))) == 2


def test_molecular_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the supplied structures and the last complete split on failure."""
    from dpa_adapt.cli.main import (
        main,
    )

    table = tmp_path / "labels.csv"
    table.write_text("id,gap\ncarbon,1.5\nnitrogen,0.0\n")
    monkeypatch.setitem(sys.modules, "rdkit", None)
    raw = tmp_path / "raw"
    raw.mkdir()
    structures = {"id0.xyz": "1\n\nC 1 0 0\n", "id1.xyz": "1\n\nN 2 0 0\n"}
    for name, data in structures.items():
        (raw / name).write_text(data)
    options = [
        "data",
        "convert",
        "--input",
        str(table),
        "--fmt",
        "smiles",
        "--group-col",
        "id",
        "--mol-dir",
        str(tmp_path),
        "--mol-template",
        "raw/id{row}.xyz",
        "--property-col",
        "gap",
        "--overwrite",
    ]
    output = tmp_path / "output"
    output.mkdir()
    old = output / "prior"
    old.write_text("keep")
    with pytest.raises(ValueError, match="overlap"):
        main([*options, "--output", str(raw)])
    log = tmp_path / "log"
    log.hardlink_to(raw / "id1.xyz")
    with pytest.raises(ValueError, match="conflicts"):
        main([*options, "--output", str(output), "--log-path", str(log)])
    assert {path.name: path.read_text() for path in raw.iterdir()} == structures

    save = np.save

    def fail_validation(path: Path, values: np.ndarray) -> None:
        if "valid" in Path(path).parts and Path(path).name == "gap.npy":
            raise OSError("failed validation write")
        save(path, values)

    with monkeypatch.context() as patcher:
        patcher.setattr(np, "save", fail_validation)
        with pytest.raises(OSError, match="failed validation write"):
            main([*options, "--output", str(output)])
    assert list(output.iterdir()) == [old] and old.read_text() == "keep"
    with pytest.raises(SystemExit) as done:
        main([*options, "--output", str(output)])
    assert done.value.code == 0
    assert {path.name for path in output.iterdir()} == {
        "train",
        "valid",
        "manifest.json",
    }


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_non_molecular_table_reaches_dpdata(tmp_path: Path, suffix: str) -> None:
    table = tmp_path / f"properties{suffix}"
    if suffix == ".csv":
        table.write_text("formula,energy\nH2O,-1.0\n")
    else:
        _write_xlsx(table, [["formula", "energy"], ["H2O", -1.0]])
    with (
        patch.object(
            conversion, "read_system", side_effect=DPADataError("unrecognized")
        ) as read,
        pytest.raises(DPADataError, match="unrecognized"),
    ):
        convert(str(table), str(tmp_path / "out"))
    read.assert_called_once_with(str(table), "auto", None)


def test_csv_smiles_conversion(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    table = tmp_path / "mol.csv"
    table.write_text("SMILES,Property\nCCO,1.5\nCN,2.0\n")
    result = convert(str(table), str(tmp_path / "out"))
    assert result["method"] == "smiles"
    assert result["samples_used"] == 2
    assert result["type_map"] == ["H", "C", "N", "O"]
    train, valid = result["train_systems"], result["valid_systems"]
    assert len(train) == len(valid) == 1
    systems = load_data(train + valid)
    rows = np.concatenate(
        [np.load(Path(path) / "set.000/stru_id.npy").ravel() for path in train + valid]
    )
    np.testing.assert_array_equal(np.sort(rows), [0, 1])
    np.testing.assert_array_equal(
        load_labels(systems, "Property").ravel(), np.array([1.5, 2.0])[rows]
    )


@pytest.mark.parametrize("fmt", ["smiles", "SMILES"])
def test_explicit_smiles_format(tmp_path: Path, fmt: str) -> None:
    pytest.importorskip("rdkit")
    table = tmp_path / "molecules.table"
    table.write_text("structure,val\nC,1.0\nbad,3.0\nCC,2.0\n")
    with pytest.warns(RuntimeWarning, match="Skipping row 1"):
        result = convert(
            str(table),
            str(tmp_path / "out"),
            fmt=fmt,
            smiles_col="structure",
            property_col="val",
            property_name="homo",
        )
    assert result["method"] == "smiles"
    assert result["samples_used"] == 2
    (failed,) = result["failed_rows"]
    assert failed[:2] == (1, "bad")
    systems = load_data(result["train_systems"] + result["valid_systems"])
    np.testing.assert_array_equal(np.sort(load_labels(systems, "homo").ravel()), [1, 2])


def test_workbook_conformers_and_units(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    table = tmp_path / "structures.xlsx"
    output = tmp_path / "out"
    rows = [
        ["SMILES", "gap"],
        ["CCO", "1 eV"],
        ["bad", 9],
        ["O", 0],
        ["OCC", "2 eV"],
        ["N", 3],
        ["[He]", 4],
    ]
    _write_xlsx(table, rows)
    with pytest.warns(RuntimeWarning, match="Skipping row 1"):
        result = convert(table, str(output), property_col="gap", test_ratio=0.2)
    report = json.loads(Path(result["manifest"]).read_text())
    assert report["unit"] == "eV" and report["sheet_index"] == 0
    entries = report["rows"]
    assert "structure_error" in entries[1] and entries[1]["seed"] == 43
    assert entries[0]["group"] == entries[3]["group"]
    assert entries[0]["system"] == entries[3]["system"]
    assert {e["system"].split("/")[0] for e in entries if "system" in e} == {
        "train",
        "valid",
        "test",
    }
    for row, value in ((0, 1), (2, 0), (3, 2), (4, 3), (5, 4)):
        entry = entries[row]
        folder = output / entry["system"] / "set.000"
        frame = entry["frame"]
        assert np.load(folder / "stru_id.npy")[frame, 0] == row
        assert np.load(folder / "Property.npy")[frame, 0] == value
    rows[3][1] = "100 meV"
    _write_xlsx(table, rows)
    with pytest.raises(ValueError, match="eV at row 2, got meV"):
        convert(table, str(output), property_col="gap", overwrite=True)
    assert json.loads(Path(result["manifest"]).read_text()) == report
