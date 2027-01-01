# SPDX-License-Identifier: LGPL-3.0-or-later
"""Molecular table detection and explicit conversion formats."""

import sys
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from dpa_adapt.data import (
    DPADataError,
    conversion,
    convert,
    load_data,
)
from dpa_adapt.data.loader import (
    load_labels,
)
from dpa_adapt.data.smiles import (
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


def test_xlsx_without_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = tmp_path / "data.xlsx"
    table.touch()
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert not is_molecular_table(table)


def _write_xlsx(path: Path, rows: list[list]) -> None:
    workbook = pytest.importorskip("openpyxl").Workbook()
    for row in rows:
        workbook.active.append(row)
    workbook.save(path)


def test_xlsx_with_coordinates(tmp_path: Path) -> None:
    table = tmp_path / "labels.xlsx"
    _write_xlsx(table, [["SMILES", "Property"], ["O", 0], ["N", 2]])
    for index, symbol in enumerate(["O", "N"]):
        (tmp_path / f"id{index}.xyz").write_text(f"1\n\n{symbol} 1 0 0\n")
    output = tmp_path / "data"
    result = convert(
        str(table),
        str(output),
        mol_dir=str(tmp_path),
        mol_template="id{row}.xyz",
        type_map=["O", "N"],
    )
    assert result["samples_used"] == 2
    assert result["type_map"] == ["O", "N"]
    folders = list(output.glob("*/*/set.000"))
    assert len(folders) == 2
    labels = {}
    for folder in folders:
        assert (folder.parent / "type_map.raw").read_text().split() == ["O", "N"]
        row = np.load(folder / "stru_id.npy").item()
        labels[row] = np.load(folder / "Property.npy").item()
    assert labels == {0: 0, 1: 2}
    _write_xlsx(table, [["SMILES", "gap", "gap"], ["O", 1, 2]])
    with pytest.raises(ValueError, match="Ambiguous column"):
        convert(str(table), str(output), property_col="gap", overwrite=True)
    assert len(list(output.glob("*/*/set.000"))) == 2


def test_molecular_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the supplied structures and the last complete split on failure."""
    from dpa_adapt.cli import (
        main,
    )

    table = tmp_path / "labels.csv"
    table.write_text("SMILES,gap\nC,1.5\nN,0.0\n")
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
    assert {path.name for path in output.iterdir()} == {"train", "valid"}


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
    assert result["skipped_zero"] == result["skipped_overlap"] == 0
    systems = load_data(result["train_systems"] + result["valid_systems"])
    np.testing.assert_array_equal(np.sort(load_labels(systems, "homo").ravel()), [1, 2])
