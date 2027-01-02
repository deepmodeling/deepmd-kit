# SPDX-License-Identifier: LGPL-3.0-or-later
"""Molecular records, row selection and coordinate provenance."""

from pathlib import (
    Path,
)
from unittest.mock import (
    call,
    patch,
)

import numpy as np
import pytest

from dpa_adapt.molecules import records as smiles
from dpa_adapt.molecules.conformers import (
    Conformer,
)
from dpa_adapt.molecules.records import (
    _direct_records,
    _records_from_table,
    predict_records_from_data,
)

pytestmark = pytest.mark.cpu_ci


def test_records_from_direct_data() -> None:
    molecules = _direct_records(
        {
            "atoms": [["O", "H", "H"]],
            "coordinates": [np.eye(3)],
            "target": [1.5],
        },
        1e-6,
    )
    assert molecules.records[0].symbols == ["O", "H", "H"]
    assert molecules.records[0].value == 1.5
    with pytest.raises(ValueError, match="finite coordinates at row 0"):
        _direct_records(
            {"atoms": [["C"]], "coordinates": [[[np.nan, 0.0, 0.0]]], "target": [0]},
            1e-6,
        )
    with pytest.raises(ValueError, match="finite target at row 0"):
        _direct_records(
            {"atoms": [["C"]], "coordinates": [np.zeros((1, 3))], "target": [np.inf]},
            1e-6,
        )


def test_table_filters_preserve_original_rows(tmp_path: Path) -> None:
    table = tmp_path / "data.csv"
    table.write_text(
        "SMILES,Property\nO,gap = -1.25 eV\nbad,0\nCC,1\nCO,2\nCN,3\nN,4\n"
    )
    water = np.array([[0.0, 0, 0], [0.9, 0, 0], [-0.2, 0.9, 0]])
    nitrogen = np.array([[1.0, 2, 3]])
    coordinates = [
        Conformer(["O", "H", "H"], water, "O", "converged"),
        ValueError("invalid SMILES"),
        Conformer(list("CC"), np.zeros((2, 3)), "CC", "converged"),
        Conformer(list("CO"), np.ones((2, 3)), "CO", "converged"),
        Conformer(list("CN"), np.full((2, 3), 2.0), "CN", "converged"),
        Conformer(["N"], nitrogen, "N", "converged"),
    ]
    with patch.object(
        smiles, "generate_conformer", side_effect=coordinates
    ) as generate:
        data = _records_from_table(table, "Property")
    assert generate.call_args_list == [
        call(source, random_seed=42 + index)
        for index, source in enumerate(["O", "bad", "CC", "CO", "CN", "N"])
    ]
    assert data.failed_rows[0] == (1, "bad", "invalid SMILES")
    assert [row for row, _, error in data.failed_rows if "Overlapping" in error] == [
        2,
        3,
        4,
    ]
    assert [(r.symbols, r.value, r.row) for r in data.records] == [
        (["O", "H", "H"], -1.25, 0),
        (["N"], 4.0, 5),
    ]
    np.testing.assert_array_equal(data.records[0].coordinates, water)
    np.testing.assert_array_equal(data.records[1].coordinates, nitrogen)


def test_mol_coordinates_for_training_and_prediction(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("SMILES,Property\nbad,1.5\n")
    (tmp_path / "id0.mol").write_text(
        "Carbon\n\n\n"
        "  1  0  0  0  0  0            999 V2000\n"
        "    0.1000    0.2000    0.3000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
    )
    with patch.object(smiles, "generate_conformer") as generate:
        with pytest.warns(RuntimeWarning, match="Cannot identify row 0"):
            data = _records_from_table(dataset, "Property", mol_dir=tmp_path)
        atoms, coords, rows = predict_records_from_data(
            {"dataset": dataset, "mol_dir": tmp_path}, property_col=None
        )
    generate.assert_not_called()
    assert not data.failed_rows
    (record,) = data.records
    symbols, positions, value, row = (
        record.symbols,
        record.coordinates,
        record.value,
        record.row,
    )
    assert symbols == ["C"] and (value, row) == (1.5, 0)
    np.testing.assert_allclose(positions, [[0.1, 0.2, 0.3]])
    assert atoms == [["C"]]
    np.testing.assert_allclose(coords, [[[0.1, 0.2, 0.3]]])
    assert rows == [{"SMILES": "bad", "Property": "1.5", "sample_id": 0}]
    with pytest.raises(KeyError, match=r"LUMO.*Property"):
        _records_from_table(dataset, "LUMO", mol_dir=tmp_path)
    dataset.write_text("SMILES,Property, property \nbad,1.0,1.5\n")
    with pytest.raises(ValueError, match="Ambiguous column"):
        _records_from_table(dataset, "Property", mol_dir=tmp_path)
    dataset.write_text("SMILES, Gap \nC,H2O = -76.24 eV\nO,<0.05 eV\nN,1.2 ± 0.5\n")
    data = _records_from_table(dataset, "gap", mol_dir=tmp_path)
    assert data.records[0].value == -76.24
    assert [index for index, _, _ in data.failed_rows] == [1, 2]
    assert all("finite scalar" in error for _, _, error in data.failed_rows)


def test_mixed_elements_and_labels(tmp_path: Path) -> None:
    from dpa_adapt.data import (
        DPADataError,
        load_data,
        smiles_to_npy,
    )
    from dpa_adapt.data.systems import (
        load_labels,
        system_inputs,
    )

    symbols = [["O", "H"], ["H", "H"], ["H", "O"]] * 4
    coords = np.arange(72).reshape(12, 2, 3)
    rows = np.arange(12)
    data = {"atoms": symbols, "coordinates": coords, "target": rows + 0.5}
    names = ["C", "O", "H"]
    output = tmp_path / "out"
    result = smiles_to_npy(data, output_dir=output, type_map=names, train_ratio=0.5)
    for invalid in (["C N", "H", "O"], ["O", "H", "H"]):
        with pytest.raises(DPADataError, match="distinct element names"):
            smiles_to_npy(data, output_dir=output, type_map=invalid, overwrite=True)
    paths = result.train_systems + result.valid_systems
    systems = load_data(paths)
    row_ids = [np.load(Path(path) / "set.000/stru_id.npy").ravel() for path in paths]
    ids = np.concatenate(row_ids)
    np.testing.assert_array_equal(np.sort(ids), rows)
    np.testing.assert_array_equal(load_labels(systems, "Property"), ids + 0.5)
    for system, frame_ids in zip(systems, row_ids, strict=True):
        assert system.data["atom_names"] == names
        xyz, boxes, types = system_inputs(system)
        assert boxes is None
        for frame, row in enumerate(frame_ids):
            np.testing.assert_array_equal(xyz[frame].reshape(2, 3), coords[row])
            np.testing.assert_array_equal(np.array(names)[types[frame]], symbols[row])
