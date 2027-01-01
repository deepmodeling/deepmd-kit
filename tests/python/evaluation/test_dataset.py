# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dataset evaluation across model heads, storage formats and source boundaries."""

import logging
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.cli.main import (
    main,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.evaluation.compare import (
    evaluate_dataset,
)
from deepmd.evaluation.model_devi import (
    calc_model_devi,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)
from deepmd.loggers import (
    set_log_handles,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.data.lmdb import (
    _create_lmdb,
    _create_mixed_nloc_lmdb,
)
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
    model_params,
)


@pytest.fixture(scope="module")
def multi_pt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Use two distinct heads with one element order for all readers."""
    models = {}
    params = {}
    for name, seed in (("other", 1), ("water", 7)):
        config = {**model_params(seed=seed), "type_map": ["O", "H"]}
        if name == "water":
            config["model_branch_alias"] = ["Default", "H2O"]
        models[name] = get_model(dict(config)).to(torch.float64).eval()
        params[name] = config
    path = tmp_path_factory.mktemp("models") / "multi.pt"
    _save_pt_checkpoint(models, {"model_dict": params}, path)
    return path


@pytest.mark.usefixtures("isolated_logging")
def test_multiple_sources(
    multi_pt: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only metrics with the same physical denominator can be pooled."""
    coord_a = np.array(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.1, 0.0]],
        dtype=GLOBAL_NP_FLOAT_PRECISION,
    )
    coord_b = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 1.0, 0.0],
        ],
        dtype=GLOBAL_NP_FLOAT_PRECISION,
    )
    box_b = np.tile(
        (np.eye(3, dtype=GLOBAL_NP_FLOAT_PRECISION) * 10).reshape(1, 9), (3, 1)
    )

    def shifted_labels(
        prediction: np.ndarray, shift: float
    ) -> tuple[np.ndarray, float]:
        # The stored shift can differ from the requested one after rounding.
        label = (prediction + shift).astype(GLOBAL_NP_FLOAT_PRECISION)
        error = label.astype(np.float64) - prediction
        return label, float(np.abs(error).mean())

    with DeepEval(str(multi_pt), head="water", device="cpu") as water:
        pred_a = water.predict(coord_a, None, [0, 1], atomic=True)
        pred_b = water.predict(coord_b, box_b, [0, 1, 1], atomic=True)
        force, force_error = shifted_labels(pred_a["force"], 0.5)
        atom_a, atom_error_a = shifted_labels(pred_a["atom_energy"], 0.25)
        atom_b, atom_error_b = shifted_labels(pred_b["atom_energy"], 0.5)
        virial, virial_error = shifted_labels(pred_b["virial"], 2.0)
        stress_error = virial_error / 10**3
        sys_a = tmp_path / "sys_a"
        write_system(
            sys_a,
            np.array([0, 1]),
            [
                {
                    "coord": coord_a,
                    "energy": pred_a["energy"] + np.array([[1.0], [3.0]]),
                    "force": force,
                    "atom_ener": atom_a,
                }
            ],
            type_map=["O", "H"],
        )
        (sys_a / "nopbc").touch()
        sys_b = tmp_path / "sys_b"
        write_system(
            sys_b,
            np.array([0, 1, 1]),
            [
                {
                    "coord": coord_b,
                    "box": box_b,
                    "energy": pred_b["energy"],
                    "virial": virial,
                    "atom_ener": atom_b,
                }
            ],
            type_map=["O", "H"],
        )
        with pytest.raises(ValueError, match="open DeepEval"):
            evaluate_dataset(water, [sys_a], head="water")

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "2")
    report = evaluate_dataset(
        multi_pt,
        [sys_a, sys_b],
        head="h2o",
        atomic=True,
        device="cpu",
        detail_file=tmp_path / "detail",
    )
    detail = tmp_path / "detail.f.out"
    lines = detail.read_text().splitlines()
    assert str(sys_a) in lines[0] and str(sys_b) in lines[5]
    assert np.loadtxt(detail).shape == (13, 6)
    assert (report.model, report.head, report.output_kind, report.readout) == (
        str(multi_pt),
        "water",
        "ener",
        "energy",
    )
    assert [(s.source, s.frames) for s in report.sources] == [
        (str(sys_a), 2),
        (str(sys_b), 3),
    ]
    src_a, src_b = report.sources

    def entries(metrics: dict, keys: tuple[str, ...]) -> dict[str, tuple]:
        return {k: (metrics[k].value, metrics[k].weight, metrics[k].unit) for k in keys}

    assert entries(src_a.metrics, ("mae_e", "mae_f", "mae_ae")) == {
        "mae_e": (pytest.approx(2.0, abs=1e-12), 2.0, "eV"),
        "mae_f": (pytest.approx(force_error, abs=1e-12), 12.0, "eV/Å"),
        "mae_ae": (pytest.approx(atom_error_a, abs=1e-12), 4.0, "eV"),
    }
    assert entries(src_b.metrics, ("mae_e", "mae_s", "mae_ae")) == {
        "mae_e": (pytest.approx(0.0, abs=1e-12), 3.0, "eV"),
        "mae_s": (pytest.approx(stress_error, abs=1e-12), 27.0, "eV/Å³"),
        "mae_ae": (pytest.approx(atom_error_b, abs=1e-12), 9.0, "eV"),
    }
    assert "mae_v" not in src_a.metrics and "mae_f" not in src_b.metrics
    assert "mae_ae" not in report.metrics and "rmse_ae" not in report.metrics
    assert entries(
        report.metrics, ("mae_e", "rmse_e", "mae_ea", "mae_f", "mae_v", "mae_s")
    ) == {
        "mae_e": (pytest.approx(0.8, abs=1e-12), 5.0, "eV"),
        "rmse_e": (pytest.approx(np.sqrt(2.0), abs=1e-12), 5.0, "eV"),
        "mae_ea": (pytest.approx(0.4, abs=1e-12), 5.0, "eV"),
        "mae_f": (pytest.approx(force_error, abs=1e-12), 12.0, "eV/Å"),
        "mae_v": (pytest.approx(virial_error, abs=1e-12), 27.0, "eV"),
        "mae_s": (pytest.approx(stress_error, abs=1e-12), 27.0, "eV/Å³"),
    }

    # dp test CLI consumes the same pooled evaluation and excludes per-system atomic energy.
    datalist = tmp_path / "systems.txt"
    datalist.write_text(f"{sys_a}\n{sys_b}\n")
    capsys.readouterr()
    main(["test", "-m", str(multi_pt), "--task", "h2o", "-f", str(datalist), "-a"])
    summary = capsys.readouterr().err.split("Weighted errors across 2 systems", 1)[1]
    assert "8.000000e-01 eV" in summary and "Atomic energy" not in summary


@pytest.fixture
def pair(tmp_path: Path) -> str:
    """An isolated pair with a measured zero energy."""
    path = write_system(
        tmp_path,
        np.array([0, 1]),
        [{"coord": np.array([[0.0, 0, 0, 1, 0, 0]]), "energy": np.zeros((1, 1))}],
        type_map=["O", "H"],
    )
    (tmp_path / "nopbc").touch()
    return path


def test_open_reader(multi_pt: Path, pair: str) -> None:
    """A failed atomic evaluation preserves reader defaults and selected rows."""
    data = DeepmdData(pair, shuffle_test=False)
    data.add_data_requirements(
        [
            DataRequirementItem(
                "atom_pref", 1, atomic=True, default=1.0, source_policy="default"
            )
        ]
    )
    with DeepEval(multi_pt, head="water", device="cpu") as model:
        with pytest.raises(ValueError, match="numb_test"):
            evaluate_dataset(model, pair, numb_test=-1)
        with pytest.raises(ValueError, match=r"atom_ener.*frame 0"):
            evaluate_dataset(model, data, atomic=True)
        assert (
            evaluate_dataset(model, data).metrics
            == evaluate_dataset(model, pair).metrics
        )
        np.testing.assert_array_equal(data.get_test()["atom_pref"], 1)
        reversed_types = DeepmdData(pair, type_map=["H", "O"], shuffle_test=False)
        with pytest.raises(RuntimeError, match="Type index"):
            evaluate_dataset(model, reversed_types)


@pytest.mark.usefixtures("isolated_logging")
def test_details_preserve_source_columns(
    multi_pt: Path, pair: str, tmp_path: Path
) -> None:
    source = Path(pair) / "set.000" / "energy.npy"
    original = source.read_bytes()
    (tmp_path / "detail.e.out").hardlink_to(source)
    with pytest.raises(
        ValueError, match=r"detail\.e\.out.*conflicts with input.*energy\.npy"
    ):
        evaluate_dataset(multi_pt, pair, head="water", detail_file=tmp_path / "detail")
    assert source.read_bytes() == original
    (Path(pair) / "set.000" / "force.npy").symlink_to(Path(pair) / "values")
    for missing in (
        "set.000/virial.npy",
        "set.001/log",
        "set.002",
        "data.mdb",
        "values",
    ):
        target = Path(pair) / missing
        with pytest.raises(ValueError, match="conflicts with input"):
            main(["neighbor-stat", "-s", pair, "-r", "3", "-l", str(target)])
        assert not target.exists()
    assert not (Path(pair) / "set.001").exists()
    manifest = tmp_path / "report.e.out"
    manifest.write_text(f"{pair}\n")
    command = [
        "test",
        "-m",
        str(multi_pt),
        "--task",
        "water",
        "-d",
        str(tmp_path / "report"),
    ]
    for files in (["-f", str(manifest)], ["-s", pair, "-l", str(manifest)]):
        with pytest.raises(ValueError, match=r"report\.e\.out.*conflicts with input"):
            main([*command, *files])
        assert manifest.read_text() == f"{pair}\n"

    source.parent.rename(Path(pair) / "snapshot.000")
    reader = DeepmdData(pair, set_prefix="snapshot")
    with pytest.raises(ValueError, match="conflicts with input"):
        evaluate_dataset(
            multi_pt, reader, head="water", detail_file=tmp_path / "detail"
        )


@pytest.mark.usefixtures("isolated_logging")
def test_future_output_case_matches_volume(
    multi_pt: Path, pair: str, tmp_path: Path
) -> None:
    target = tmp_path / "set.000" / "virial.NPY"
    logs = tmp_path / "Report.E.OUT"
    detail = tmp_path / "report"
    commands = [
        ["neighbor-stat", "-s", pair, "-r", "3", "-l", str(target)],
        ["test", "-m", str(multi_pt), "-s", pair, "-l", str(logs), "-d", str(detail)],
    ]
    if (tmp_path / "TYPE.RAW").exists():
        for command in commands:
            with pytest.raises(ValueError, match="conflicts"):
                main(command)
        assert not target.exists() and not logs.exists()
    else:
        for command in commands:
            main(command)
        assert target.is_file() and logs.is_file()
        assert not logs.samefile(detail.with_suffix(".e.out"))


@pytest.mark.usefixtures("isolated_logging")
def test_python_results_preserve_active_log(
    multi_pt: Path, pair: str, tmp_path: Path
) -> None:
    log = tmp_path / "detail.e.out"
    set_log_handles(logging.INFO, log)
    logger = logging.getLogger("deepmd")
    logger.info("begin")
    alias = tmp_path / "deviation"
    alias.hardlink_to(log)
    with DeepPot(multi_pt, head="water", device="cpu") as model:
        with pytest.raises(ValueError, match="conflicts"):
            evaluate_dataset(model, pair, detail_file=tmp_path / "detail")
        with pytest.raises(ValueError, match="conflicts"):
            calc_model_devi(np.zeros((1, 1, 3)), None, [0], [model], fname=str(alias))
    logger.info("end")
    assert log.samefile(alias)
    text = log.read_text()
    assert "begin" in text and "end" in text and "max_devi" not in text


def test_empty_lmdb_preserves_results(
    multi_pt: Path, pair: str, tmp_path: Path
) -> None:
    empty = _create_lmdb(str(tmp_path / "empty.lmdb"), nframes=0)
    target = tmp_path / "detail.e.out"
    target.write_bytes(b"original")
    with DeepEval(multi_pt, head="water", device="cpu") as model:
        for systems in ([pair, empty], [empty]):
            with pytest.raises(RuntimeError, match=r"empty\.lmdb"):
                evaluate_dataset(model, systems, detail_file=tmp_path / "detail")
            assert target.read_bytes() == b"original"


@pytest.mark.usefixtures("isolated_logging")
def test_failed_second_system_preserves_results(
    multi_pt: Path, pair: str, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A rejected element in a later system invalidates the complete export."""
    other = write_system(
        tmp_path_factory.mktemp("other"),
        np.array([0]),
        [{"coord": np.zeros((1, 3)), "box": np.eye(3).reshape(1, 9)}],
        type_map=["Si"],
    )
    manifest = tmp_path / "systems.txt"
    manifest.write_text(f"{pair}\n{other}\n")
    options = ["-m", str(multi_pt), "--task", "water", "-f", str(manifest)]
    folder = tmp_path / "results"
    folder.mkdir()
    for command, option, output, filename in (
        ("test", "-d", "detail", "detail.e.out"),
        ("embed", "-o", "data.h5", "data.h5"),
    ):
        target = folder / filename
        target.write_bytes(b"original")
        with pytest.raises(ValueError, match="Si"):
            main([command, *options, option, str(folder / output)])
        assert target.read_bytes() == b"original"
    assert len(list(folder.iterdir())) == 2


def test_export_head_identity(multi_pt: Path, pair: str, tmp_path: Path) -> None:
    """Each exported program reproduces its source branch's prediction."""
    from deepmd.execution.bindings.records import (
        serialize_model,
    )
    from deepmd.export.serialization import (
        export_model_record,
        restore_export_head,
    )

    water_pte = tmp_path / "water.pte"
    export_model_record(
        str(water_pte), serialize_model(*restore_export_head(str(multi_pt), head="h2o"))
    )
    single_pte = tmp_path / "single.pte"
    config = {**model_params(seed=1), "type_map": ["O", "H"]}
    export_model_record(
        str(single_pte), serialize_model(get_model(dict(config)).eval(), config)
    )
    source = evaluate_dataset(multi_pt, pair, head="water", device="cpu")
    other = evaluate_dataset(multi_pt, pair, head=0, device="cpu")
    named = evaluate_dataset(water_pte, pair, device="cpu")
    unnamed = evaluate_dataset(single_pte, pair, device="cpu")
    assert (other.head, named.head, unnamed.head) == ("other", "water", None)
    assert named.metrics["mae_e"].value == pytest.approx(source.metrics["mae_e"].value)
    assert other.metrics["mae_e"].value == pytest.approx(unnamed.metrics["mae_e"].value)
    assert other.metrics["mae_e"].value != pytest.approx(named.metrics["mae_e"].value)


def test_mixed_nloc_lmdb(multi_pt: Path, tmp_path: Path) -> None:
    """LMDB keeps per-group sources in sorted atom-count order."""
    lmdb_path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    lmdb = evaluate_dataset(multi_pt, lmdb_path, head="water", device="cpu")
    assert [(s.source, s.frames) for s in lmdb.sources] == [
        (f"{lmdb_path} [nloc=6]", 4),
        (f"{lmdb_path} [nloc=9]", 4),
        (f"{lmdb_path} [nloc=12]", 2),
    ]
    assert [s.metrics["mae_e"].weight for s in lmdb.sources] == [4.0, 4.0, 2.0]
    assert [s.metrics["mae_f"].weight for s in lmdb.sources] == [72.0, 108.0, 72.0]
    assert (lmdb.metrics["mae_e"].weight, lmdb.metrics["mae_f"].weight) == (10.0, 252.0)
