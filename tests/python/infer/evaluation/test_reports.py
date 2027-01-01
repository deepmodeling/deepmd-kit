# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dataset evaluation across model heads, storage formats and source boundaries."""

import json
import logging
from collections.abc import (
    Mapping,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.checkpoint import (
    read,
    write,
)
from deepmd.cli.log_setup import (
    command_logging,
)
from deepmd.cli.main import (
    main,
)
from deepmd.data import (
    open_dataset,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.files.log_file import (
    activate_file_logging,
)
from deepmd.infer import (
    DatasetSplit,
    evaluate_dataset,
    open_session,
    write_model_deviation,
)
from tests.cases.model_inputs.se_a import (
    model_params,
)
from tests.cases.sources.lmdb import (
    _create_lmdb,
    water_frame,
    write_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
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
        models[name] = build(dict(config)).to(torch.float64).eval()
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

    with open_session(multi_pt, task="water", device="cpu") as water:
        outputs = ("energy", "force", "virial", "atom_energy")
        pred_a = water.predict(
            AtomicFrames(coord_a.reshape(2, 2, 3), np.array([0, 1])), outputs=outputs
        )
        pred_b = water.predict(
            AtomicFrames(
                coord_b.reshape(3, 3, 3),
                np.array([0, 1, 1]),
                pbc=True,
                cell=box_b.reshape(3, 3, 3),
            ),
            outputs=outputs,
        )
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
                    "energy": pred_a["energy"] + np.array([1.0, 3.0]),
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
        with pytest.raises(ValueError, match="opening the session"):
            evaluate_dataset(water, [sys_a], task="water")

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "2")
    report = evaluate_dataset(
        multi_pt,
        [sys_a, sys_b],
        task="h2o",
        atomic=True,
        device="cpu",
        detail_file=tmp_path / "detail",
    )
    detail = tmp_path / "detail.f.out"
    lines = detail.read_text().splitlines()
    assert lines[0] == f"# source 0 {sys_a}"
    assert lines[7] == f"# source 1 {sys_b}"
    rows = np.genfromtxt(detail, names=True, skip_header=2)
    np.testing.assert_array_equal(rows["source"], [0] * 4 + [1] * 9)
    np.testing.assert_array_equal(rows["slot"], [0, 1] * 2 + [0, 1, 2] * 3)
    np.testing.assert_array_equal(rows["compared"], [1] * 4 + [0] * 9)
    assert (report.model, report.task, report.output_kind, report.readout) == (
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
    """An invalid label request must not close either borrowed resource."""
    with (
        open_dataset(pair) as data,
        open_session(multi_pt, task="water", device="cpu") as model,
    ):
        with pytest.raises(ValueError, match=r"atom_ener.*frame 0"):
            evaluate_dataset(model, data, atomic=True)
        assert (
            evaluate_dataset(model, data).metrics
            == evaluate_dataset(model, pair).metrics
        )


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
        evaluate_dataset(multi_pt, pair, task="water", detail_file=tmp_path / "detail")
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

    with (
        open_dataset(pair) as reader,
        pytest.raises(ValueError, match="conflicts with input"),
    ):
        evaluate_dataset(
            multi_pt, reader, task="water", detail_file=tmp_path / "detail"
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
    with command_logging(logging.INFO, log):
        activate_file_logging()
        logger = logging.getLogger("deepmd")
        logger.info("begin")
        alias = tmp_path / "deviation"
        alias.hardlink_to(log)
        with pytest.raises(ValueError, match="conflicts"):
            evaluate_dataset(multi_pt, pair, detail_file=tmp_path / "detail")
        with pytest.raises(ValueError, match="conflicts"):
            write_model_deviation([multi_pt], [pair], output=alias)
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
    with open_session(multi_pt, task="water", device="cpu") as model:
        for systems in ([pair, empty], [empty]):
            with pytest.raises(ValueError, match=r"empty\.lmdb"):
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


def test_task_identity(multi_pt: Path, pair: str) -> None:
    """An alias selects a canonical branch regardless of its storage position."""
    source = evaluate_dataset(multi_pt, pair, task="water", device="cpu")
    other = evaluate_dataset(multi_pt, pair, task="other", device="cpu")
    alias = evaluate_dataset(multi_pt, pair, task="H2O", device="cpu")
    assert (other.task, source.task, alias.task) == ("other", "water", "water")
    assert alias.metrics == source.metrics
    assert other.metrics["mae_e"].value != pytest.approx(source.metrics["mae_e"].value)


def test_mixed_nloc_lmdb(multi_pt: Path, tmp_path: Path) -> None:
    """Slot width affects batching, never source identity or frame order."""
    sizes = [3, 2, 3, 2]
    frames = [water_frame(size, index) for index, size in enumerate(sizes)]
    del frames[1]["energies"], frames[1]["forces"]
    frames[2]["frame_mask"] = 0
    path = write_lmdb(
        tmp_path / "mixed.lmdb",
        {"nframes": len(sizes), "frame_idx_fmt": "012d", "type_map": ["O", "H"]},
        frames,
    )
    with open_session(multi_pt, device="cpu") as model:
        reference = [
            model.predict(
                AtomicFrames(
                    np.frombuffer(frame["coords"]["data"]).reshape(-1, 3),
                    np.frombuffer(frame["atom_types"]["data"], dtype=np.int64),
                    pbc=True,
                    cell=np.frombuffer(frame["cells"]["data"]).reshape(3, 3),
                ),
                outputs=("energy",),
            )["energy"].item()
            for frame in frames
        ]
        result = evaluate_dataset(model, path, detail_file=tmp_path / "run.A")
    (source,) = result.sources
    assert (source.source, source.frames) == (path, len(sizes))
    assert source.metrics["mae_e"].weight == 2
    assert source.metrics["mae_f"].weight == 15
    rows = np.genfromtxt(tmp_path / "run.A.e.out", names=True, skip_header=2)
    np.testing.assert_array_equal(rows["frame"], np.arange(len(sizes)))
    np.testing.assert_array_equal(rows["natoms"], sizes)
    np.testing.assert_array_equal(rows["observed"], [1, 0, 1, 1])
    np.testing.assert_array_equal(rows["valid"], 1)
    np.testing.assert_array_equal(rows["compared"], [1, 0, 0, 1])
    np.testing.assert_array_equal(np.isnan(rows["data_e"]), [False, True, False, False])
    np.testing.assert_allclose(rows["pred_e"], reference)


@pytest.mark.usefixtures("isolated_logging")
def test_named_dataset_split(
    multi_pt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task request is independent of the model's resolved default."""
    monkeypatch.chdir(tmp_path)
    source = Path("sample")
    write_system(
        source,
        np.array([0, 1]),
        [
            {
                "coord": np.array([[0.0, 0, 0, 1.0, 0, 0]]),
                "energy": np.array([[value]]),
                "numb_copy": np.array([[copies]]),
            }
            for value, copies in [(3.0, 0), (0.0, 3)]
        ],
        type_map=["O", "H"],
    )
    (source / "nopbc").touch()
    config = Path("configs/input.json")
    config.parent.mkdir()
    config.write_text(
        json.dumps(
            {
                "model": {
                    "model_dict": {
                        "other": {"model_branch_alias": ["Default"]},
                        "water": {"model_branch_alias": ["H2O"]},
                    },
                },
                "training": {
                    "data_dict": {
                        "other": {
                            "training_data": {
                                "systems": ["sample", "sample"],
                                "batch_size": "filter:1",
                                "min_pair_dist": 2.0,
                            },
                        },
                        "water": {"training_data": {"systems": ["sample"]}},
                    },
                },
            }
        )
    )
    split = DatasetSplit(config, "training")
    with pytest.raises(ValueError, match=r"Default.*water.*other"):
        evaluate_dataset(multi_pt, split)
    standalone = tmp_path / "water.pt"
    write(standalone, read(multi_pt).restore("water"))
    selected = evaluate_dataset(standalone, split)
    assert (selected.task, selected.data_task) == ("water", "water")
    assert len(selected.sources) == 1
    with pytest.raises(ValueError, match="Unknown task"):
        evaluate_dataset(standalone, split, task="other")
    result = evaluate_dataset(multi_pt, split, data_task="other", detail_file="direct")
    assert (result.task, result.data_task) == ("water", "other")
    assert [(s.occurrence, s.frames) for s in result.sources] == [(0, 2), (1, 2)]
    assert result.metrics["mae_e"].weight == 4
    rows = np.genfromtxt("direct.e.out", names=True, skip_header=2)
    np.testing.assert_array_equal(rows["source"], [0, 0, 1, 1])
    np.testing.assert_array_equal(rows["frame"], [0, 1, 0, 1])
    np.testing.assert_array_equal(rows["data_e"], [3, 0, 3, 0])
    with open_session(multi_pt, device="cpu") as model:
        selected = evaluate_dataset(model, split)
        assert (selected.task, selected.data_task) == ("water", "water")
    main(
        [
            "test",
            "-m",
            str(multi_pt),
            "--train-data",
            str(config),
            "--task",
            "h2o",
            "-d",
            "cli",
        ]
    )
    np.testing.assert_allclose(np.loadtxt("cli.e.out"), np.loadtxt("direct.e.out")[:2])


def test_prediction_windows(
    multi_pt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, measured zero and ineligible labels retain distinct states."""
    from deepmd.infer import (
        iter_predictions,
    )

    sets = [
        {"coord": np.array([[0.0, 0.0, 0.0, distance, 0.0, 0.0]])}
        for distance in (1.0, 1.2, 1.4)
    ]
    sets[0]["energy"] = np.array([[0.0]])
    sets[2].update(energy=np.array([[3.0]]), frame_mask=np.array([0]))
    write_system(tmp_path, np.array([0, 1]), sets, type_map=["O", "H"])
    (tmp_path / "nopbc").touch()
    with (
        open_session(multi_pt, device="cpu") as session,
        open_dataset(tmp_path) as data,
    ):
        monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
        first, last = iter_predictions(
            session, data, outputs=("energy", "force"), references=True
        )
        assert list(first.selection.frame_indices) == [0, 1]
        assert list(last.selection.frame_indices) == [2]
        assert first.references["force"] is None
        assert not first.comparable("force").any()
        assert first.references["energy"].values[0] == 0.0
        np.testing.assert_array_equal(first.comparable("energy"), [True, False])
        assert last.references["energy"].values[0] == 3.0
        assert not last.comparable("energy").any()
        assert last.result.valid("energy").all()
        monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "16")
        (whole,) = iter_predictions(session, data, outputs=("energy",))
        assert not whole.references
    np.testing.assert_allclose(
        whole.result["energy"],
        np.concatenate([first.result["energy"], last.result["energy"]]),
        atol=1e-12,
    )


def test_distinct_property_units(tmp_path: Path) -> None:
    """Physical columns keep their own errors in separate or joint readouts."""
    from deepmd.atomistic.quantities import (
        QuantitySpec,
    )
    from deepmd.dpmodel.composition.evaluation.computation import (
        Computation,
        DirectValues,
        Response,
    )

    class Properties(torch.nn.Module):
        output_kind = "property"
        input_specs: Mapping[str, QuantitySpec] = {}
        feature_specs: Mapping[str, QuantitySpec] = {}
        responses: Mapping[str, Response] = {}
        output_specs: Mapping[str, QuantitySpec] = {
            "gap": QuantitySpec((1,), "eV"),
            "size": QuantitySpec((1,), "Å"),
            "pair": QuantitySpec((("gap", "size"),), ("eV", "Å")),
        }
        reference_columns: Mapping[str, str] = {key: key for key in output_specs}

        def get_type_map(self) -> list[str]:
            return ["H"]

        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            def compute(frames: AtomicFrames) -> DirectValues:
                values = DirectValues()
                channels = {"gap": slice(1), "size": slice(1, 2), "pair": slice(2)}
                for name in direct_outputs:
                    values.outputs[name] = frames.positions[:, 0, channels[name]]
                return values

            return Computation(compute)

    source = write_system(
        tmp_path / "data",
        np.array([0]),
        [
            {
                "coord": np.array([[1.0, 4.0, 0.0]]),
                "gap": np.zeros(1),
                "size": np.zeros(1),
                "pair": np.zeros((1, 2)),
            }
        ],
        type_map=["H"],
    )
    (Path(source) / "nopbc").touch()
    report = evaluate_dataset(Properties(), source, detail_file=tmp_path / "result")
    assert report.readout == ("gap", "size", "pair")
    for index, (quantity, error, unit) in enumerate(
        (("gap", 1.0, "eV"), ("size", 4.0, "Å")), 1
    ):
        metric = report.metrics[f"mae_property.{quantity}"]
        assert (metric.value, metric.weight, metric.unit) == (error, 1, unit)
        assert report.metrics[f"mae_property.pair[{quantity}]"] == metric
        path = tmp_path / f"result.property_{index}.out"
        assert f"# quantity {quantity} [{unit}]" in path.read_text()
        np.testing.assert_array_equal(np.loadtxt(path)[-2:], [0.0, error])


def test_failed_dataset_close_preserves_details(
    multi_pt: Path, pair: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepmd.data.reading.dataset import (
        Dataset,
    )

    close = Dataset.close

    def fail(dataset: Dataset) -> None:
        close(dataset)
        raise OSError("Dataset close failed")

    existing = tmp_path / "detail.e.out"
    existing.write_text("previous result")
    monkeypatch.setattr(Dataset, "close", fail)
    with pytest.raises(OSError, match="Dataset close failed"):
        evaluate_dataset(multi_pt, pair, task="water", detail_file=tmp_path / "detail")
    assert existing.read_text() == "previous result"
    assert list(tmp_path.glob("detail.*")) == [existing]


@pytest.mark.parametrize("force_dtype", ["float64", "float32"])
def test_evaluation_partitions_disjoint_entries(
    pair: str, tmp_path: Path, force_dtype: str
) -> None:
    """A joint request still requires one entry, independent testing does not."""
    from deepmd.deploy import (
        manifest,
        package,
    )

    energy = manifest.TensorSpec("energy", "float64", (), "eV", reference="energy")
    force = manifest.TensorSpec(
        "force", "float64", ("atom", "xyz"), "eV/Å", reference="force"
    )
    entries = tuple(
        manifest.Entry(
            entry_id=slot.name,
            device="cpu",
            boundary="open",
            layout="padded",
            frame_count=0,
            slot_count=0,
            inputs=manifest.frame_inputs(
                force_dtype if slot is force else "float64", periodic=False
            ),
            outputs=(slot,),
            program=f"data/deepmd/programs/{slot.name}.pt2",
            size=1,
            torch_version="2.13.0",
        )
        for slot in (energy, force)
    )
    info = manifest.Manifest("pair", None, ("O", "H"), 3.0, entries, output_kind="ener")
    path = tmp_path / "pair.pt2"
    package.write(path, info, (b"E", b"F"))
    np.save(Path(pair) / "set.000" / "force.npy", np.zeros((1, 6)))
    with (
        package.open_package(path) as pinned,
        open_session(pinned, device="cpu") as session,
    ):
        cpu = torch.device("cpu")
        pinned.bindings["energy", cpu] = lambda pos, types: {"energy": pos[:, 1, 0]}
        pinned.bindings["force", cpu] = lambda pos, types: {"force": 2 * pos}
        with pytest.raises(ValueError, match="joint"):
            session.prepare(outputs=("energy", "force"))
        if force_dtype == "float32":
            with pytest.raises(ValueError, match="Incompatible geometry"):
                evaluate_dataset(session, pair)
            return
        report = evaluate_dataset(session, pair)
        assert report.metrics["mae_e"].value == 1
        assert report.metrics["mae_f"].value == pytest.approx(2 / 6)
        assert report.sources[0].frames == 1
        assert report.sources[0].forward_calls == 2


def test_staged_reader_close_rolls_back_append(tmp_path: Path) -> None:
    from collections.abc import (
        Iterator,
    )
    from contextlib import (
        contextmanager,
    )
    from typing import (
        BinaryIO,
    )
    from unittest.mock import (
        patch,
    )

    from deepmd.infer.analysis.publication import (
        staged_results,
    )

    destination = tmp_path / "trajectory"
    destination.write_bytes(b"previous")
    original = Path.open

    @contextmanager
    def fail_close(path: Path, mode: str) -> Iterator[BinaryIO]:
        with original(path, mode) as stream:
            yield stream
        if mode == "rb":
            raise OSError("staged read close failed")

    with (
        pytest.raises(OSError, match="staged read close failed"),
        patch.object(Path, "open", fail_close),
        staged_results(tmp_path, [], [destination], append=True) as staging,
        original(staging / destination.name, "wb") as stream,
    ):
        stream.write(b"appended")
    assert destination.read_bytes() == b"previous"


def test_deviation_records_missing_conditions_but_not_explicit_zero(
    tmp_path: Path,
) -> None:
    from tests.cases.model_inputs.se_a import (
        energy_model_params,
    )

    models = []
    for default in (0.25, -0.5):
        params = energy_model_params()
        params["fitting_net"].update(numb_aparam=0, default_fparam=[default])
        models.append(build(params))
    positions = np.array([[0.0, 0, 0, 1, 0, 0]])
    data = write_system(
        tmp_path,
        np.array([0, 1]),
        [{"coord": positions}, {"coord": positions, "fparam": np.zeros((1, 1))}],
        type_map=["O", "H"],
    )
    (tmp_path / "nopbc").touch()
    output = tmp_path / "deviation"
    with (
        open_session(models[0], device="cpu") as first,
        open_session(models[1], device="cpu") as second,
    ):
        write_model_deviation([first, second], [data], output)
    text = output.read_text()
    assert text.count("# member=") == 2
    assert "# defaults fparam=((0.25,), (-0.5,)) frames=0:1" in text
    values = np.loadtxt(output)
    assert values[0, -1] > 0
    assert values[1, -1] == 0
