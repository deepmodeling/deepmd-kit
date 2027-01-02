# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line prediction, scoring and independent startup checks."""

import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt.cli.arguments import (
    get_parser,
)
from dpa_adapt.cli.main import (
    main,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy


@pytest.mark.cpu_ci
def test_help_in_fresh_process() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from dpa_adapt.cli.main import main; main([]); "
            "assert not {'torch', 'dpdata', 'sklearn'} & sys.modules.keys()",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "usage:" in result.stdout
    assert "subcommands" in result.stdout


@pytest.mark.cpu_ci
def test_invalid_options_precede_file_access(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    cv = ["cv", "--pretrained", "missing.pt", "--data", "missing", "--cv"]
    attach = [
        "data",
        "attach-labels",
        "--data",
        "missing",
        "--values",
        "missing.npy",
        "--head-json",
        "--head",
    ]
    for args, message in [
        ([*cv, "1"], "holdout or an integer of at least 2"),
        ([*attach, "{"], "valid JSON fitting definition"),
    ]:
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
        assert message in capsys.readouterr().err
    output = tmp_path / "run"
    for strategy, name in (("frozen_head", "input.json"), ("mft", "mft_input.json")):
        with pytest.raises(ValueError, match="conflicts"):
            main(
                [
                    "fit",
                    "--strategy",
                    strategy,
                    "--pretrained",
                    "missing.pt",
                    "--train-data",
                    "missing",
                    "--output-dir",
                    str(output),
                    "--log-path",
                    str(output / name),
                ]
            )
    assert not output.exists()


@pytest.mark.cpu_ci
def test_fit_options() -> None:
    parser = get_parser()
    common = ["fit", "--pretrained", "model.pt", "--train-data", "a", "b,c"]
    options = parser.parse_args(
        [
            *common,
            "--strategy",
            "mft",
            "--batch-size",
            "64",
            "--aux-batch-size",
            "128",
            "--downstream-batch-size",
            "auto:512",
            "--fparam-dim",
            "2",
        ]
    )
    assert options.batch_size == 64
    assert options.aux_batch_size == 128
    assert options.downstream_batch_size == "auto:512"
    assert options.fparam_dim == 2
    assert parser.parse_args(common).fparam_dim == 0


def test_cli_properties(
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check multi-target order and metrics through the same commands as a user."""

    def run(*args: str) -> str:
        with pytest.raises(SystemExit) as end:
            main(args)
        assert end.value.code == 0
        return capsys.readouterr().out

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    source = [
        "--pretrained",
        pretrained,
        "--model-branch",
        "source",
        "--type-map",
        "H, O",
    ]
    data = ["--data", *systems_npy]
    run("data", "validate", *data)
    alias = tmp_path / "log"
    alias.hardlink_to(pretrained)
    with pytest.raises(ValueError, match="conflicts"):
        main(["cv", *source, *data, "--log-path", str(alias)])
    coords = Path(systems_npy[0]) / "set.000/coord"
    with pytest.raises(ValueError, match="conflicts"):
        main(["extract-descriptors", *source, *data, "--output", str(coords)])
    run("extract-descriptors", *source, *data, "--output", "features")
    assert np.load("features.npy").shape == (3, 16)
    run(
        "fit",
        *source,
        "--train-data",
        ",".join(systems_npy),
        "--target-key",
        "gap,energy",
        "--predictor",
        "ridge",
        "--output",
        "fit.pth",
    )
    bundle = ["--model", "fit.pth", *data]
    original = Path(pretrained).read_bytes()
    (tmp_path / "source-copy.npy").hardlink_to(pretrained)
    with pytest.raises(ValueError, match="conflicts"):
        main(["predict", *bundle, "--output", "source-copy"])
    with pytest.raises(ValueError, match="conflicts"):
        main(["evaluate", *bundle, "--log-path", str(alias)])
    assert Path(pretrained).read_bytes() == original
    run("predict", *bundle, "--output", "prediction.npy")
    predicted = np.load("prediction.npy")
    assert predicted.shape == (3, 2)
    np.testing.assert_allclose(predicted[:, 0], 2 * predicted[:, 1])
    output = run("evaluate", *bundle)
    reference = np.array([1.5, 1.7, 1.8])
    mae = np.mean(np.abs(predicted[:, 1] - reference))
    assert f"MAE[energy] = {mae:.6f}" in output
    assert f"MAE[gap] = {2 * mae:.6f}" in output
    for system in systems_npy:
        folder = Path(system) / "set.000"
        np.save(folder / "fparam.npy", np.load(folder / "gap.npy"))
    scores = run(
        "cv",
        "--fparam-dim",
        "1",
        *source,
        *data,
        "--label-key",
        "gap",
        "--group-by",
        "system",
        "--cv",
        "2",
        "--predictor",
        "ridge",
    )
    assert "2 groups" in scores and "N valid[gap]" in scores


@pytest.mark.cpu_ci
def test_nested_training_input_is_protected(tmp_path: Path) -> None:
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )

    parent = tmp_path / "data"
    system = write_system(parent / "child")
    source = tmp_path / "model.pt"
    source.touch()
    coords = system / "set.000/coord.npy"
    original = coords.read_bytes()
    log = tmp_path / "log"
    log.hardlink_to(coords)
    with pytest.raises(ValueError, match="conflicts"):
        main(
            [
                "fit",
                "--strategy",
                "finetune",
                "--pretrained",
                str(source),
                "--train-data",
                str(parent),
                "--target-key",
                "",
                "--log-path",
                str(log),
            ]
        )
    assert coords.read_bytes() == original


def test_nested_source_order(
    pretrained: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep each requested occurrence when a system contains a child system."""
    from dpa_adapt import (
        extract_descriptors,
    )
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def run(*args: str) -> str:
        with pytest.raises(SystemExit) as end:
            main(args)
        assert end.value.code == 0
        return capsys.readouterr().out

    coords = np.zeros((2, 6))
    coords[:, 3] = [1.2, 1.7]
    write_system(Path("parent"), nframes=2, gap=np.full(2, 3.0), coord=coords)
    write_system(Path("parent/child"), nframes=2, gap=np.zeros(2))
    write_system(Path("train"), nframes=2, gap=np.zeros(2))
    source = ["--pretrained", pretrained, "--model-branch", "source"]
    run(
        "fit",
        *source,
        "--train-data",
        "train",
        "--target-key",
        "gap",
        "--predictor",
        "ridge",
        "--output",
        "fit.pth",
    )
    expected = extract_descriptors("parent", pretrained, "selected", cache=False)
    assert expected.shape == (4, 16)
    assert len(np.unique(expected, axis=0)) == 4
    for roots, rows, mae in (
        (["parent"], [0, 1, 2, 3], 1.5),
        (["parent/child"], [0, 1], 0.0),
        (["parent/child", "parent"], [0, 1, 0, 1, 2, 3], 1.0),
    ):
        data = ["--data", *roots]
        bundle = ["--model", "fit.pth", *data]
        for log in ([], ["--log-path", "score.log"]):
            output = run("evaluate", *bundle, *log)
            assert f"N valid : {len(rows):.6f}" in output
            assert f"MAE  : {mae:.6f}" in output
        run("predict", *bundle, "--output", "prediction")
        np.testing.assert_array_equal(
            np.load("prediction.npy"), np.zeros((len(rows), 1))
        )
        run("extract-descriptors", *source, *data, "--output", "out", "--no-cache")
        np.testing.assert_array_equal(np.load("out.npy"), expected[rows])
