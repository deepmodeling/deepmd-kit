# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line prediction, scoring and independent startup checks."""

import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt.cli import (
    get_parser,
    main,
)


def test_help_in_fresh_process() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from dpa_adapt.cli import main; main([]); "
            "assert not {'torch', 'dpdata', 'sklearn'} & sys.modules.keys()",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "usage:" in result.stdout
    assert "subcommands" in result.stdout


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
    source = ["--pretrained", pretrained, "--model-branch", "source"]
    data = ["--data", *systems_npy]
    run("data", "validate", *data)
    run("extract-descriptors", *source, *data, "--output", "features.npy")
    assert np.load("features.npy").shape == (3, 16)
    run(
        "fit",
        *source,
        "--train-data",
        ",".join(systems_npy),
        "--type-map",
        "H, O",
        "--target-key",
        "gap,energy",
        "--predictor",
        "ridge",
        "--output",
        "fit.pth",
    )
    bundle = ["--model", "fit.pth", *data]
    run("predict", *bundle, "--output", "prediction.npy")
    predicted = np.load("prediction.npy")
    assert predicted.shape == (3, 2)
    np.testing.assert_allclose(predicted[:, 0], 2 * predicted[:, 1])
    output = run("evaluate", *bundle)
    reference = np.array([1.5, 1.7, 1.8])
    mae = np.mean(np.abs(predicted[:, 1] - reference))
    assert f"MAE[energy] = {mae:.6f}" in output
    assert f"MAE[gap] = {2 * mae:.6f}" in output
    scores = run(
        "cv",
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
    assert "2 independent groups" in scores
