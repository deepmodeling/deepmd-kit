# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the installed water workflow outside the checkout without pytest."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    Any,
)

import numpy as np


def _copy(parent: Path) -> Path:
    parent.mkdir()
    subprocess.run(["dp", "skills", "example", "water"], cwd=parent, check=True)
    return parent / "water"


def _train(water: Path, name: str) -> dict[str, Any]:
    from deepmd import (
        train,
    )

    run = train.run(f"quickstart/{name}.json", launch_dir=water, output="out.json")
    np.testing.assert_equal((run.batches_consumed, run.updates_applied), (2, 2))
    checkpoint = run.final_checkpoint
    if checkpoint is None or not checkpoint.path.samefile(water / "model.ckpt-2.pt"):
        raise AssertionError(f"Missing final checkpoint for {name}")
    curve = np.loadtxt(water / "lcurve.out")
    np.testing.assert_array_equal(curve[:, 0], [1, 2])
    if not np.isfinite(curve).all() or not (water / "model.ckpt-1.pt").is_file():
        raise AssertionError(f"Incomplete two-step training for {name}")

    # Both architectures share the same type map. Check the actual saved model.
    model = json.loads((water / "out.json").read_bytes())["model"]
    report = subprocess.check_output(
        ["dp", "show", checkpoint.path, "--json"], cwd=water
    )
    saved = json.loads(report)["tasks"]["Default"]
    # Both water inputs request isolated-atom subtraction, but neither
    # supplies isolated energies. The fitted bias leaves subtraction inactive.
    np.testing.assert_equal(model["fitting_net"]["vacuum_ref"], True)
    np.testing.assert_equal(model["preset_out_bias"], None)
    expected = {
        **model,
        "fitting_net": {**model["fitting_net"], "vacuum_ref": False},
        "info": {**model["info"], "observed_type": ["H", "O"]},
    }
    np.testing.assert_equal(saved, expected, err_msg=name)
    return model


def _test(water: Path) -> tuple[np.ndarray, np.ndarray]:
    subprocess.run(
        [
            "dp",
            "test",
            "-m",
            "model.ckpt-2.pt",
            "-s",
            "datasets/water/tiny",
            "-d",
            "details",
            "-l",
            "test.log",
        ],
        cwd=water,
        env={**os.environ, "DP_TEST_CHUNK_ATOMS": "192"},
        check=True,
    )
    report = (water / "test.log").read_text(encoding="utf-8")
    check = subprocess.check_output(
        [sys.executable, "quickstart/check_predictions.py"], cwd=water, text=True
    )
    sys.stdout.write(check)
    for metric, label in (
        ("Energy RMSE/Natoms", "Energy RMSE over 2 frames"),
        ("Force RMSE", "Force RMSE over 1152 components"),
    ):
        value = re.search(rf"{metric}\s*:\s*(\S+)", report)
        if value is None or f"{label}: {value[1]} " not in check:
            raise AssertionError(f"Incorrect {metric} in {water / 'test.log'}")
    energy = np.genfromtxt(water / "details.e.out", skip_header=2, names=True)
    force = np.genfromtxt(water / "details.f.out", skip_header=2, names=True)
    return energy["pred_e"], np.column_stack([force[f"pred_f{a}"] for a in "xyz"])


def _change_label(
    parent: Path, original: Path, energy: np.ndarray, prediction: np.ndarray
) -> None:
    """Only a single force component in the final frame changes."""
    water = _copy(parent)
    shutil.copyfile(original / "model.ckpt-2.pt", water / "model.ckpt-2.pt")
    labels = water / "datasets/water/tiny/set.000/force.npy"
    reference = np.load(labels).reshape(384, 3)
    residual = prediction - reference
    index = (192, 0)
    changed = reference.copy()
    changed[index] += -1 if residual[index] > 0 else 1
    np.save(labels, changed.reshape(2, 576))
    repeated_energy, repeated = _test(water)
    np.testing.assert_allclose(repeated_energy, energy, rtol=0, atol=1e-4)
    np.testing.assert_allclose(repeated, prediction, rtol=0, atol=1e-5)
    delta = float(changed[index]) - float(reference[index])
    expected = (delta**2 - 2 * residual[index] * delta) / 1152
    increase = np.mean((repeated - changed) ** 2) - np.mean(residual**2)
    np.testing.assert_allclose(increase, expected, rtol=0, atol=1e-10)


def _predict(water: Path) -> dict[str, np.ndarray]:
    import dpdata

    system = dpdata.System(str(water / "datasets/water/tiny"), fmt="deepmd/npy")
    labeled = system.predict(str(water / "model.ckpt-2.pt"), driver="dp")
    values = {}
    for name, shape in (
        ("energies", (2,)),
        ("forces", (2, 192, 3)),
        ("virials", (2, 3, 3)),
    ):
        values[name] = labeled[name]
        np.testing.assert_equal(values[name].shape, shape)
        np.testing.assert_equal(np.isfinite(values[name]).all(), True)
    return values


def _check_commands() -> None:
    expected = f"DeePMD-kit v{metadata.version('deepmd-kit')}"
    for command in (["dp"], [sys.executable, "-I", "-m", "deepmd"]):
        version = subprocess.check_output([*command, "--version"], text=True)
        np.testing.assert_equal(version.strip(), expected)
    subprocess.run(["dpa-adapt", "--help"], check=True)
    subprocess.run(["dp", "skills", "read", "deepmd-install"], check=True)


def _check_predictions(
    water: Path, labeled: dict[str, np.ndarray], *, offline: bool
) -> str:
    """Replay the original weights and frames independently of retraining."""
    predictions = water / "predictions.npz"
    if offline:
        with np.load(predictions) as expected:
            for name, value in _predict(water).items():
                np.testing.assert_allclose(
                    value,
                    expected[name],
                    rtol=0,
                    atol=1e-5 if name == "forces" else 1e-4,
                    strict=True,
                )
    else:
        np.savez(predictions, **labeled)
    with (water / "model.ckpt-2.pt").open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_water(root: Path, *, offline: bool = False) -> None:
    """Run preset and explicit models in separate fresh copies."""
    os.environ["DEVICE"] = "cpu"
    _check_commands()
    first = root
    if offline:
        root = first / "offline"
        root.mkdir()
    checkpoints = {}
    for family in ("dpa4c", "dpa4.5"):
        preset = _copy(root / family)
        explicit = _copy(root / f"{family}_explicit")
        model = _train(preset, family)
        np.testing.assert_equal(_train(explicit, f"{family}_explicit"), model)
        np.testing.assert_allclose(
            np.loadtxt(explicit / "lcurve.out"), np.loadtxt(preset / "lcurve.out")
        )
        energy, force = _test(preset)
        other_energy, other_force = _test(explicit)
        np.testing.assert_allclose(other_energy, energy, rtol=0, atol=1e-4)
        np.testing.assert_allclose(other_force, force, rtol=0, atol=1e-5)
        labeled = _predict(preset)
        np.testing.assert_allclose(labeled["energies"], energy, rtol=0, atol=1e-4)
        np.testing.assert_allclose(
            labeled["forces"].reshape(-1, 3), force, rtol=0, atol=1e-5
        )
        checkpoints[family] = _check_predictions(
            first / family / "water", labeled, offline=offline
        )
        if family == "dpa4c":
            _change_label(root / "changed", preset, energy, force)
            replay = _copy(root / "replay")
            # The dataset identity includes its location. Reuse the original
            # source while writing the resumed model to a separate directory.
            config = json.loads((preset / "quickstart/dpa4c.json").read_bytes())
            config["training"]["training_data"]["systems"] = [
                str(preset / "datasets/water/tiny")
            ]
            (replay / "restart.json").write_text(json.dumps(config), encoding="utf-8")
            # A later curve entry must not change the checkpoint's resume step.
            shutil.copyfile(preset / "lcurve.out", replay / "lcurve.out")
            subprocess.run(
                [
                    "dp",
                    "train",
                    "restart.json",
                    "--restart",
                    preset / "model.ckpt-1.pt",
                ],
                cwd=replay,
                check=True,
            )
            curve = np.loadtxt(replay / "lcurve.out")
            np.testing.assert_array_equal(curve[:, 0], [1, 2, 2])
            np.testing.assert_allclose(curve[-1], np.loadtxt(preset / "lcurve.out")[-1])
            resumed_energy, resumed_force = _test(replay)
            np.testing.assert_allclose(resumed_energy, energy, rtol=0, atol=1e-4)
            np.testing.assert_allclose(resumed_force, force, rtol=0, atol=1e-5)

    report = {"checkpoints": checkpoints}
    if offline:
        expected = json.loads((first / "default.json").read_bytes())
        np.testing.assert_equal(report, expected)
    receipt = first / ("offline.json" if offline else "default.json")
    receipt.write_text(json.dumps(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, help="Keep results in a new directory."
    )
    parser.add_argument(
        "--offline", action="store_true", help="Replay the first installation."
    )
    args = parser.parse_args()
    if args.work_dir is not None:
        if not args.offline:
            args.work_dir.mkdir()
        check_water(args.work_dir.resolve(), offline=args.offline)
    elif args.offline:
        parser.error("--offline requires --work-dir")
    else:
        with TemporaryDirectory() as directory:
            check_water(Path(directory))


if __name__ == "__main__":
    main()
