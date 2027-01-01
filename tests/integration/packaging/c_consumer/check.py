# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare a standalone C client with the five-frame C-N checkpoint reference."""

import io
import json
import os
import subprocess
import sys
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from zipfile import (
    ZipFile,
)

import numpy as np


def _invalid_programs(program: Path, directory: Path) -> list[Path]:
    """Distinguish an invalid declaration from a runner signature mismatch."""
    with ZipFile(program) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    name = next(key for key in files if key.endswith("/extra/deepmd.json"))
    original = json.loads(files.pop(name))

    def write(stem: str, declaration: dict | None) -> Path:
        path = directory / f"{stem}.pt2"
        with ZipFile(path, "x") as archive:
            for member, data in files.items():
                archive.writestr(member, data)
            if declaration is not None:
                archive.writestr(name, json.dumps(declaration))
        return path

    def padded(declaration: dict, boundary: str) -> dict:
        return next(
            entry
            for entry in declaration["entries"]
            if entry["device"] == "cpu"
            and entry["layout"] == "padded"
            and entry["boundary"] == boundary
        )

    # Swapping whole output definitions keeps the declaration consistent
    # while disagreeing with the order returned by the actual runner.
    mismatch = deepcopy(original)
    outputs = padded(mismatch, "open")["outputs"]
    outputs[0], outputs[1] = outputs[1], outputs[0]
    wrong_dtype = deepcopy(original)
    padded(wrong_dtype, "open")["inputs"][0]["dtype"] = "float32"
    incomplete = deepcopy(original)
    del padded(incomplete, "open")["inputs"][0]["axes"]
    # Only reciprocal programs can pair float32 positions with a float64 cell.
    mixed = deepcopy(original)
    padded(mixed, "periodic")["inputs"][0]["dtype"] = "float32"
    unbounded = deepcopy(original)
    unbounded["entries"][0]["inputs"].append(
        {"name": "charge_spin", "dtype": "int64", "axes": [2], "unit": "1"}
    )
    return [
        write("wrong-output-order", mismatch),
        write("wrong-input-dtype", wrong_dtype),
        write("no-manifest", None),
        write("no-axes", incomplete),
        write("mixed-local-geometry", mixed),
        write("no-index-ranges", unbounded),
        write("no-spin-input", dict(original, spin_scheme="native")),
        write(
            "invalid-type", dict(original, selected_types=[len(original["type_map"])])
        ),
    ]


def main(client: Path, program: Path, reference: Path) -> None:
    with TemporaryDirectory() as directory:
        invalid = _invalid_programs(program, Path(directory))
        output = subprocess.check_output(
            [client.resolve(), program, *invalid],
            text=True,
            env={**os.environ, "AOTI_RUNTIME_CHECK_INPUTS": "1"},
        )
    rows = np.loadtxt(io.StringIO(output))
    if rows.shape != (5, 16) or not np.isfinite(rows).all():
        raise ValueError(
            f"Expected five finite rows of energy, force and virial, got {rows}"
        )
    with np.load(reference) as expected:
        for key, actual in (
            ("energy", rows[:, :1]),
            ("force", rows[:, 1:7].reshape(5, 2, 3)),
            ("virial", rows[:, 7:]),
        ):
            np.testing.assert_allclose(
                actual, expected[key], rtol=1e-11, atol=1e-11, err_msg=key
            )
            sys.stdout.write(
                f"{key} max absolute error {np.max(abs(actual - expected[key])):.6g}\n"
            )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
