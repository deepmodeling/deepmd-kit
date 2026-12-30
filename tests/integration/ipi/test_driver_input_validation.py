# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate the endpoint and atom types before connecting to i-PI."""

import json
import subprocess
from pathlib import (
    Path,
)

import pytest

from .driver_session import (
    water_model,
)


def run_driver(
    tmp_path: Path,
    model: Path,
    mapping: dict[str, float] | None,
    *,
    header: str = "1",
    port: float = 31415,
) -> subprocess.CompletedProcess[str]:
    coord = tmp_path / "coord.xyz"
    coord.write_text(f"{header}\nwater\nO 0 0 0\n")
    config = tmp_path / "config.json"
    settings = {
        "verbose": False,
        "use_unix": False,
        "port": port,
        "host": "unused",
        "graph_file": str(model),
        "coord_file": str(coord),
    }
    if mapping is not None:
        settings["atom_type"] = mapping
    config.write_text(json.dumps(settings))
    return subprocess.run(
        ["dp_ipi", str(config)],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("port", [0, 65537, 31415.5])
def test_invalid_tcp_port(tmp_path: Path, port: float) -> None:
    result = run_driver(tmp_path, tmp_path / "missing.pt2", {"O": 0}, port=port)
    assert result.returncode == 1, result.stderr
    assert f"port = {port} must be" in result.stderr


@pytest.mark.parametrize("header", ["1.5", "\n1"])
def test_invalid_atom_count(tmp_path: Path, header: str) -> None:
    result = run_driver(tmp_path, tmp_path / "missing.pt2", {"O": 0}, header=header)
    assert result.returncode == 1, result.stderr
    assert "Invalid XYZ header" in result.stderr


@pytest.mark.parametrize(
    ("mapping", "error"),
    [
        (
            {"H": 1},
            "Unknown atom name 'O' in coordinate file: no matching entry in atom_type.",
        ),
        (None, "invalid atom_type configuration: expected a JSON object."),
    ],
    ids=["unknown-atom", "missing-map"],
)
def test_missing_atom_types(
    tmp_path: Path, mapping: dict[str, float] | None, error: str
) -> None:
    # A missing model distinguishes validation from model loading.
    result = run_driver(tmp_path, tmp_path / "missing.pt2", mapping)
    assert result.returncode == 1, result.stderr
    assert result.stderr.endswith(f"dp_ipi: {error}\n")


@pytest.mark.parametrize("index", [0.8, -1, 2**32, 2])
def test_invalid_atom_type_index(tmp_path: Path, index: float) -> None:
    # Every entry must be valid, even if the XYZ file omits that element.
    result = run_driver(tmp_path, water_model(), {"O": 0, "H": index})
    assert result.returncode == 1, result.stderr
    assert f"dp_ipi: atom_type['H'] = {index}" in result.stderr
