# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the installed C and C++ water examples with their source checkpoint."""

import os
import subprocess

import numpy as np

from deepmd import (
    infer,
)
from deepmd.structures import (
    AtomicFrames,
)


def _evaluate(client: str) -> dict[str, np.ndarray]:
    text = subprocess.check_output([f"./native-build/{client}", "model.pt2"], text=True)
    if client == "deepmd_cuda_consumer":
        data = np.array(text.split(), dtype=float)
        np.testing.assert_equal(data.shape, (19,))
        return {
            "energy": data[:1],
            "force": data[1:10].reshape(1, 3, 3),
            "virial": data[10:].reshape(1, 3, 3),
        }
    rows = {key: values for key, unit, *values in map(str.split, text.splitlines())}
    return {
        "energy": np.array(rows["energy"], dtype=float),
        **{
            name: np.array([rows[f"{name}[{i}]"] for i in range(3)], dtype=float)[None]
            for name in ("force", "virial")
        },
    }


def main() -> None:
    frames = AtomicFrames(
        positions=np.array([[[5.9572, 5, 5], [5, 5, 5], [4.76, 5.927, 5]]]),
        atom_types=np.array([1, 0, 1]),
        type_map=("O", "H"),
        pbc=True,
        cell=10 * np.eye(3)[None],
    )
    tolerances = {"energy": 1e-4, "force": 1e-5, "virial": 1e-4}
    with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
        reference = session.predict(frames, outputs=tuple(tolerances))
    clients = (
        ("deepmd_cuda_consumer",)
        if os.environ["DEVICE"] == "cuda"
        else ("infer_water_c", "infer_water_hpp", "infer_water_nlist")
    )
    for client in clients:
        actual = _evaluate(client)
        for name, atol in tolerances.items():
            np.testing.assert_array_equal(reference.valid(name), True)
            np.testing.assert_allclose(
                actual[name], reference[name], rtol=0, atol=atol, equal_nan=False
            )


if __name__ == "__main__":
    main()
