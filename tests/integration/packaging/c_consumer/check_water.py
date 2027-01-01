# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the C archive's water client with the unfrozen Python model."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import torch


def main() -> None:
    model, runtime = sys.argv[1:]
    # The Python package has no native extensions of its own.
    torch.ops.load_library(Path("libdeepmd_c/lib/libdeepmd_op_pt.so").resolve())

    from deepmd.execution.programs.archive import (
        decode_model_record,
    )
    from deepmd.export.serialization import (
        export_model_record,
    )
    from deepmd.infer import (
        DeepPot,
    )

    data = decode_model_record(Path(model).read_bytes())
    # The native example uses H-O-H in a periodic 10 Å cube.
    coord = np.array([[5.9572, 5, 5], [5, 5, 5], [4.76, 5.927, 5]])
    with DeepPot(data) as potential:
        energy, force, virial = potential.eval(coord, 10 * np.eye(3), [1, 0, 1])
    export_model_record("model.pt2", data, do_atomic_virial=True)

    output = subprocess.check_output(
        ["./infer_water", "model.pt2"],
        env={**os.environ, "LD_LIBRARY_PATH": runtime},
        text=True,
    )
    sys.stdout.write(output)
    rows = {row[0]: row[2:] for row in map(str.split, output.splitlines()) if row}
    for name, expected in (
        ("energy", energy),
        ("force", force[0]),
        ("virial", virial.reshape(3, 3)),
    ):
        for index, row in enumerate(expected):
            key = name if name == "energy" else f"{name}[{index}]"
            actual = np.asarray(rows[key], dtype=float)
            if not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite {key} from the C client: {actual}")
            np.testing.assert_allclose(actual, row, rtol=1e-12, atol=1e-12, err_msg=key)


if __name__ == "__main__":
    main()
