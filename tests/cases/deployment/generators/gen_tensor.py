#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile the periodic dipole and polarizability reference models."""

from ...paths import (
    REFERENCE,
    model_dir,
)
from .gen_common import (
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()

    from deepmd.execution.programs.archive import (
        decode_model_record,
    )
    from deepmd.export.serialization import (
        export_model_record,
    )

    directory = model_dir(create=True)
    reference = REFERENCE / "tensor"
    for task in ("dipole", "polar"):
        data = decode_model_record((reference / f"{task}.json").read_text())
        export_model_record(str(directory / f"deeptensor_{task}.pt2"), data)


if __name__ == "__main__":
    main()
