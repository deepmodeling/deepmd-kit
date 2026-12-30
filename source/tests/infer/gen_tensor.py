#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile the periodic dipole and polarizability reference models."""

from pathlib import (
    Path,
)

from gen_common import (
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()

    from deepmd.pt_expt.export.archive import (
        decode_model_record,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    directory = Path(__file__).parent
    reference = directory.parent / "reference" / "tensor"
    for task in ("dipole", "polar"):
        data = decode_model_record((reference / f"{task}.json").read_text())
        deserialize_to_file(str(directory / f"deeptensor_{task}.pt2"), data)


if __name__ == "__main__":
    main()
