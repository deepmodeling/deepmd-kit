#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the water model with and without atomic virials for native inference."""

from pathlib import (
    Path,
)

from .gen_common import (
    model_dir,
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()

    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    directory = model_dir()
    data = load_dp_model(str(Path(__file__).with_name("deeppot_sea.yaml")))
    # The traced derivatives and output signature depend on the request.
    for name, atomic in (
        ("deeppot_sea.pt2", True),
        ("deeppot_sea_no_atomic_virial.pt2", False),
    ):
        deserialize_to_file(str(directory / name), data, do_atomic_virial=atomic)


if __name__ == "__main__":
    main()
