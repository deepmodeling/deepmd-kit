#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the two independently seeded virtual-spin models for deviation tests."""

from ..paths import (
    infer_path,
)
from .gen_common import (
    export_yaml,
    model_dir,
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()
    directory = model_dir()
    for index in range(2):
        stem = f"deeppot_dpa_spin_md{index}"
        export_yaml(str(infer_path / f"{stem}.yaml"), str(directory / f"{stem}.pt2"))


if __name__ == "__main__":
    main()
