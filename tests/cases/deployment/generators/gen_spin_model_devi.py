#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the two independently seeded virtual-spin models for deviation tests."""

from ...paths import (
    DEPLOYMENT_INPUTS,
    model_dir,
)
from .gen_common import (
    export_yaml,
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()
    directory = model_dir(create=True)
    for index, source in enumerate(
        ("deeppot_dpa_spin.yaml", "deeppot_dpa_spin_md1.yaml")
    ):
        target = directory / f"deeppot_dpa_spin_md{index}.pt2"
        export_yaml(str(DEPLOYMENT_INPUTS / source), str(target))


if __name__ == "__main__":
    main()
