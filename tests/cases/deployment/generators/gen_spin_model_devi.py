#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the second virtual-spin model for deviation tests."""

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
    source = DEPLOYMENT_INPUTS / "deeppot_dpa_spin_md1.yaml"
    export_yaml(str(source), str(directory / source.with_suffix(".pt2").name))


if __name__ == "__main__":
    main()
