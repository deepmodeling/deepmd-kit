# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check style registration without loading a model.

CI loads the runtime plugin through LAMMPS_PLUGIN_PATH. A standalone plugin
can instead be loaded explicitly with DEEPMD_TEST_PLUGIN.
"""

import os

import pytest


@pytest.mark.skipif(
    not any(
        os.environ.get(key)
        for key in ("DEEPMD_TEST_PLUGIN", "LAMMPS_PLUGIN_PATH", "DEEPMD_TEST_MODEL_DIR")
    ),
    reason="requires a LAMMPS plugin or built-in test installation",
)
def test_host_styles_registered() -> None:
    """Host styles are available independently of Kokkos."""
    from .driver import (
        open_lammps,
    )

    with open_lammps() as lmp:
        for name in ("deepmd", "deepspin", "dpa4spin"):
            assert lmp.has_style("pair", name)
        assert lmp.has_style("compute", "deepmd/fparam/dedn")
        assert lmp.has_style("compute", "deeptensor/atom")
