# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check style registration without loading a model.

CI loads the runtime plugin through LAMMPS_PLUGIN_PATH. A standalone plugin
can instead be loaded explicitly with DEEPMD_TEST_PLUGIN.
"""

import os

import pytest


@pytest.mark.skipif(
    not any(
        os.environ.get(key) for key in ("DEEPMD_TEST_PLUGIN", "LAMMPS_PLUGIN_PATH")
    ),
    reason="requires an installed LAMMPS plugin",
)
def test_host_styles_registered() -> None:
    """Host styles are available independently of Kokkos."""
    from tests.integration.lammps.host.driver import (
        open_lammps,
    )

    with open_lammps() as lmp:
        assert lmp.has_style("pair", "deepmd")
        for name in ("deepspin", "dpa4spin"):
            assert lmp.has_style("pair", name) == lmp.has_package("SPIN")
        for name in ("deepmd/kk/host", "dpa4spin/kk/host"):
            assert not lmp.has_style("pair", name)
        assert lmp.has_style("compute", "deepmd/fparam/dedn")
        assert lmp.has_style("compute", "deeptensor/atom")
