# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate rank ownership before marker selection."""

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Require a single target for each externally launched MPI case."""
    integration = config.rootpath / "tests/integration"
    for item in items:
        mpi = item.get_closest_marker("mpi") is not None
        cpu = item.get_closest_marker("mpi_cpu") is not None
        cuda = item.get_closest_marker("mpi_cuda") is not None
        if item.path.is_relative_to(integration / "mpi"):
            if not mpi or cpu == cuda or item.get_closest_marker("kokkos"):
                raise pytest.UsageError(
                    f"{item.nodeid}: MPI cases require mpi and exactly one of "
                    "mpi_cpu and mpi_cuda, without kokkos"
                )
        elif (
            cpu
            or cuda
            or (mpi and not item.path.is_relative_to(integration / "lammps"))
        ):
            # LAMMPS launches its own ranks inside the host test.
            raise pytest.UsageError(
                f"{item.nodeid}: externally launched MPI cases belong in tests/integration/mpi"
            )
