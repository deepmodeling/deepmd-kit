# SPDX-License-Identifier: LGPL-3.0-or-later
"""Installed native library directory and build metadata."""

import os
from configparser import (
    ConfigParser,
)
from ctypes import (
    CDLL,
    RTLD_GLOBAL,
)
from functools import (
    cache,
)
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)

import deepmd.lib

SHARED_LIB_DIR = Path(deepmd.lib.__path__[0])
CONFIG_FILE = SHARED_LIB_DIR / "run_config.ini"


def _get_package_constants() -> dict[str, str]:
    """Read the configuration installed alongside the native libraries."""
    config = ConfigParser(interpolation=None)
    with CONFIG_FILE.open() as stream:
        config.read_file(stream)
    return dict(config.items("CONFIG"))


GLOBAL_CONFIG = _get_package_constants()


@cache
def load_mpi_library(system: str) -> Path | None:
    """Use the MPI ABI linked by release wheels, including for native clients.

    Resolve by library name first so a host with MPI already loaded retains
    its communicator and process state. A wheel installed below a virtual
    environment may need an explicit search directory for child processes.
    """
    if GLOBAL_CONFIG.get("cibuildwheel") != "1" or system not in ("Linux", "Darwin"):
        return None
    name = "libmpi.so.12" if system == "Linux" else "libmpi.12.dylib"
    try:
        CDLL(name, mode=RTLD_GLOBAL)
        return None
    except OSError:
        pass

    try:
        files = metadata.files("mpich") or ()
    except metadata.PackageNotFoundError:
        files = ()
    for entry in files:
        if entry.name == name:
            library = Path(os.path.abspath(entry.locate()))
            if library.is_file():
                CDLL(str(library), mode=RTLD_GLOBAL)
                return library.parent
    raise RuntimeError(
        f"Could not load {name} for the DeePMD-kit wheel. Install mpich for {system}."
    )
