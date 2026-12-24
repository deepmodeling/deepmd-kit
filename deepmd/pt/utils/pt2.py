# SPDX-License-Identifier: LGPL-3.0-or-later
"""AOTInductor package layout shared by the PyTorch backends."""

import os
import tempfile
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)

# PyTorch decodes extra files as UTF-8. Nested programs contain binary ZIP data.
PT2_EXTRA_PREFIX = "model/extra/"
PT2_BINARY_PREFIX = "model/data/deepmd/"


@contextmanager
def pt2_package_path(destination: str) -> Iterator[str]:
    """Stage a package with a stable ZIP root next to its destination.

    PyTorch derives the archive root from the output filename. The compiled
    program and all supplementary records must share the same root.
    """
    with tempfile.TemporaryDirectory(
        dir=os.path.dirname(os.path.abspath(destination))
    ) as directory:
        package = os.path.join(directory, "model.pt2")
        yield package
        os.replace(package, destination)
