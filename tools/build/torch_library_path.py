# SPDX-License-Identifier: LGPL-3.0-or-later
"""Locate PyTorch and its NVIDIA libraries for native clients on Linux."""

import sys
from pathlib import (
    Path,
)

if __name__ == "__main__":
    import torch

    root = Path(torch.__file__).resolve().parent
    dirs = [root / "lib", *sorted(root.parent.glob("nvidia/*/lib"))]
    sys.stdout.write(":".join(map(str, dirs)) + "\n")
