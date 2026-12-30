# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the npm release to its matching C library archive."""

import json
import shutil
from pathlib import (
    Path,
)

manifest = Path("package.json")
package = json.loads(manifest.read_text())
version = package["version"]
if version.startswith("0."):
    raise ValueError("Set a release version in package.json before publishing")

archive = (
    "https://github.com/deepmodeling/deepmd-kit/releases/download/"
    f"v{version}/libdeepmd_c.tar.gz"
)
package["scripts"]["install"] = (
    f"curl -fL {archive} -o libdeepmd_c.tar.gz && "
    "tar -xzf libdeepmd_c.tar.gz && node-gyp rebuild"
)
shutil.copyfile("binding.gyp.pack", "binding.gyp")
manifest.write_text(json.dumps(package, indent=2) + "\n")
