# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stage an npm release with a matching C library in the release directory."""

import argparse
import json
import shlex
import shutil
from pathlib import (
    Path,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("version", help="npm version matching the DeePMD-kit release")
version = parser.parse_args().version
if version.startswith("0."):
    parser.error("Specify a release version, for example 4.0.0")

local = Path(__file__).resolve().parent
if not (local / "binding.gyp.pack").is_file():
    parser.error("Run package/prepublish.py from the Node.js build directory")

release = local.with_name("release")
package = json.loads((local / "package.json").read_text())
del package["private"]
package["version"] = version
archive = (
    "https://github.com/deepmodeling/deepmd-kit/releases/download/"
    f"v{version}/libdeepmd_c.tar.gz"
)
package["scripts"]["install"] = (
    f"curl -fL {shlex.quote(archive)} -o libdeepmd_c.tar.gz && "
    "tar -xzf libdeepmd_c.tar.gz && node-gyp rebuild"
)

release.mkdir(exist_ok=True)
for name in ("README.md", *package["files"]):
    source = "binding.gyp.pack" if name == "binding.gyp" else name
    shutil.copyfile(local / source, release / name)
(release / "package.json").write_text(json.dumps(package, indent=2) + "\n")
