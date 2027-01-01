# SPDX-License-Identifier: LGPL-3.0-or-later
"""Embed the project bibliography in the LAMMPS interface."""

import json
import sys
from pathlib import (
    Path,
)

from citation import (
    SOFTWARE_KEY,
    bibliography,
)


def generate_header(source: Path, output: Path) -> None:
    """Write literal strings for CiteMe without a runtime resource dependency."""
    entries = "\n".join(
        f"    {{{json.dumps(key)}, {json.dumps(text)}}},"
        for key, text in bibliography(source).items()
    )
    header = f"""// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
namespace {{
constexpr char software_key[] = "{SOFTWARE_KEY}";
constexpr struct {{
  const char* key;
  const char* text;
}} citations[] = {{
{entries}
}};
}}  // namespace
"""
    if not output.exists() or output.read_text(encoding="utf-8") != header:
        output.write_text(header, encoding="utf-8")


if __name__ == "__main__":
    generate_header(Path(sys.argv[1]), Path(sys.argv[2]))
