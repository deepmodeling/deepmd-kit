# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select validation for the tested Git trees, defaulting to full coverage."""

import argparse
import subprocess
import sys


def docs_only(base: str, head: str) -> bool:
    """Restrict the exception to regular documentation and image files."""
    if not base:
        return False
    try:
        subprocess.run(["git", "merge-base", "--is-ancestor", base, head], check=True)
        diff = subprocess.check_output(
            ["git", "diff", "--raw", "-z", "--no-renames", base, head, "--"]
        )
    except subprocess.CalledProcessError:
        return False
    if not diff.endswith(b"\0"):
        return False
    entries = diff[:-1].split(b"\0")
    if len(entries) % 2:
        return False
    for header, path in zip(entries[::2], entries[1::2], strict=True):
        old, new, _, _, status = header.split()
        if (
            old not in (b":000000", b":100644")
            or new not in (b"000000", b"100644")
            or status not in (b"A", b"D", b"M")
            or not path.startswith(b"doc/")
            or not path.endswith(
                (b".md", b".rst", b".png", b".jpg", b".jpeg", b".svg", b".webp")
            )
        ):
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Comparison commit or an empty string for full CI")
    parser.add_argument("head", nargs="?", default="HEAD")
    args = parser.parse_args()
    sys.stdout.write(f"full={str(not docs_only(args.base, args.head)).lower()}\n")
