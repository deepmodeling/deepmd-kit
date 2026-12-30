# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the public workflow guides shipped with this version of DeePMD-kit."""

import argparse
import sys
from pathlib import (
    Path,
)
from typing import (
    NoReturn,
)


def skill_root() -> Path:
    """Locate installed resources or the adjacent development checkout."""
    package = Path(__file__).resolve().parent
    bundled = package / "_skills"
    if bundled.is_dir():
        return bundled
    checkout = package.parent
    if (checkout / "pyproject.toml").is_file() and (checkout / "skills").is_dir():
        return checkout / "skills"
    raise ValueError("Bundled skills are missing; reinstall the package.")


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the offline skills commands on the application parser."""
    parser = subparsers.add_parser(
        "skills", help="Read bundled workflow guides offline."
    )
    actions = parser.add_subparsers(dest="skills_action", required=True)
    listing = actions.add_parser("list", help="List available workflow guides.")
    listing.set_defaults(handler=_list)
    read = actions.add_parser(
        "read", help="Read a skill or one of its reference files."
    )
    read.set_defaults(handler=_read)
    read.add_argument("name", help="Skill name from 'dp skills list'.")
    read.add_argument(
        "path", nargs="?", default="SKILL.md", help="Relative reference path."
    )


def read_skill(name: str, path: str = "SKILL.md") -> str:
    """Read a public text resource without executing it or following escaping paths."""
    root = skill_root().resolve()
    if not name or name in (".", "..") or any(c in name for c in "/\\\0"):
        raise ValueError("invalid skill name")
    parts = path.split("/")
    if (
        not path
        or any(c in path for c in "\\\0:")
        or any(p in ("", ".", "..") for p in parts)
    ):
        raise ValueError("reference path must stay within the skill")
    skill = (root / name).resolve()
    if skill.parent != root or not (skill / "SKILL.md").is_file():
        raise ValueError(f"unknown skill: {name}")
    target = skill.joinpath(*parts).resolve()
    if not target.is_relative_to(skill) or not target.is_file():
        raise ValueError(f"unknown skill reference: {path}")
    try:
        return target.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("skill reference is not UTF-8 text") from exc


def list_skills() -> list[str]:
    """List the guides bundled with this installation in name order."""
    root = skill_root().resolve()
    return [
        path.parent.name
        for path in sorted(root.glob("*/SKILL.md"))
        if path.parent.resolve().parent == root
    ]


def _error(exc: ValueError | OSError) -> NoReturn:
    sys.stderr.write(f"dp skills: {exc}\n")
    raise SystemExit(2) from exc


def _list(_: argparse.Namespace) -> None:
    try:
        names = list_skills()
    except (ValueError, OSError) as exc:
        _error(exc)
    sys.stdout.writelines(f"{name}\n" for name in names)


def _read(args: argparse.Namespace) -> None:
    try:
        content = read_skill(args.name, args.path)
    except (ValueError, OSError) as exc:
        _error(exc)
    sys.stdout.write(content)


def workflow_help(name: str) -> str:
    """Point help readers to an available, version-matched workflow guide."""
    try:
        available = skill_root().joinpath(name, "SKILL.md").is_file()
    except (ValueError, OSError):
        return ""
    if not available:
        return ""
    return f"Workflow guide (read first): dp skills read {name}"
