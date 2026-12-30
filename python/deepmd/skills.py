# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read workflow guides and copy runnable examples from this installation."""

import argparse
import shutil
import sys
from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)


def _resource_directory(name: str) -> Path:
    """Locate a resource tree in the installed package or source checkout."""
    package = Path(__file__).resolve().parent
    bundled = package / f"_{name}"
    if bundled.is_dir():
        return bundled.resolve()
    checkout = package.parents[1]
    if (checkout / "pyproject.toml").is_file() and (checkout / name).is_dir():
        return (checkout / name).resolve()
    raise ValueError(f"Bundled {name} are missing. Please reinstall the package.")


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the offline skills commands on the application parser."""
    parser = subparsers.add_parser(
        "skills", help="Read workflow guides and copy examples offline."
    )
    parser.set_defaults(handler=_run)
    actions = parser.add_subparsers(dest="skills_action", required=True)
    actions.add_parser("list", help="List available workflow guides.")
    read = actions.add_parser(
        "read", help="Read a skill or one of its reference files."
    )
    read.add_argument("name", help="Skill name from 'dp skills list'.")
    read.add_argument(
        "path",
        nargs="?",
        default="SKILL.md",
        help="Relative reference path. Defaults to %(default)s.",
    )
    example = actions.add_parser(
        "example", help="Copy a runnable example into a new local directory."
    )
    example.add_argument(
        "name",
        choices=("water",),
        help="Example to copy. The destination ./water must not exist.",
    )


def read_skill(name: str, path: str = "SKILL.md") -> str:
    """Read a public text resource without executing it or following escaping paths."""
    root = _resource_directory("skills")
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


def list_skills() -> Iterator[tuple[str, str]]:
    """List the guides bundled with this installation in name order."""
    import yaml

    root = _resource_directory("skills")
    for path in sorted(root.glob("*/SKILL.md")):
        name = path.parent.name
        text = read_skill(name)
        front_matter = text.split("---", 2)
        if len(front_matter) != 3:
            raise ValueError(f"Missing metadata for guide {name}.")
        metadata = yaml.safe_load(front_matter[1])
        yield name, metadata["description"]


def _copy_example(name: str) -> str:
    """Copy the water workflow, excluding local outputs in a source checkout."""
    source = _resource_directory("examples")
    destination = Path(name)
    if source.name == "_examples":
        shutil.copytree(source, destination)
    else:
        # Editable installs share the source distribution's selection.
        if sys.version_info >= (3, 11):
            import tomllib
        else:
            import tomli as tomllib

        with (source.parent / "pyproject.toml").open("rb") as stream:
            build = tomllib.load(stream)["tool"]["scikit-build"]
        destination.mkdir()
        for entry in build["sdist"]["include"]:
            if entry.startswith("/examples/"):
                relative = entry.removeprefix("/examples/")
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / relative, target)
    return f"See {destination}/quickstart/README.md for instructions.\n"


def _run(args: argparse.Namespace) -> None:
    try:
        if args.skills_action == "list":
            content = "".join(f"{name}  {summary}\n" for name, summary in list_skills())
        elif args.skills_action == "read":
            content = read_skill(args.name, args.path)
        else:
            content = _copy_example(args.name)
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"dp skills: {exc}\n")
        raise SystemExit(2) from exc
    sys.stdout.write(content)


def workflow_help(name: str) -> str:
    """Point help readers to an available, version-matched workflow guide."""
    try:
        available = _resource_directory("skills").joinpath(name, "SKILL.md").is_file()
    except (ValueError, OSError):
        return ""
    if not available:
        return ""
    return f"Read the workflow guide with 'dp skills read {name}'."
