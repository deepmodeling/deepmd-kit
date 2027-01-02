# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read workflow guides and copy runnable examples from this installation."""

import argparse
import sys
from pathlib import (
    Path,
)

from deepmd.files import (
    resources,
)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the offline skills commands on the application parser."""
    parser = subparsers.add_parser(
        "skills",
        help="Read workflow guides and copy examples offline.",
        epilog="Run 'dp skills list' or 'dp skills read deepmd-train'.",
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


def _run(args: argparse.Namespace) -> None:
    try:
        if args.skills_action == "list":
            content = "".join(
                f"dp skills read {name}  # {summary}\n"
                for name, summary in resources.list_skills()
            )
        elif args.skills_action == "read":
            content = resources.read_skill(args.name, args.path)
        else:
            directory = resources.copy_example(args.name, Path.cwd())
            content = f"See {directory}/quickstart/README.md for instructions.\n"
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"dp skills: {exc}\n")
        raise SystemExit(2) from exc
    sys.stdout.write(content)
