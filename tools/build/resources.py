# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select the offline guides and water workflow for every installation."""

from __future__ import (
    annotations,
)

import json
import re
import shutil
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import yaml

_WATER = {
    "quickstart": (
        "README.md",
        "check_predictions.py",
        "dpa4.5.json",
        "dpa4.5_explicit.json",
        "dpa4c.json",
        "dpa4c_explicit.json",
    ),
    "datasets/water/tiny": (
        "type.raw",
        "type_map.raw",
        "set.000/coord.npy",
        "set.000/box.npy",
        "set.000/energy.npy",
        "set.000/force.npy",
    ),
    "deployment/native": (
        "README.md",
        "CMakeLists.txt",
        "water.h",
        "infer_water.c",
        "infer_water_hpp.cpp",
        "infer_water_nlist.cpp",
    ),
    "deployment/lammps": ("in.lammps", "water.lmp", "check_water.py"),
    "deployment/ipi": ("README.md", "input.xml", "water.json", "conf.xyz"),
}


def select(root: Path) -> dict[Path, Path]:
    """Map source paths relative to the checkout to their installed paths."""
    root = root.resolve()
    files = {Path("CITATIONS.bib"): Path("deepmd/CITATIONS.bib")}
    for directory, names in _WATER.items():
        for name in names:
            relative = Path(directory) / name
            files[Path("examples") / relative] = Path("deepmd/_examples") / relative

    skills = root / "skills"
    for directory in sorted(skills.iterdir()):
        if not directory.is_dir():
            continue
        pages = [directory / "SKILL.md", *sorted(directory.glob("references/*.md"))]
        for page in pages:
            files[page.relative_to(root)] = Path("deepmd/_skills") / page.relative_to(
                skills
            )

    destinations = set()
    for source, target in files.items():
        path = root / source
        if not path.is_file() or path.resolve() != root / source:
            raise ValueError(f"Expected a regular resource file at {path}")
        key = target.as_posix().casefold()
        if key in destinations:
            raise ValueError(f"Conflicting resource destination {target}")
        destinations.add(key)
        if source.parts[0] == "skills":
            _check_references(path, root, files)
    return files


def _check_references(page: Path, root: Path, files: dict[Path, Path]) -> None:
    """Reject links to guide pages that would be absent after installation."""
    for link in re.findall(
        r"\]\(([^:#?\s)]+\.md)(?:#[^)]*)?\)", page.read_text(encoding="utf-8")
    ):
        target = (page.parent / link).resolve()
        if not target.is_relative_to(root) or target.relative_to(root) not in files:
            raise ValueError(f"Unbundled guide page {link!r} referenced by {page}")


def _description(page: Path) -> str:
    header = page.read_text(encoding="utf-8").split("---", 2)
    if len(header) != 3 or header[0]:
        raise ValueError(f"Missing YAML header in {page}")
    metadata = yaml.safe_load(header[1])
    if not isinstance(metadata, dict) or metadata.get("name") != page.parent.name:
        raise ValueError(f"Expected name {page.parent.name!r} in {page}")
    description = metadata.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"Missing skill description in {page}")
    return description


def stage(root: Path, destination: Path) -> None:
    """Materialize a self-contained resource tree with a runtime index."""
    guides: dict[str, Any] = {}
    water = []
    for source, target in select(root).items():
        path = destination / target
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / source, path)
        if source.parts[0] == "examples":
            water.append(source.relative_to("examples").as_posix())
        elif source.parts[0] == "skills":
            name = source.parts[1]
            if source.parts[2] == "SKILL.md":
                guides[name] = {"description": _description(path), "files": []}
            guides[name]["files"].append(
                source.relative_to(Path("skills") / name).as_posix()
            )
    index = {"guides": guides, "examples": {"water": water}}
    (destination / "deepmd/_skills/index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
