# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build the reference from the installed commands, input schema and SDK headers."""

from __future__ import (
    annotations,
)

import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import (
    UTC,
    datetime,
)
from functools import (
    cache,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import deepmd
from deepmd.cli.doc import (
    gen_preset_doc,
)

if TYPE_CHECKING:
    from docutils.nodes import (
        document,
    )
    from sphinx.application import (
        Sphinx,
    )

ROOT = Path(__file__).resolve().parents[2]
project = "DeePMD-kit"
author = "DeepModeling"
copyright = f"2017-{datetime.now(tz=UTC).year}, {author}"

extensions = [
    "deepmodeling_sphinx",
    "myst_parser",
    "sphinx_design",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.linkcode",
    "sphinxarg.ext",
    "dargs.sphinx",
    "sphinxcontrib.bibtex",
    "sphinx.ext.autodoc",
    "breathe",
]
exclude_patterns = ["_build"]
smartquotes = False
myst_heading_anchors = 4
myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_fence_as_directive = ["math"]
bibtex_bibfiles = [str(ROOT / "CITATIONS.bib")]
bibtex_default_style = "unsrt"

rst_epilog = f".. |MODEL_PRESETS| replace:: {gen_preset_doc()}"
autodoc_member_order = "bysource"

c_id_attributes = ["DP_API"]
breathe_projects_source = {
    "deepmd": (str(ROOT / "src/cpp/include/deepmd"), ["c_api.h", "deepmd.hpp"])
}
breathe_default_project = "deepmd"
breathe_domain_by_file_pattern = {"*c_api.h": "c"}
breathe_doxygen_config_options = {
    "STRIP_FROM_PATH": str(ROOT / "src/cpp/include"),
    "TYPEDEF_HIDES_STRUCT": "YES",
    "EXTRACT_ALL": "YES",
}

html_theme = "sphinx_book_theme"
html_static_path = [str(ROOT / "doc/_static")]
html_theme_options = {
    "logo": {
        "image_light": "_static/logo.svg",
        "image_dark": "_static/logo-dark.svg",
    }
}


@cache
def _revision() -> str | None:
    """Pin source links to the build revision when a checkout is available."""
    commit = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")
    if commit is None:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).parent,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
    return commit if re.fullmatch("[0-9a-fA-F]{40,64}", commit) else None


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """Link the defining object, including re-exports and inherited methods."""
    if domain != "py" or not info.get("module") or not info.get("fullname"):
        return None
    obj = sys.modules.get(info["module"])
    for name in info["fullname"].split("."):
        obj = inspect.getattr_static(obj, name, None)
    if isinstance(obj, property):
        obj = obj.fget
    if not (inspect.isfunction(obj) or inspect.isclass(obj)):
        return None

    obj = inspect.unwrap(obj)
    package = Path(deepmd.__file__).parent
    source = Path(inspect.getfile(obj))
    revision = _revision()
    if revision is None or not source.is_relative_to(package):
        return None
    lines, start = inspect.getsourcelines(obj)
    path = source.relative_to(package).as_posix()
    return (
        f"https://github.com/deepmodeling/deepmd-kit/blob/{revision}/src/python/deepmd/"
        f"{path}#L{start}-L{start + len(lines) - 1}"
    )


def setup(app: Sphinx) -> None:
    """Collect the reference and complete operating guides in the build tree."""
    root = ROOT
    sys.path.insert(0, str(root))
    from tools.build.resources import (
        check_commands,
        relative_links,
        select,
    )

    sys.path.pop(0)
    files = select(root)
    installed = set(files.values())
    for name in ("README.md", "AGENTS.md"):
        check_commands((root / name).read_text(encoding="utf-8"), name, installed)

    def check_help(app: Sphinx, doctree: document) -> None:
        if app.env.docname == "cli":
            check_commands(doctree.astext(), app.env.docname, installed)

    app.connect("doctree-read", check_help)
    app.doctreedir.mkdir(parents=True, exist_ok=True)
    work = tempfile.TemporaryDirectory(prefix="manual-", dir=app.doctreedir)
    app.connect("build-finished", lambda app, error: work.cleanup())
    stage = Path(work.name)
    pages = stage / "doc"
    shutil.copytree(
        root / "doc",
        pages,
        ignore=shutil.ignore_patterns("_build", "sphinx", "__pycache__"),
    )
    for item in ("CITATIONS.bib", "CONTRIBUTING.md", "src", "examples"):
        (stage / item).symlink_to(root / item)

    # Keep the source hierarchy so relative links and downloads resolve.
    for source in files:
        if source.parts[0] != "skills":
            continue
        target = pages / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / source, target)
        if source.name == "SKILL.md":
            with target.open("a", encoding="utf-8") as stream:
                stream.write(
                    "\n```{toctree}\n:glob:\n:maxdepth: 1\n\nreferences/*\n```\n"
                )

    # The example navigation selects READMEs, each with its own linked assets.
    examples = root / "examples"
    for source in sorted(examples.rglob("README.md")):
        relative = source.relative_to(root)
        target = pages / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        text = source.read_text(encoding="utf-8")
        if relative == Path("examples/quickstart/README.md"):
            text = "(water-example)=\n\n" + text
        if relative in files:
            note = "Available offline with `dp skills example water`."
        else:
            check_commands(text, str(relative), installed)
            note = "Run this example from a matching source checkout."
        target.write_text(text + f"\n{note}\n", encoding="utf-8")
        for link in relative_links(text):
            asset = (source.parent / link).resolve()
            if asset.suffix != ".md":
                output = pages / asset.relative_to(root)
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(asset, output)

    app.srcdir = pages
