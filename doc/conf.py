# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build the reference from the installed commands, input schema and SDK headers."""

from __future__ import (
    annotations,
)

import inspect
import os
import re
import subprocess
import sys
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

import deepmd
from deepmd.config.input import (
    gen_preset_doc,
)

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
bibtex_bibfiles = ["../CITATIONS.bib"]
bibtex_default_style = "unsrt"

rst_epilog = f".. |MODEL_PRESETS| replace:: {gen_preset_doc()}"
autodoc_member_order = "bysource"

breathe_projects_source = {"deepmd": ("../src/cpp/include", ["deepmd"])}
breathe_default_project = "deepmd"
breathe_domain_by_file_pattern = {"*c_api.h": "c", "*canonical_graph.h": "c"}
breathe_doxygen_config_options = {
    "STRIP_FROM_PATH": str(Path(__file__).resolve().parents[1] / "src/cpp/include"),
    # Device shims define identical macros for mutually exclusive runtimes.
    "EXCLUDE_PATTERNS": "*/gpu_cuda.h */gpu_rocm.h",
    "TYPEDEF_HIDES_STRUCT": "YES",
    "EXTRACT_ALL": "YES",
    "PREDEFINED": "DEEPMD_USE_CUDA=1 DEEPMD_TORCH_HAS_CUDA",
}

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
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
