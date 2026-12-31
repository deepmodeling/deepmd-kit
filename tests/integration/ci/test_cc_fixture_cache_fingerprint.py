# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distinguish model generator inputs from independent client tests."""

from pathlib import (
    Path,
)

from tools.ci.fixture_key import (
    source_key,
)


def test_generator_dependencies(tmp_path: Path) -> None:
    sources = (
        "pyproject.toml",
        "CMakeLists.txt",
        "tools/ci/wheel.sh",
        "tests/CMakeLists.txt",
        "tests/cases/deployment/generators/gen_dpa4.py",
        "src/python/deepmd/export/serialization.py",
        "src/cpp/include/deepmd/neighbor_list.h",
        "src/cpp/ops/core/tabulation/cpu/tabulate.cc",
    )
    for entry in (*sources, "cmake", "tools/build", "tools/build_backend"):
        path = tmp_path / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    key = source_key(tmp_path)
    for entry in sources:
        (tmp_path / entry).write_text("changed")
        updated = source_key(tmp_path)
        assert key != updated
        key = updated
    for client in (
        "tests/cpp/lib/tabulation/test_tabulate_se_a.cc",
        "tools/ci/ci_split.py",
        "tools/ci/check_reports.py",
    ):
        test = tmp_path / client
        test.parent.mkdir(parents=True, exist_ok=True)
        test.write_text("test")
        assert source_key(tmp_path) == key
