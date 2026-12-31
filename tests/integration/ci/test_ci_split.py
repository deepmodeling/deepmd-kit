# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for fixture-aware CI test splitting."""

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

from tools.ci.ci_split import (
    _merge,
    _split_items,
)

from ...cases.paths import (
    REPO_ROOT,
)

pytest_plugins = ("pytester",)


def test_fixture_sharing_and_independent_functions(pytester: pytest.Pytester) -> None:
    items = pytester.getitems(
        """
        import pytest

        @pytest.fixture(scope="module")
        def model() -> object:
            return object()

        @pytest.fixture
        def inputs(model: object) -> object:
            return model

        class TestModel:
            def test_first(self, model: object) -> None: ...
            def test_second(self) -> None: ...

        def test_shared(inputs: object) -> None: ...

        @pytest.mark.parametrize("value", [1, 2], ids=["left::one", "right::two"])
        def test_independent(value: int) -> None: ...

        def test_other() -> None: ...
        """
    )
    # Each independent unit can occupy one runner, even with a larger budget.
    groups = _split_items(items, {}, splits=len(items))
    assert [group.items for group in groups] == [items[:3], items[3:5], items[5:]]
    assert [group.unit_count for group in groups] == [1, 1, 1]


def test_lpt_respects_durations_and_collection_order(pytester: pytest.Pytester) -> None:
    items = pytester.getitems(
        """
        def test_first() -> None: ...
        def test_second() -> None: ...
        def test_third() -> None: ...
        def test_fourth() -> None: ...
        """
    )
    durations = {item.nodeid: 9.0 - i for i, item in enumerate(items)}
    groups = _split_items(items, durations, splits=2)
    assert [group.estimated_duration for group in groups] == [15.0, 15.0]
    assert [group.items for group in groups] == [[items[0], items[3]], items[1:3]]

    for cache in ({}, dict.fromkeys(durations, 0.0)):
        forward = _split_items(items, cache, splits=2)
        reverse = _split_items(items[::-1], cache, splits=2)
        assert [len(group.items) for group in forward] == [2, 2]
        assert [group.items for group in forward] == [
            group.items[::-1] for group in reverse
        ]
    with pytest.raises(pytest.UsageError, match="duplicate CI test node ID"):
        _split_items(items * 2, durations, splits=2)


def test_partition_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the collected union, skipped cases and exit status through pytest."""
    script = REPO_ROOT / "tools/ci/ci_split.py"
    suite = tmp_path / "test_sample.py"
    suite.write_text(
        "import pytest\n"
        "def test_one(): pass\n"
        "def test_two(): pass\n"
        "def test_zero(): pytest.skip('no device')\n"
    )

    def invoke(mode: str, number: int, *args: str) -> int:
        return subprocess.run(
            [
                sys.executable,
                script,
                mode,
                tmp_path,
                str(number),
                "--rootdir",
                tmp_path,
                "-q",
                suite,
                *args,
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
            check=False,
        ).returncode

    assert invoke("collect", 2) == 0
    with monkeypatch.context() as other:
        other.setenv("CI_WHEEL_ID", "other-wheel")
        assert invoke("run", 1) == pytest.ExitCode.USAGE_ERROR
    broken = tmp_path / "test_broken.py"
    broken.write_text(
        "import pytest\npytest.skip('unavailable', allow_module_level=True)\n"
    )
    assert invoke("run", 1, str(broken)) == pytest.ExitCode.USAGE_ERROR
    assert invoke("run", 1) == 0
    with pytest.raises(ValueError, match="missing"):
        _merge(tmp_path)
    assert invoke("run", 2) == 0
    _merge(tmp_path)
    with monkeypatch.context() as other:
        other.setenv("GITHUB_SHA", "other-commit")
        with pytest.raises(ValueError, match="another commit"):
            _merge(tmp_path)
    timings = json.loads((tmp_path / "durations.json").read_text())
    assert set(timings) == {
        f"test_sample.py::test_{name}" for name in ("one", "two", "zero")
    }
    first = tmp_path / "shard-1.json"
    skipped = {
        name: reason
        for report in tmp_path.glob("shard-*.json")
        for name, reason in json.loads(report.read_text())["skipped"].items()
    }
    assert "no device" in skipped["test_sample.py::test_zero"]
    second = tmp_path / "shard-2.json"
    original = second.read_bytes()
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="incomplete"):
        _merge(tmp_path)
    second.write_bytes(original)

    # Neither an empty selection nor a partially imported suite defines a plan.
    assert invoke("collect", 2, "-k", "absent") == pytest.ExitCode.USAGE_ERROR
    with pytest.raises(FileNotFoundError, match=r"plan\.json"):
        _merge(tmp_path)
    assert invoke("collect", 2) == 0
    broken.write_text("raise ImportError('missing dependency')\n")
    assert invoke("collect", 2, str(broken)) == pytest.ExitCode.INTERRUPTED
    with pytest.raises(FileNotFoundError, match=r"plan\.json"):
        _merge(tmp_path)
    assert json.loads((tmp_path / "durations.json").read_text()) == timings

    # The same IDs and assignments still require fresh execution after collection.
    assert invoke("collect", 2) == 0
    with pytest.raises(ValueError, match="different plan"):
        _merge(tmp_path)
    suite.write_text("import pytest\ndef test_one(): pytest.skip('no device')\n")
    assert invoke("run", 1) == pytest.ExitCode.USAGE_ERROR
    assert invoke("collect", 1) == 0
    second.unlink()
    assert invoke("run", 1) == pytest.ExitCode.NO_TESTS_COLLECTED
    with pytest.raises(ValueError, match="failed with status 5"):
        _merge(tmp_path)
    report = json.loads(first.read_text())
    report["exitstatus"] = pytest.ExitCode.OK
    first.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="no passes"):
        _merge(tmp_path)
    suite.write_text("def test_one(): assert False\n")
    assert invoke("run", 1) == pytest.ExitCode.TESTS_FAILED
