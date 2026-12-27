# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for fixture-aware CI test splitting."""

from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import pytest

from .ci_split import (
    _assignment_digest,
    _load_durations,
    _split_items,
    pytest_cmdline_main,
)

pytest_plugins = ("pytester",)


@dataclass(frozen=True)
class FakeConfig:
    ci_splits: int | None
    ci_group: int | None

    def getoption(self, name: str) -> int | None:
        return {
            "ci_splits": self.ci_splits,
            "ci_group": self.ci_group,
        }[name]


class TestCommandLineValidation:
    def test_split_options_can_both_be_omitted(self) -> None:
        assert pytest_cmdline_main(FakeConfig(None, None)) is None

    @pytest.mark.parametrize(
        ("splits", "group"),
        [
            (1, None),
            (None, 1),
        ],
    )
    def test_split_options_must_be_used_together(
        self, splits: int | None, group: int | None
    ) -> None:
        with pytest.raises(pytest.UsageError, match="must be used together"):
            pytest_cmdline_main(FakeConfig(splits, group))

    def test_split_count_must_be_positive(self) -> None:
        with pytest.raises(pytest.UsageError, match="must be at least 1"):
            pytest_cmdline_main(FakeConfig(0, 1))

    @pytest.mark.parametrize("group", [0, 3])
    def test_group_must_be_within_split_count(self, group: int) -> None:
        with pytest.raises(pytest.UsageError, match="must be between 1"):
            pytest_cmdline_main(FakeConfig(2, group))

    @pytest.mark.parametrize("group", [1, 2])
    def test_valid_boundary_groups_are_accepted(self, group: int) -> None:
        assert pytest_cmdline_main(FakeConfig(2, group)) is None


class TestDurationLoading:
    def test_valid_duration_cache_is_loaded(self, tmp_path: Path) -> None:
        path = tmp_path / "durations.json"
        path.write_text(
            '{"tests/test_a.py::test_one": 1.25, "tests/test_b.py::test_two": 2}',
            encoding="utf-8",
        )

        assert _load_durations(path) == {
            "tests/test_a.py::test_one": 1.25,
            "tests/test_b.py::test_two": 2.0,
        }

    def test_missing_duration_cache_is_empty(self, tmp_path: Path) -> None:
        assert _load_durations(tmp_path / "missing.json") == {}

    def test_malformed_legacy_duration_list_is_usage_error(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "durations.json"
        path.write_text('[["valid", 1.0], ["broken"]]', encoding="utf-8")

        with pytest.raises(pytest.UsageError, match="invalid legacy list"):
            _load_durations(path)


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
    groups = _split_items(items, {}, splits=3)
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
        assert _assignment_digest(forward) == _assignment_digest(reverse)
        assert _assignment_digest(forward) != _assignment_digest(groups)
    with pytest.raises(pytest.UsageError, match="duplicate CI test node ID"):
        _split_items(items * 2, durations, splits=2)
