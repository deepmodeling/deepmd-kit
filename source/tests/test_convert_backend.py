# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    ClassVar,
)

import pytest

from deepmd.backend.backend import (
    Backend,
)
from deepmd.backend.dpmodel import (
    DPModelBackend,
)
from deepmd.entrypoints.convert_backend import (
    convert_backend,
)


@pytest.mark.parametrize(
    "lower_input_kind", [None, "nlist", "graph", "dpa_canonical", "edge_vec"]
)
def test_convert_backend_selects_lower_kind(
    monkeypatch: pytest.MonkeyPatch, lower_input_kind: str | None
) -> None:
    """An unannotated source delegates lower selection to the target."""
    source = {} if lower_input_kind is None else {"lower_input_kind": lower_input_kind}
    calls = []

    class InputBackend(DPModelBackend):
        suffixes: ClassVar[list[str]] = [".input"]

        @staticmethod
        def serialize_hook(path: str) -> dict[str, str]:
            return source.copy()

    class OutputBackend(DPModelBackend):
        suffixes: ClassVar[list[str]] = [".output"]

        @staticmethod
        def deserialize_hook(
            path: str,
            data: dict[str, str],
            *,
            lower_kind: str,
            do_atomic_virial: bool,
        ) -> None:
            calls.append((path, data, lower_kind, do_atomic_virial))

    backends = {"input": InputBackend, "output": OutputBackend}
    monkeypatch.setattr(Backend, "get_backends", lambda: backends)
    convert_backend(INPUT="model.input", OUTPUT="model.output")
    assert calls == [("model.output", source, lower_input_kind or "auto", False)]


@pytest.mark.parametrize(
    ("lower_input_kind", "preserves"),
    [
        (None, False),
        ("auto", False),
        ("nlist", False),
        ("graph", False),
        ("graph", True),
    ],
)
def test_convert_backend_plain_output(
    monkeypatch: pytest.MonkeyPatch,
    lower_input_kind: str | None,
    preserves: bool,
) -> None:
    """A plain output hook can store a graph only if it preserves the schema."""
    source = {} if lower_input_kind is None else {"lower_input_kind": lower_input_kind}
    calls = []

    class InputBackend(DPModelBackend):
        suffixes: ClassVar[list[str]] = [".input"]

        @staticmethod
        def serialize_hook(path: str) -> dict[str, str]:
            return source.copy()

    class OutputBackend(DPModelBackend):
        suffixes: ClassVar[list[str]] = [".output"]

        name = "output"
        preserves_lower_input_kind = preserves

        @staticmethod
        def deserialize_hook(path: str, data: dict[str, str]) -> None:
            calls.append((path, data))

    backends = {"input": InputBackend, "output": OutputBackend}
    monkeypatch.setattr(Backend, "get_backends", lambda: backends)
    if lower_input_kind == "graph" and not preserves:
        with pytest.raises(
            ValueError, match="Cannot preserve lower_input_kind 'graph'"
        ):
            convert_backend(INPUT="model.input", OUTPUT="model.output")
        assert not calls
    else:
        convert_backend(INPUT="model.input", OUTPUT="model.output")
        assert calls == [("model.output", source)]
