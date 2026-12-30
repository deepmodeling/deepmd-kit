# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import pytest

from deepmd.dpmodel.fitting import (
    BaseFitting,
)


class MinimalFitting(BaseFitting):
    """A fitting that inherits the default exclusion policy."""

    def output_def(self) -> Any:
        raise NotImplementedError

    def call(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def get_type_map(self) -> list[str]:
        return []

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        raise NotImplementedError

    def serialize(self) -> dict:
        return {}

    @classmethod
    def deserialize(cls, data: dict) -> "MinimalFitting":
        return cls()


def test_reinit_exclude_default_noop_on_empty() -> None:
    MinimalFitting().reinit_exclude([])


def test_reinit_exclude_default_raises_on_nonempty() -> None:
    with pytest.raises(NotImplementedError):
        MinimalFitting().reinit_exclude([0])
