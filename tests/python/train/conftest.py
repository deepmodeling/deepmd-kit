# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small isolated training runs."""

import sys
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
)

import pytest


@pytest.fixture
def training_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from ...cases.training.restart import (
        _config,
        _write_directory,
    )

    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    return _config(data, mode="directory", multitask=False)


@pytest.fixture
def tensorboard_writer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    writer = Mock()
    monkeypatch.setitem(
        sys.modules,
        "torch.utils.tensorboard",
        SimpleNamespace(SummaryWriter=lambda **kwargs: writer),
    )
    return writer
