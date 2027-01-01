# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolate logging and process rank settings."""

import logging
from collections.abc import (
    Iterator,
)

import pytest


@pytest.fixture
def isolated_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Restore package handlers, propagation and cached child log levels."""
    logger = logging.getLogger("deepmd")
    level = logger.level
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    try:
        yield
    finally:
        logger.setLevel(level)
        for handler in logger.handlers:
            handler.close()
