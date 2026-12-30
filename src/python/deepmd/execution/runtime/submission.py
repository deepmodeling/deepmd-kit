# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native CUDA graph callbacks and the lifetime of their resources."""

from __future__ import (
    annotations,
)

from contextvars import (
    ContextVar,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.execution.runtime import (
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


# Direct calls, warmup and capture enter Python. Replay runs on the device.
# The context belongs to the submitting thread and holds no model between calls.
class GraphSubmission:
    """Keep native resources alive until the enclosing capture has ended."""

    __slots__ = ("_pending", "_token", "submit")

    _current: ContextVar[GraphSubmission] = ContextVar("graph_submission")

    def __init__(self, submit: Callable[[bool], None]) -> None:
        self.submit = submit
        self._pending: list[Callable[[], None]] | None = None

    def __enter__(self) -> None:
        self._token = self._current.set(self)

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self._current.reset(self._token)
        if self._pending is not None:
            for release in self._pending:
                release()

    @classmethod
    def defer_release(cls, release: Callable[[], None]) -> bool:
        """Postpone CUDA cleanup if Python collects a session inside a callback."""
        active = cls._current.get(None)
        if active is None:
            return False
        if active._pending is None:
            active._pending = []
        active._pending.append(release)
        return True


@cache
def graph_session_type() -> Any:
    """Bind the native session's submission callback on first use."""

    @torch.library.impl("deepmd::_graph_submit", "CUDA")
    def submit(n_local: torch.Tensor, checkpoint: bool) -> None:
        GraphSubmission._current.get().submit(checkpoint)

    return torch.classes.deepmd.GraphSession
