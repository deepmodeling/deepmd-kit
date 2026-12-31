# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native CUDA graph callbacks and the lifetime of their resources."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
)
from contextvars import (
    ContextVar,
)
from threading import (
    Lock,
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
            with ExitStack() as cleanup:
                for release in reversed(self._pending):
                    cleanup.callback(release)
                self._pending = None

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


_registration = Lock()
_graph_session: Any = None


def _submit(n_local: torch.Tensor, checkpoint: bool) -> None:
    GraphSubmission._current.get().submit(checkpoint)


def graph_session_type() -> Any:
    """Bind the process-wide CUDA callback once across concurrent sessions."""
    global _graph_session
    if _graph_session is None:
        with _registration:
            if _graph_session is None:
                session = torch.classes.deepmd.GraphSession
                torch.library.impl("deepmd::_graph_submit", "CUDA")(_submit)
                _graph_session = session
    return _graph_session
