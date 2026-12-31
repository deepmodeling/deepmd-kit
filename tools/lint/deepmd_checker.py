# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check explicit precision and placement at array construction sites."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    ClassVar,
)

from astroid.nodes import (
    Attribute,
    Name,
)
from pylint.checkers import (
    BaseChecker,
)

if TYPE_CHECKING:
    from astroid.nodes import (
        Call,
    )
    from pylint.lint import (
        PyLinter,
    )


class DPChecker(BaseChecker):
    name = "deepmd-checker"
    msgs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "E8001": (
            "Specify device explicitly.",
            "no-explicit-device",
            "PyTorch and Array API constructors can allocate on the wrong device.",
        ),
        "E8002": (
            "Specify dtype explicitly.",
            "no-explicit-dtype",
            "The default precision can differ across array libraries.",
        ),
    }

    def visit_call(self, node: Call) -> None:
        func = node.func
        if not isinstance(func, Attribute) or not isinstance(func.expr, Name):
            return
        namespace = func.expr.name
        if namespace not in {"np", "torch", "xp"} or func.attrname not in {
            "arange",
            "empty",
            "eye",
            "full",
            "linspace",
            "ones",
            "rand",
            "randn",
            "range",
            "tensor",
            "zeros",
        }:
            return

        keywords = {kw.arg for kw in node.keywords}
        if namespace != "np" and "device" not in keywords:
            self.add_message("no-explicit-device", node=node)
        if "dtype" not in keywords:
            self.add_message("no-explicit-dtype", node=node)


def register(linter: PyLinter) -> None:
    linter.register_checker(DPChecker(linter))
