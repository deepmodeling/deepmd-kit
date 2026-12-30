# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting import BaseFitting as BaseFittingDP
from deepmd.model import (
    fitting,
)


class BaseFitting(BaseFittingDP, registry=BaseFittingDP):
    """Construct a PyTorch fitting from a registered portable type."""

    @classmethod
    def _implementation(cls, definition: type) -> type | None:
        if definition not in fitting._MODULES:
            return None
        return getattr(fitting, definition.__name__)
