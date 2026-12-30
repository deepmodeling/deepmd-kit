# SPDX-License-Identifier: LGPL-3.0-or-later
from importlib import (
    import_module,
)

from deepmd.dpmodel import descriptor as dp

_MODULES = {
    dp.BaseDescriptor: "base_descriptor",
    dp.DescrptDPA1: "dpa1",
    dp.DescrptDPA2: "dpa2",
    dp.DescrptDPA3: "dpa3",
    dp.DescrptDPA4: "dpa4",
    dp.DescrptDPA4C: "dpa4c",
    dp.DescrptHybrid: "hybrid",
    dp.DescrptSeA: "se_e2_a",
    dp.DescrptSeAttenV2: "se_atten_v2",
    dp.DescrptSeR: "se_r",
    dp.DescrptSeT: "se_t",
    dp.DescrptSeTTebd: "se_t_tebd",
    dp.DescrptUniMol: "unimol",
}
__all__ = [definition.__name__ for definition in _MODULES]


def __getattr__(name: str) -> type:
    """Load the PyTorch implementation on first access."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _MODULES[getattr(dp, name)]
    item = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = item
    return item
