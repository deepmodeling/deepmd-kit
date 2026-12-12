# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from deepmd.infer import (
    DeepEval,
    DeepPot,
)


@pytest.mark.parametrize(
    ("package", "backend", "suffix"),
    [
        ("numpy", "dpmodel", ".dp"),
        ("torch", "pt", ".pth"),
        ("flax", "jax", ".savedmodel"),
        ("paddle", "pd", ".pd"),
        ("tensorflow", "tf2", ".savedmodeltf"),
    ],
)
def test_reject_external_neighbor_list(package, backend, suffix):
    pytest.importorskip(package)
    for evaluator in (DeepEval, DeepPot):
        with pytest.raises(NotImplementedError, match="neighbor_list"):
            evaluator("unused" + suffix, neighbor_list=object())
