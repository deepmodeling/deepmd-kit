# SPDX-License-Identifier: LGPL-3.0-or-later
import importlib

import pytest


@pytest.mark.parametrize(
    ("package", "backend", "suffix"),
    [
        ("numpy", "dpmodel", ".dp"),
        ("torch", "pt", ".pth"),
        ("flax", "jax", ".savedmodel"),
        ("paddle", "pd", ".pd"),
    ],
)
def test_reject_external_neighbor_list(package, backend, suffix):
    pytest.importorskip(package)
    evaluator = importlib.import_module(f"deepmd.{backend}.infer.deep_eval").DeepEval
    with pytest.raises(NotImplementedError, match="neighbor_list"):
        evaluator("unused" + suffix, None, neighbor_list=object())
