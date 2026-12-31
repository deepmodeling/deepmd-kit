# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check property-model dispatch, metadata and inference after export."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.models import (
    DPModel,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.heads import (
    PropertyFittingNet,
)
from deepmd.export.serialization import (
    export_model_record,
)
from deepmd.infer import (
    DeepEval,
    DeepProperty,
)

from ...cases.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    "suffix,name,intensive", [("pte", "property", False), ("pt2", "gap", True)]
)
def test_property_export(
    tmp_path: Path, suffix: str, name: str, intensive: bool
) -> None:
    """Export preserves the property name, component axis and frame reduction."""
    descriptor = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    fitting = PropertyFittingNet(
        2,
        descriptor.get_dim_out(),
        task_dim=3,
        property_name=name,
        intensive=intensive,
        mixed_types=descriptor.mixed_types(),
        seed=GLOBAL_SEED,
    )
    model = DPModel(descriptor, fitting, type_map=["foo", "bar"]).to(torch.float64)
    model.eval()
    path = tmp_path / f"model.{suffix}"
    export_model_record(str(path), {"model": model.serialize()})

    coords = np.random.default_rng(0).random([1, 4, 3]) * 3.0
    cells = (np.eye(3) * 10.0).reshape(1, 9)
    atypes = np.array([[0, 1, 0, 1]], dtype=np.int64)
    device = next(model.parameters()).device
    reference = model(
        torch.as_tensor(coords, device=device),
        torch.as_tensor(atypes, device=device),
        torch.as_tensor(cells, device=device),
    )
    atoms = reference[f"atom_{name}"].detach().cpu().numpy()
    expected = atoms.mean(axis=1) if intensive else atoms.sum(axis=1)
    with DeepEval(path) as dp:
        assert isinstance(dp, DeepProperty)
        assert dp.output_kind == "property"
        assert dp.get_var_name() == name
        assert dp.task_dim == 3
        assert dp.get_intensive() == intensive
        prop, atom_prop = dp.eval(coords, cells, atypes, atomic=True)
        assert atom_prop.shape == (1, 4, 3)
        np.testing.assert_allclose(atom_prop, atoms, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(prop, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(dp.eval(coords, cells, atypes)[0], prop)
