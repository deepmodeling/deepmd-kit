# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.python.execution.graph_inputs.differentiable import (
    _fx_identity,
    _h3,
    _ser_model,
)


def test_forward_graph_empty_batches_folded_charge_spin_and_shapes() -> None:
    """Empty batches work cleanly; folded charge_spin mismatches and bad shapes fail fast."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
                "precision": "float32",
                "seed": 42,
            },
            "fitting_net": {"neuron": [8], "precision": "float32", "seed": 42},
        }
    )
    uncompressed = build(cfg).cpu().eval()
    compiler = Mock(side_effect=_fx_identity)
    ex = ModelExecutor(uncompressed, compiler=compiler)
    # Empty frames and empty atoms bypass compilation cleanly, including charge_spin.
    empty_atoms = forward_graph(
        uncompressed,
        torch.empty(2, 0, 3, dtype=torch.float64),
        torch.empty(2, 0, dtype=torch.int64),
        charge_spin=torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
        executor=ex,
    )
    assert empty_atoms["energy"].shape == (2, 1)
    assert empty_atoms["force"].shape == (2, 0, 3)
    empty_frames = forward_graph(
        uncompressed,
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
        executor=ex,
    )
    assert empty_frames["energy"].shape == (0, 1)
    assert empty_frames["force"].shape == (0, 3, 3)
    empty_public = forward_graph(
        uncompressed,
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
    )
    assert empty_public["energy"].shape == (0, 1)
    compiler.assert_not_called()

    model = build(cfg).cpu().eval()
    model.enable_compression(0.5)
    empty_folded = forward_graph(
        model,
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
    )
    assert empty_folded["energy"].shape == (0, 1)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    with pytest.raises(ValueError, match="folded"):
        forward_graph(model, coord, atype, charge_spin=torch.tensor([[1.0, 1.0]]))

    ser = _ser_model(custom=False, numb_fparam=0).eval()
    c, t = _h3()
    with pytest.raises(ValueError, match="fparam"):
        forward_graph(ser, c, t, fparam=torch.tensor([[0.1]]))
    with pytest.raises(ValueError, match="probes"):
        forward_graph(ser, c, t, probes=torch.ones(1, 2, 3, 1))
    with pytest.raises(ValueError, match="probes"):
        forward_graph(ser, c, t, probes=torch.ones(1, 9, 2))
    with pytest.raises(ValueError, match="probes"):
        forward_graph(
            ser,
            torch.empty(1, 0, 3, dtype=torch.float64),
            torch.empty(1, 0, dtype=torch.int64),
            probes=torch.empty(1, 0, 5, 2, dtype=torch.float64),
        )
