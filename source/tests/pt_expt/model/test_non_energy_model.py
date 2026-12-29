# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph execution and dense export of non-energy outputs."""

import pytest
import torch

from deepmd.pt_expt.export.inputs import (
    nlist_sample,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    check_nlist_export,
)


@pytest.mark.parametrize(
    ("fitting", "key"),
    [
        ({"type": "dos", "numb_dos": 5}, "dos"),
        ({"type": "dipole"}, "dipole"),
        ({"type": "polar"}, "polarizability"),
        ({"type": "property", "task_dim": 3}, "property"),
    ],
)
class TestNonEnergyModel:
    def test_graph_matches_dense(self, fitting: dict, key: str) -> None:
        """Compare every shared output on a graph with nonbinding selection."""
        model = get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa1",
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "sel": 20,
                    "attn_layer": 0,
                    "precision": "float64",
                    "seed": GLOBAL_SEED,
                },
                "fitting_net": {**fitting, "seed": GLOBAL_SEED},
            }
        ).to(DEVICE)
        generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)
        coord = torch.rand(
            1, 5, 3, dtype=torch.float64, device=DEVICE, generator=generator
        )
        atype = torch.tensor([[0, 1, 0, 1, 0]], device=DEVICE)
        graph = model.call_common(
            coord, atype, None, do_atomic_virial=True, neighbor_graph_method="dense"
        )
        dense = model.call_common(
            coord.detach().requires_grad_(True),
            atype,
            None,
            do_atomic_virial=True,
            neighbor_graph_method="legacy",
        )
        shared = {
            name
            for name in graph.keys() & dense.keys()
            if graph[name] is not None and dense[name] is not None
        }
        assert {key, f"{key}_redu"} <= shared
        tol = 1e-11 if DEVICE.type == "cpu" else 1e-9
        for name in shared:
            torch.testing.assert_close(
                graph[name].double(), dense[name].double(), rtol=tol, atol=tol
            )

    def test_nlist_export(self, fitting: dict, key: str) -> None:
        model = (
            get_model(
                {
                    "type_map": ["O", "H"],
                    "descriptor": {
                        "type": "se_e2_a",
                        "rcut": 4.0,
                        "rcut_smth": 0.5,
                        "sel": [8, 6],
                        "seed": GLOBAL_SEED,
                    },
                    "fitting_net": {**fitting, "seed": GLOBAL_SEED},
                }
            )
            .to(DEVICE)
            .eval()
        )
        inputs = nlist_sample(model, device=DEVICE)
        check_nlist_export(model, **inputs.named(), output_keys=(key, f"{key}_redu"))
