# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded graph export with dynamic frames, nodes, edges and frame parameters."""

import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.programs.archive import (
    load_pte,
)
from deepmd.execution.programs.samples import (
    sample_geometry,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.serialization import (
    export_model_record,
)

from .export_helpers import (
    check_graph_program,
)

CONFIGS = {
    "se_e2_a": {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [6, 6],
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "seed": 1,
        },
        "fitting_net": {"neuron": [16, 16], "seed": 1},
    },
    "dpa1": {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa1",
            "sel": 3,
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn": 4,
            "attn_layer": 1,
            "attn_dotr": True,
            "seed": 1,
        },
        "fitting_net": {"neuron": [16, 16], "seed": 1},
    },
    "dpa2": {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa2",
            "seed": 1,
            "precision": "default",
            "repinit": {
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "nsel": 12,
                "neuron": [6, 12],
                "axis_neuron": 3,
            },
            "repformer": {
                "rcut": 3.0,
                "rcut_smth": 0.5,
                "nsel": 3,
                "nlayers": 2,
                "g1_dim": 8,
                "g2_dim": 4,
            },
        },
        "fitting_net": {"neuron": [16, 16], "seed": 1},
    },
}


class TestExportPipeline:
    @pytest.mark.parametrize(
        ("descriptor_type", "dim_fparam", "sel"),
        [
            ("se_e2_a", 0, None),
            ("dpa1", 0, None),
            ("dpa2", 2, None),
            # A fixed frame width may equal the node count of a runtime frame.
            ("se_e2_a", 7, 1),
        ],
    )
    def test_export_pipeline(
        self,
        descriptor_type: str,
        dim_fparam: int,
        sel: int | None,
        tmp_path: Path,
    ) -> None:
        config = copy.deepcopy(CONFIGS[descriptor_type])
        if sel is not None:
            config["type_map"] = ["O"]
            config["descriptor"]["sel"] = [sel]
        config["fitting_net"]["numb_fparam"] = dim_fparam
        model = get_model(config).to(DEVICE).eval()
        path = str(tmp_path / "model.pte")
        # A selection request retains the descriptor's finite slot semantics.
        export_model_record(
            path,
            {"model": model.serialize()},
            lower_kind="nlist",
            do_atomic_virial=True,
        )
        model.restore_neighborhood(True)
        program, records = load_pte(path)
        loaded = program.module()

        metadata = records.metadata
        assert metadata["lower_input_kind"] == "graph"
        assert metadata["bounded_neighbors"] is True
        assert metadata["graph_selection_limit"] == model.get_nsel()
        assert metadata["graph_source_csr"] is False
        assert metadata["type_map"] == config["type_map"]
        assert metadata["dim_fparam"] == dim_fparam
        assert metadata["rcut"] == model.get_rcut()
        assert metadata["sel"] == model.get_sel()
        assert metadata["mixed_types"] == model.mixed_types()
        assert metadata["do_atomic_virial"] is True

        for nframes, nloc in ((3, 11), (1, 7), (1, 1)):
            coord, atype, box = sample_geometry(
                model, nframes=nframes, nloc=nloc, dtype=torch.float64, device=DEVICE
            )
            frame = None
            if dim_fparam:
                frame = (
                    torch.arange(
                        nframes * dim_fparam, device=coord.device, dtype=coord.dtype
                    ).reshape(nframes, dim_fparam)
                    / dim_fparam
                )
            inputs = check_graph_program(
                model, loaded, metadata, coord, atype, box, fparam=frame
            )
            if nloc == 1:
                assert inputs.named()["edge_vec"].shape == (0, 3)
            if frame is not None and nframes == 3:
                energy = loaded(*inputs.args)["energy"]
                frame[1, 0] += 0.5
                changed = loaded(*inputs.args)["energy"]
                assert not torch.allclose(energy[1], changed[1])
                torch.testing.assert_close(energy[::2], changed[::2])
