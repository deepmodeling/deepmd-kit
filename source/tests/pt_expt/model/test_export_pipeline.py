# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dense export parity for dynamic batches, atom counts and frame parameters."""

import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt_expt.export.archive import (
    load_pte,
)
from deepmd.pt_expt.export.inputs import (
    TraceInputs,
    nlist_sample,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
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
            "sel": 12,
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
                "nsel": 6,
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
            # A parameter width can match the local or halo-inclusive count.
            ("se_e2_a", 7, 6),
            ("se_e2_a", 27 * 7, 6),
            # A single neighbor is a valid runtime width for a dynamic axis.
            ("se_e2_a", 0, 1),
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
        deserialize_to_file(path, {"model": model.serialize()}, do_atomic_virial=True)
        program, records = load_pte(path)
        loaded = program.module()

        metadata = records.metadata
        assert metadata["type_map"] == config["type_map"]
        assert metadata["dim_fparam"] == dim_fparam
        assert metadata["rcut"] == model.get_rcut()
        assert metadata["sel"] == model.get_sel()
        assert metadata["mixed_types"] == model.mixed_types()
        assert metadata["do_atomic_virial"] is True

        def check_output(
            inputs: TraceInputs, traced: torch.nn.Module | None = None
        ) -> torch.Tensor:
            values = inputs.named()
            values["extended_coord"] = (
                values["extended_coord"].detach().requires_grad_()
            )
            eager = model.forward_common_lower(**values, do_atomic_virial=True)
            if traced is not None:
                torch.testing.assert_close(
                    traced(*inputs.args), eager, rtol=1e-10, atol=1e-10
                )
            actual = loaded(*inputs.args)
            torch.testing.assert_close(actual, eager, rtol=1e-10, atol=1e-10)
            return actual["energy"]

        # Compare the symbolic derivative trace before export and the archived
        # program on the same frame and neighbor dimensions.
        sample = nlist_sample(model, nframes=5, nloc=11, device=DEVICE)
        traced = model.forward_common_lower_exportable(
            **sample.named(),
            do_atomic_virial=True,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
        energy = check_output(sample, traced)
        check_output(nlist_sample(model, nframes=3, nloc=13, device=DEVICE))
        if dim_fparam:
            sample.named()["fparam"].fill_(1.0)
            assert not torch.allclose(energy, check_output(sample))
