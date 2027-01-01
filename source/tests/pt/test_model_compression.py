# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical parity of compressed PT models with their frozen references."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.calculator import (
    DP,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)

from ..common.model_compression import (
    BOX,
    LARGE_BOX,
    assert_compression_ase,
    assert_compression_outputs,
)
from .common import (
    j_loader,
    run_dp,
    tests_path,
)

SE_E2_A = j_loader("model_compression/input.json")["model"]["descriptor"]
SE_ATTEN = {
    "type": "se_atten_v2",
    "sel": 120,
    "rcut_smth": 0.5,
    "rcut": 6.0,
    "neuron": [25, 50, 100],
    "resnet_dt": False,
    "axis_neuron": 16,
    "seed": 1,
    "attn": 128,
    "attn_layer": 0,
    "attn_dotr": True,
    "attn_mask": False,
    "precision": "float64",
}
SE_E3_TEBD = {
    "type": "se_e3_tebd",
    "sel": 120,
    "rcut_smth": 0.5,
    "rcut": 4.0,
    "neuron": [2, 4, 8],
    "tebd_dim": 8,
    "tebd_input_mode": "strip",
    "activation_function": "tanh",
    "resnet_dt": False,
}


@pytest.mark.parametrize(
    ("descriptor", "skip_stat"),
    [
        pytest.param(SE_E2_A, False, id="se_e2_a"),
        pytest.param(SE_E2_A, True, id="se_e2_a-recompute-stat"),
        pytest.param(
            {**SE_E2_A, "exclude_types": [[0, 1]]}, False, id="se_e2_a-excluded"
        ),
        pytest.param(SE_ATTEN, False, id="se_atten_v2"),
        pytest.param({**SE_ATTEN, "attn_layer": 2}, False, id="se_atten_v2-partial"),
        # Excluded rows share the padding sentinel when the average is zero.
        pytest.param(
            {
                **SE_ATTEN,
                "type": "se_atten",
                "set_davg_zero": True,
                "tebd_input_mode": "strip",
                "exclude_types": [[0, 1]],
            },
            False,
            id="se_atten-unsorted",
        ),
        pytest.param(SE_E3_TEBD, False, id="se_e3_tebd"),
        pytest.param(
            {**SE_E3_TEBD, "exclude_types": [[0, 1]]}, False, id="se_e3_tebd-excluded"
        ),
    ],
)
def test_model_compression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    descriptor: dict,
    skip_stat: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = j_loader("model_compression/input.json")
    config["model"]["descriptor"] = descriptor
    config["training"]["training_data"]["systems"] = str(
        tests_path / "model_compression" / "data"
    )
    Path("input.json").write_text(json.dumps(config))
    train_option = " --skip-neighbor-stat" if skip_stat else ""
    needs_script = skip_stat or descriptor["type"] != "se_e2_a"
    stat_option = " -t input.json" if needs_script else ""
    run_dp(f"dp --pt train input.json{train_option}")
    run_dp("dp --pt freeze -o original.pth")
    run_dp(f"dp --pt compress -i original.pth -o compressed.pth{stat_option}")

    places = 9 if descriptor["type"] == "se_e3_tebd" else 10
    if GLOBAL_NP_FLOAT_PRECISION == np.float32:
        places = 4
    original = DeepEval("original.pth")
    compressed = DeepEval("compressed.pth")
    for model in (original, compressed):
        assert model.get_ntypes() == 2
        assert model.get_rcut() == descriptor["rcut"]
        assert model.get_type_map() == ["O", "H"]
        assert model.get_dim_fparam() == 0
        assert model.get_dim_aparam() == 0

    assert_compression_outputs(original, compressed, BOX, 2, True, places)
    if "exclude_types" in descriptor or skip_stat:
        return

    assert_compression_outputs(original, compressed, BOX, 1, False, places)
    assert_compression_outputs(original, compressed, BOX, 1, True, places)
    if not descriptor.get("attn_layer"):
        assert_compression_outputs(original, compressed, None, 2, True, places)
        assert_compression_outputs(original, compressed, LARGE_BOX, 1, True, places)

    assert_compression_ase(
        DP("original.pth"),
        DP("compressed.pth"),
        BOX if descriptor.get("attn_layer") else LARGE_BOX,
        places,
    )
