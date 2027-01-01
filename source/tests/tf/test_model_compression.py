# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check TensorFlow model compression against the corresponding frozen graph."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest
from packaging.version import parse as parse_version

from deepmd.main import (
    main,
)
from deepmd.tf.calculator import (
    DP,
)
from deepmd.tf.env import (
    GLOBAL_NP_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.infer import (
    DeepPot,
)

from ..common.model_compression import (
    ATYPE,
    BOX,
    COORD,
    LARGE_BOX,
    assert_compression_ase,
    assert_compression_outputs,
)
from .common import (
    j_loader,
    run_dp,
    tests_path,
)

_DEFAULT_PLACES = 4 if GLOBAL_NP_FLOAT_PRECISION == np.float32 else 10


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Isolate checkpoints, training logs, and graphs for each configuration."""
    monkeypatch.chdir(tmp_path)
    data = str(tests_path / "model_compression" / "data")
    config = j_loader("model_compression/input.json")
    config["training"]["training_data"]["systems"] = data
    config["training"]["validation_data"]["systems"] = data
    return config


def _check_compression(config: dict, places: int = _DEFAULT_PLACES) -> None:
    Path("input.json").write_text(json.dumps(config))
    run_dp("dp train input.json")
    run_dp("dp freeze -o original.pb")
    run_dp("dp compress -i original.pb -o compressed.pb")

    descriptor = config["model"]["descriptor"]
    with DeepPot("original.pb") as original, DeepPot("compressed.pb") as compressed:
        for model in (original, compressed):
            assert model.get_ntypes() == 2
            assert model.get_rcut() == 6.0
            assert model.get_type_map() == ["O", "H"]
            assert model.get_dim_fparam() == 0
            assert model.get_dim_aparam() == 0

        assert_compression_outputs(original, compressed, BOX, 2, True, places)
        if "exclude_types" in descriptor:
            return
        assert_compression_outputs(original, compressed, BOX, 1, False, places)
        assert_compression_outputs(original, compressed, BOX, 1, True, places)
        assert_compression_outputs(original, compressed, None, 2, True, places)
        assert_compression_outputs(original, compressed, LARGE_BOX, 1, True, places)

        if descriptor["type"] == "se_e3":
            # A missing species leaves an empty block in the three-body descriptor.
            assert_compression_outputs(
                original,
                compressed,
                BOX,
                2,
                True,
                places,
                coords=np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float),
                atype=(0, 0, 0),
            )

    assert_compression_ase(DP("original.pb"), DP("compressed.pb"), LARGE_BOX, places)


class TestModelCompression:
    def test_se_a_and_backend_conversion(self, config: dict) -> None:
        _check_compression(config)
        args = COORD.flatten(), BOX.flatten(), list(ATYPE)
        with DeepPot("original.pb") as original:
            reference = original.eval(*args)

        for source in (Path("original.pb"), Path("compressed.pb")):
            graph = tf.GraphDef()
            graph.ParseFromString(source.read_bytes())
            marker = next(node for node in graph.node if node.name == "model_type")
            graph.node.remove(marker)
            markerless = source.with_name("markerless-" + source.name)
            markerless.write_bytes(graph.SerializeToString())
            for model in (source, markerless):
                output = model.with_name(model.name + ".dp")
                command = ["convert-backend", str(model), str(output)]
                if source.name == "compressed.pb":
                    with pytest.raises(
                        ValueError, match="Convert the uncompressed model"
                    ):
                        main(command)
                    assert not output.exists()
                    continue

                main(command)
                restored = output.with_suffix(".restored.pb")
                main(["convert-backend", str(output), str(restored)])
                with DeepPot(str(restored)) as converted:
                    for expected, actual in zip(
                        reference, converted.eval(*args), strict=True
                    ):
                        np.testing.assert_allclose(
                            actual, expected, atol=1e-8, rtol=1e-6
                        )

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param({"exclude_types": [[0, 1]]}, id="cross-type"),
            pytest.param(
                {"type_one_side": True, "exclude_types": [[0, 0]]}, id="one-sided"
            ),
        ],
    )
    def test_se_a_exclude_types(self, config: dict, options: dict) -> None:
        config["model"]["descriptor"].update(options)
        _check_compression(config)

    @pytest.mark.parametrize("one_side", [False, True])
    @pytest.mark.parametrize("exclude", [False, True])
    def test_se_a_embedding(self, config: dict, one_side: bool, exclude: bool) -> None:
        descriptor = {"type": "se_a_ebd_v2", "type_one_side": one_side}
        if exclude:
            descriptor["exclude_types"] = [[0, 1]]
        config["model"]["descriptor"] = descriptor
        config["model"]["type_embedding"] = {"neuron": [1]}
        _check_compression(config)

    @pytest.mark.parametrize(
        ("kind", "neuron"), [("se_e2_r", [5, 10, 20]), ("se_e3", [4, 8, 16])]
    )
    def test_se_r_and_se_t(self, config: dict, kind: str, neuron: list[int]) -> None:
        config["model"]["descriptor"] = {
            "type": kind,
            "sel": [46, 92],
            "rcut_smth": 0.5,
            "rcut": 6.0,
            "neuron": neuron,
            "resnet_dt": False,
            "seed": 1,
        }
        _check_compression(config)


@pytest.mark.skipif(
    parse_version(tf.__version__) < parse_version("2"),
    reason="The attention model requires TensorFlow 2.",
)
class TestAttentionCompression:
    @pytest.mark.parametrize(
        ("precision", "embedding_precision", "options"),
        [
            ("float64", "float64", {"smooth_type_embedding": True}),
            ("float64", "float64", {"smooth_type_embedding": False}),
            ("float64", "float32", {"smooth_type_embedding": True}),
            ("float32", "float64", {"smooth_type_embedding": True}),
            ("float32", "float32", {"smooth_type_embedding": True}),
            ("float64", "float64", {"exclude_types": [[0, 1]]}),
            ("float64", "float32", {"exclude_types": [[0, 1]]}),
            ("float32", "float64", {"exclude_types": [[0, 1]]}),
            ("float32", "float32", {"exclude_types": [[0, 1]]}),
        ],
    )
    def test_se_atten(
        self, config: dict, precision: str, embedding_precision: str, options: dict
    ) -> None:
        config["model"]["descriptor"] = {
            "type": "se_atten",
            "precision": precision,
            "tebd_input_mode": "strip",
            "sel": 120,
            "attn_layer": 0,
            **options,
        }
        config["model"]["type_embedding"] = {"precision": embedding_precision}
        places = 10 if precision == embedding_precision == "float64" else 2
        _check_compression(config, places)
