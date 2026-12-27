# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from importlib.util import (
    find_spec,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

INSTALLED_JAX = find_spec("jax") is not None and find_spec("orbax") is not None

if INSTALLED_JAX:
    from deepmd.dpmodel.serialization import (
        load_dp_model,
        save_dp_model,
    )
    from deepmd.jax.env import (
        jax,
        jnp,
    )
    from deepmd.jax.model.model import (
        get_model,
    )
    from deepmd.jax.utils.serialization import (
        serialize_from_file,
    )
    from deepmd.main import main as dp_main


def _model_config(name: str, *, one_side: bool = True) -> dict:
    descriptor = {
        "type": name,
        "rcut": 4.0,
        "rcut_smth": 3.5,
        "sel": [1, 1],
        "neuron": [4, 8],
        "resnet_dt": False,
        "precision": "float64",
        "seed": 1234,
    }
    if name != "se_e2_r":
        descriptor.update(axis_neuron=2, type_one_side=one_side)
    if name == "dpa1":
        descriptor.update(sel=2, tebd_dim=4, tebd_input_mode="strip", attn_layer=0)
    return {
        "type": "standard",
        "type_map": ["O", "H"],
        "descriptor": descriptor,
        "fitting_net": {
            "type": "ener",
            "neuron": [8],
            "resnet_dt": False,
            "precision": "float64",
            "seed": 5678,
        },
    }


@pytest.mark.skipif(not INSTALLED_JAX, reason="JAX is not installed")
@pytest.mark.parametrize(
    "name,one_side",
    [
        ("se_e2_a", True),
        ("se_e2_a", False),
        ("se_e2_r", True),
        ("dpa1", True),
        ("dpa1", False),
    ],
)
def test_descriptor_compression(name: str, one_side: bool) -> None:
    """Tabulation and deserialization preserve every descriptor output."""
    coord = jnp.array(
        [[[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.1, 1.4, 0.0], [1.5, 1.5, 0.1]]],
        dtype=jnp.float64,
    )
    atype = jnp.array([[0, 0, 1, 1]], dtype=jnp.int32)
    nlist = jnp.array([[[1, 2], [0, 2], [0, 3], [0, 2]]], dtype=jnp.int64)
    descriptor = get_model(_model_config(name, one_side=one_side)).get_descriptor()
    expected = descriptor.call(coord, atype, nlist)
    descriptor.enable_compression(1.0, 5, 0.001, 0.01, -1)
    assert descriptor.compress
    if name == "dpa1":
        assert descriptor.geo_compress
    serialized = descriptor.serialize()
    assert serialized["@version"] == 3
    assert "compress" in serialized
    reloaded = type(descriptor).deserialize(serialized)
    for candidate in (descriptor, reloaded):
        actual = candidate.call(coord, atype, nlist)
        for output, reference in zip(actual, expected, strict=True):
            if reference is None:
                assert output is None
            else:
                np.testing.assert_allclose(output, reference, atol=1e-10)


@pytest.mark.skipif(not INSTALLED_JAX, reason="JAX is not installed")
@pytest.mark.parametrize(
    "name,one_side,suffix",
    [
        ("se_e2_a", True, ".hlo"),
        ("se_e2_r", True, ".hlo"),
        ("dpa1", True, ".hlo"),
        ("dpa1", False, ".jax"),
        ("se_e2_a", False, ".hlo"),
        ("dpa1", False, ".hlo"),
    ],
)
def test_jax_compress_entrypoint(
    tmp_path: Path, name: str, one_side: bool, suffix: str
) -> None:
    """The CLI reads HLO metadata and checks whether compression is exportable."""
    config = _model_config(name, one_side=one_side)
    model = get_model(copy.deepcopy(config))
    source = tmp_path / "model.hlo"
    target = tmp_path / f"compressed{suffix}"
    # Compression reads only the serialized model and constants of an HLO archive.
    save_dp_model(
        str(source),
        {
            "backend": "JAX",
            "jax_version": jax.__version__,
            "model": model.serialize(),
            "model_def_script": config,
            "@variables": {"stablehlo": np.void(b"stablehlo")},
            "constants": {"min_nbor_dist": 1.0},
        },
    )
    args = ["--jax", "compress", "-i", str(source), "-o", str(target), "-s", "0.01"]
    if not one_side and suffix == ".hlo":
        with pytest.raises(ValueError, match="does not support type_one_side=False"):
            dp_main(args)
        return

    dp_main(args)
    if suffix == ".hlo":
        compressed = load_dp_model(str(target))
        assert compressed["constants"]["min_nbor_dist"] == 1.0
        assert {"stablehlo", "stablehlo_no_ghost"} <= compressed["@variables"].keys()
    else:
        compressed = serialize_from_file(str(target))
        assert compressed["min_nbor_dist"] == 1.0
    descriptor = compressed["model"]["descriptor"]
    assert descriptor["@version"] == 3
    assert "compress" in descriptor
    if name == "dpa1" and suffix == ".jax":
        tables = descriptor["compress"]
        assert tables["geo_compress"]
        fields = {"type_embd_data", "compress_data", "compress_info"}
        assert fields <= tables["@variables"].keys()
