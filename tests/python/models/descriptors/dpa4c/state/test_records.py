# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C input validation and versioned records."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.embedding.pair_film import (
    OrderedPairFiLM,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from tests.cases.model_inputs.dpa4c import (
    activate_blocks,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    BLOCK_CONFIG,
    CONFIG,
    evaluate,
)

pytestmark = pytest.mark.cpu_ci


@pytest.mark.parametrize(
    ("config", "error", "field"),
    [
        ({"rcut": 0.0}, ValueError, "rcut"),
        ({"precision": "float16", "density_floor": 1e-8}, ValueError, "density_floor"),
        ({"periodic_prior": [[1.0], [np.nan]]}, ValueError, "periodic_prior"),
        ({"ntypes": 0}, ValueError, "ntypes"),
        ({"type_map": ["O", "H"]}, ValueError, "type_map"),
        ({"n_radial": 0}, ValueError, "n_radial"),
        ({"channels": 15}, ValueError, "channels"),
        ({"channels": 256}, ValueError, "channels"),
        ({"channels": 32.0}, TypeError, "channels"),
        ({"lmax": 1}, ValueError, "lmax"),
        ({"lmax": 5}, ValueError, "lmax"),
        ({"lmax": 2.0}, TypeError, "lmax"),
        ({"channels": True}, TypeError, "channels"),
        ({"radial_modes": True}, ValueError, "radial_modes"),
        ({"radial_modes": -1}, ValueError, "radial_modes"),
        ({"spin": {}}, NotImplementedError, "use_spin"),
        (
            {"channels": 8, "degree_channels": [8, 2, 4], "use_spin": [True]},
            NotImplementedError,
            "standard DPA4C degree profile",
        ),
        ({"contact_clamp": 0.75}, ValueError, "type_map"),
        ({"contact_clamp": 1.0, "type_map": ["H"]}, ValueError, "clamp"),
        ({"contact_clamp": 0.0, "type_map": ["H"]}, ValueError, "clamp"),
    ],
)
def test_configuration_boundaries(
    config: dict[str, Any], error: type[Exception], field: str
) -> None:
    with pytest.raises(error, match=field):
        DescrptDPA4C(**{"rcut": 3.0, "ntypes": 1, **config})


def test_record_preserves_radial_and_angular_widths() -> None:
    for version, channels, width in ((6, None, 70), (7, [8, 6, 4], 81)):
        descriptor = DescrptDPA4C(
            **CONFIG, swiglu_width_multiple=16, degree_channels=channels
        )
        record = descriptor.serialize()
        assert record["@version"] == version
        assert record["radial_embedding"]["@variables"]["0.matrix"].shape == (4, 64)
        restored = DescrptDPA4C.deserialize(record)
        assert restored.swiglu_width_multiple == 16
        assert restored.degree_channels == descriptor.degree_channels
        assert restored.get_dim_out() == width
        assert torch.equal(evaluate(restored), evaluate(descriptor))

    with pytest.raises(ValueError, match="must not exceed"):
        DescrptDPA4C(
            rcut=6.0, ntypes=2, degree_channels=[8, 12, 4], precision="float64"
        )


def test_invalid_block_schedule() -> None:
    with pytest.raises(ValueError, match="must not increase"):
        DescrptDPA4C(rcut=[2.5, 3.0], n_blocks=2, **BLOCK_CONFIG)
    for radius in (0.0, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            DescrptDPA4C(rcut=[3.0, radius], n_blocks=2, **BLOCK_CONFIG)
    with pytest.raises(ValueError, match="sequence of length 2"):
        DescrptDPA4C(rcut=[3.0, 2.5], n_blocks=3, **BLOCK_CONFIG)
    with pytest.raises(ValueError, match="sequence of length 2"):
        DescrptDPA4C(rcut=[3.0, 2.5], **BLOCK_CONFIG)
    for invalid in (0, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            DescrptDPA4C(rcut=3.0, n_blocks=invalid, **BLOCK_CONFIG)


def test_multi_block_record_restores_each_cutoff() -> None:
    descriptor = DescrptDPA4C(rcut=[3.0, 2.5, 2.0], n_blocks=3, **BLOCK_CONFIG)
    activate_blocks(descriptor, seed=97)
    data = descriptor.serialize()
    assert data["rcut"] == [3.0, 2.5, 2.0]
    assert data["n_blocks"] == 3
    restored = DescrptDPA4C.deserialize(data)
    assert restored.block_rcut == [3.0, 2.5, 2.0]
    assert restored.get_rcut() == 3.0
    assert torch.equal(evaluate(restored), evaluate(descriptor))
    # A record whose blocks disagree with its block count is rejected.
    mismatched = data.copy()
    mismatched["n_blocks"] = 2
    mismatched["rcut"] = [3.0, 2.5]
    with pytest.raises(ValueError, match="further blocks"):
        DescrptDPA4C.deserialize(mismatched)


def test_scalar_cutoff_in_uniform_and_version_two_records() -> None:
    # One cutoff applies to every block and serializes as one value.
    uniform = DescrptDPA4C(rcut=3.0, n_blocks=2, **BLOCK_CONFIG)
    assert uniform.block_rcut == [3.0, 3.0]
    assert uniform.serialize()["rcut"] == 3.0
    assert DescrptDPA4C.deserialize(uniform.serialize()).block_rcut == [3.0, 3.0]
    # A record of format 2 carries one cutoff and one block.
    legacy = DescrptDPA4C(rcut=3.0, **BLOCK_CONFIG).serialize()
    assert legacy["rcut"] == 3.0
    assert not DescrptDPA4C.deserialize(legacy).attentions
    legacy["@version"] = 2
    del legacy["attentions"], legacy["n_blocks"]
    assert not DescrptDPA4C.deserialize(legacy).attentions


def test_record_dimensions_and_required_weights() -> None:
    data = DescrptDPA4C(**CONFIG).serialize()
    assert data["radial_embedding"]["mlp_layers"] == [4, 24, 8]
    assert data["channels"] == 8
    assert data["lmax"] == 2
    assert "bispectrum_ranks" not in data
    assert data["readout"]["channels"] == 8
    assert data["readout"]["lmax"] == 2
    assert "bispectrum_ranks" not in data["readout"]

    projection = data["readout"]["channel_alignment"][0]
    projection["activation_function"] = "tanh"
    with pytest.raises(ValueError, match="channel_alignment"):
        DescrptDPA4C.deserialize(data)
    projection["activation_function"] = "none"
    del data["radial_embedding"]["@variables"]["0.matrix"]
    with pytest.raises(ValueError, match=r"0\.matrix"):
        DescrptDPA4C.deserialize(data)

    magnetic = DescrptDPA4C(**CONFIG, use_spin=[True, False]).serialize()
    magnetic["spin_channels"]["use_spin"] = [False, True]
    with pytest.raises(ValueError, match="use_spin"):
        DescrptDPA4C.deserialize(magnetic)

    default_data = DescrptDPA4C(rcut=3.0, ntypes=1).serialize()
    assert default_data["channels"] == 32
    assert default_data["lmax"] == 2
    assert default_data["radial_modes"] == 0


def test_record_preserves_radial_maps_and_contact_order() -> None:
    symbols = ["H", "C"]
    descriptor = DescrptDPA4C(
        **CONFIG, type_map=symbols, contact_clamp=0.75, radial_modes=2
    )
    symbols.reverse()
    data = descriptor.serialize()
    assert data["type_map"] == ["H", "C"]
    assert torch.equal(evaluate(DescrptDPA4C.deserialize(data)), evaluate(descriptor))
    for field, value in (("exponent", 5), ("basis_type", "gaussian"), ("rcut", 2.5)):
        data = descriptor.serialize()
        data["radial_basis"]["config"][field] = value
        with pytest.raises(ValueError, match="radial_basis"):
            DescrptDPA4C.deserialize(data)
    data = descriptor.serialize()
    data["radial_embedding"]["output_scale"] = 0.0
    with pytest.raises(ValueError, match="radial_embedding"):
        DescrptDPA4C.deserialize(data)
    data = descriptor.serialize()
    data["contact_clamp"]["type_map"] = ["C", "H"]
    with pytest.raises(ValueError, match="type_map"):
        DescrptDPA4C.deserialize(data)
    data = descriptor.serialize()
    weights = data["radial_mode_head"]["@variables"]
    weights["w"] = weights["w"][:, :1]
    with pytest.raises(ValueError, match="radial_mode_head"):
        DescrptDPA4C.deserialize(data)


def test_sharing_checks_the_recorded_pair_projections_before_binding() -> None:
    base = DescrptDPA4C(**CONFIG)
    for options in ({"n_layers": 2}, {"soc_channels": 1}):
        data = base.serialize()
        data["pair_film"] = OrderedPairFiLM(8, **options, seed=11).serialize()
        replica = DescrptDPA4C.deserialize(data)
        reference = evaluate(replica)
        original = replica.type_embedding.adam_type_embedding
        with pytest.raises(ValueError, match="pair_film"):
            replica.share_params(base, 0)
        assert replica.type_embedding.adam_type_embedding is original
        restored = DescrptDPA4C.deserialize(replica.serialize())
        restored.share_params(replica, 0)
        assert torch.equal(evaluate(restored), reference)
