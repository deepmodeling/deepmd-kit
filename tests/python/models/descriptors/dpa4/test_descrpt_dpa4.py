# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 descriptor contracts, geometric symmetries and serialization."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
    EdgeCache,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)

from .....cases.data.cluster import (
    make_inputs,
)
from ....support.dpa4_parity import (
    message_sensitive_descriptor,
)


def make_descriptor(**overrides: object) -> DescrptDPA4:
    kwargs = {
        "ntypes": 3,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 3,
        "mmax": 1,
        "n_blocks": 2,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "exclude_types": [(0, 0)],
        "precision": "float64",
        "seed": 42,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs).cpu().eval()


class TestDescrptDPA4:
    @pytest.mark.parametrize("so3_grid", [False, True])
    def test_geometric_symmetries_and_padding(self, so3_grid: bool) -> None:
        """Check invariance on a descriptor with nonzero message projections."""
        descriptor = make_descriptor(
            message_node_so3=so3_grid,
            ffn_so3_grid=so3_grid,
            n_focus=2 if so3_grid else 1,
        )
        dd = message_sensitive_descriptor(descriptor)
        coord, atype, nlist = (torch.from_numpy(value) for value in make_inputs())
        nf, nloc = atype.shape
        output = dd(coord, atype, nlist)
        assert output[1:] == (None, None, None, None)
        expected = output[0]
        assert expected.shape == (nf, nloc, dd.get_dim_out())
        isolated = dd(coord, atype, torch.full_like(nlist, -1))[0]
        assert (expected - isolated).abs().max() > 1e-6

        perm = torch.randperm(nloc, generator=torch.Generator().manual_seed(11))
        neighbors = nlist[:, perm]
        remapped = torch.where(neighbors >= 0, perm.argsort()[neighbors], -1)
        permuted = dd(coord[:, perm], atype[:, perm], remapped)[0]
        torch.testing.assert_close(permuted, expected[:, perm], rtol=1e-10, atol=1e-12)

        rotation, _ = np.linalg.qr(np.random.default_rng(13).normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        rotated = dd(coord @ torch.from_numpy(rotation.T), atype, nlist)[0]
        torch.testing.assert_close(rotated, expected, rtol=1e-10, atol=1e-12)

        order = np.random.default_rng(7).permutation(nlist.shape[-1])
        shuffled = dd(coord, atype, nlist[:, :, order])[0]
        torch.testing.assert_close(shuffled, expected, rtol=1e-10, atol=1e-12)
        padded = torch.nn.functional.pad(nlist, (0, 1), value=-1)
        torch.testing.assert_close(
            dd(coord, atype, padded)[0], expected, rtol=1e-12, atol=1e-14
        )

    @pytest.mark.parametrize(
        "overrides",
        [
            # Charge/spin condition embedding; default_chg_spin lets forward run
            # without an explicit charge_spin input.
            pytest.param(
                {"add_chg_spin_ebd": True, "default_chg_spin": [-1.0, 3.0]},
                id="add_chg_spin_ebd",
            ),
            pytest.param({"so2_attn_res": "independent"}, id="so2_attn_res"),
            pytest.param({"full_attn_res": "dependent"}, id="full_attn_res"),
            pytest.param({"layer_scale": True}, id="layer_scale"),
            pytest.param(
                {"lebedev_quadrature": [False, False]}, id="lebedev_quadrature_off"
            ),
            pytest.param({"atten_v_proj": True}, id="atten_v_proj"),
            pytest.param({"node_wise_so3": True}, id="node_wise_so3"),
            pytest.param(
                {"message_node_so3": True, "ffn_so3_grid": True, "n_focus": 2},
                id="so3_message_and_ffn",
            ),
        ],
    )
    def test_supported_feature_roundtrip(self, overrides: dict) -> None:
        descriptor = message_sensitive_descriptor(make_descriptor(**overrides))
        data = descriptor.serialize()
        assert data["type"] == "SeZM"
        attributes = {
            "so2_attn_res": "so2_attn_res_mode",
            "full_attn_res": "full_attn_res_mode",
            "atten_v_proj": "use_atten_v_proj",
        }
        for name, value in overrides.items():
            np.testing.assert_equal(
                getattr(descriptor, attributes.get(name, name)), value
            )
            np.testing.assert_equal(data["config"][name], value)
        inputs = tuple(torch.from_numpy(value) for value in make_inputs())
        expected = descriptor(*inputs)[0]
        assert torch.isfinite(expected).all()
        restored = DescrptDPA4.deserialize(data).cpu().eval()
        assert torch.equal(restored(*inputs)[0], expected)

    @pytest.mark.parametrize("version", [1.2, 1.3])  # @version of the record
    def test_records_with_the_retired_window_options_load(self, version: float) -> None:
        """Removing null window fields preserves the geometry-dependent readout."""
        descriptor = message_sensitive_descriptor(make_descriptor(), seed=88)
        plain = descriptor.serialize()
        plain["@version"] = version
        plain["config"].update(
            {"inner_clamp_f_inner": None, "inner_clamp_f_outer": None}
            if version >= 1.3
            else {"inner_clamp_r_inner": None, "inner_clamp_r_outer": None}
        )
        restored = DescrptDPA4.deserialize(plain).cpu().eval()
        assert restored.serialize()["@version"] == DescrptDPA4.LATEST_VERSION
        coord, atype, nlist = (torch.from_numpy(value) for value in make_inputs())
        expected = descriptor(coord, atype, nlist)[0]
        isolated = descriptor(coord, atype, torch.full_like(nlist, -1))[0]
        assert not torch.allclose(expected, isolated)
        assert torch.equal(restored(coord, atype, nlist)[0], expected)

    def test_pre_spin_record_preserves_the_radial_convention(self) -> None:
        """A fractional edge envelope distinguishes versions 1.0 and 1.1."""
        data = make_descriptor().serialize()
        distance = torch.tensor([[2.0]], dtype=torch.float64)
        for version, floor in ((1.0, 1.0e-7), (1.1, 0.25)):
            data["@version"] = version
            descriptor = DescrptDPA4.deserialize(data).cpu().eval()
            assert (descriptor.serialize()["@version"] < 1.1) == (version < 1.1)
            assert descriptor._density_floor(descriptor.rcut) == floor
            envelope = descriptor.edge_envelope(distance)
            assert 0.0 < envelope.item() < 1.0
            edge = EdgeCache(
                src=torch.tensor([1]),
                dst=torch.tensor([0]),
                edge_vec=distance.new_tensor([[2.0, 0.0, 0.0]]),
                edge_len=distance,
                edge_rbf=descriptor.radial_basis(distance),
                edge_env=envelope,
                edge_type_feat=None,
                deg=None,
                inv_sqrt_deg=None,
            )
            features = descriptor._cutoff_features(edge, torch.tensor([0, 1]), None)
            _, radial = features[descriptor.rcut]
            expected = descriptor.radial_embedding(edge.edge_rbf)
            if version == 1.1:
                expected = expected * envelope
            assert torch.equal(radial.reshape_as(expected), expected)

    @pytest.mark.parametrize(
        ("options", "field"),
        [
            ({"n_blocks": -1}, "n_blocks"),
            ({"grid_branch": [0, 1.9, -0.3]}, "grid_branch"),
            ({"readout_layers": 1.8}, "readout_layers"),
            ({"l_schedule": [1.9]}, "l_schedule"),
            ({"mlp_bias": "False"}, "mlp_bias"),
            ({"type_map": ["H", "O"], "contact_clamp": 0.75}, "type_map"),
            ({"eps": 0.0}, "eps"),
            ({"eps": np.inf}, "eps"),
            ({"eps": 1e-30, "precision": "float32"}, "eps"),
            ({"basis_type": "bessel/"}, "basis_type"),
            ({"mixing_layers": [1, 1.5]}, "mixing_layers"),
            ({"ffn_blocks": True}, "ffn_blocks"),
            ({"kmax": 4, "lmax": 3}, "kmax"),
            ({"l_schedule": [2, 2], "m_schedule": [3, 1]}, "m_schedule"),
            ({"l_schedule": [2, 3], "full_attn_res": "independent"}, "l_schedule"),
            ({"sandwich_norm": [True, False]}, "sandwich_norm"),
            ({"env_exp": [7]}, "env_exp"),
            ({"mixing_layers": [1, 2, 3]}, "mixing_layers"),
            ({"readout_kmax": -1}, "readout_kmax"),
            ({"full_attn_res": "depth"}, "full_attn_res"),
            *[
                ({"density_floor": floor}, "density_floor")
                for floor in (0.0, -1.0, np.inf, np.nan)
            ],
        ],
    )
    def test_invalid_options(self, options: dict, field: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_descriptor(**options)

    @pytest.mark.parametrize(
        ("key", "value", "reason"),
        [
            ("@class", "NotDescriptor", "Invalid class"),
            ("type", "se_e2_a", "Invalid type"),
        ],
    )
    def test_invalid_record_tag(self, key: str, value: str, reason: str) -> None:
        data = make_descriptor().serialize()
        data[key] = value
        with pytest.raises(ValueError, match=reason):
            DescrptDPA4.deserialize(data)
