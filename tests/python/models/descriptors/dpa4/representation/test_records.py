# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    EdgeCache,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from tests.cases.data.cluster import (
    make_inputs,
)
from tests.cases.data.neighbor_lists import (
    DPA4Frame,
)
from tests.cases.model_inputs.dpa4 import (
    message_sensitive_descriptor,
)
from tests.python.models.descriptors.dpa4.representation.inputs import (
    active_descriptor,
    excluded_descriptor,
    make_descriptor,
    scheduled_descriptor,
)


class TestExcludedPairs:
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
        descriptor = message_sensitive_descriptor(excluded_descriptor(**overrides))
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
        descriptor = message_sensitive_descriptor(excluded_descriptor(), seed=88)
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
        data = excluded_descriptor().serialize()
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
            excluded_descriptor(**options)

    @pytest.mark.parametrize(
        ("key", "value", "reason"),
        [
            ("@class", "NotDescriptor", "Invalid class"),
            ("type", "se_e2_a", "Invalid type"),
        ],
    )
    def test_invalid_record_tag(self, key: str, value: str, reason: str) -> None:
        data = excluded_descriptor().serialize()
        data[key] = value
        with pytest.raises(ValueError, match=reason):
            DescrptDPA4.deserialize(data)


# Descriptor options of DPA4.5, alone and combined with the configurations
# that inversion symmetry reaches through its own code paths.
DPA45_OPTIONS = [
    pytest.param({"l_schedule": [1, 2], "so3_readout": "glu"}, id="rising_l_schedule"),
    pytest.param({"density_floor": 8.0}, id="density_floor"),
    pytest.param({"mixing_layers": [1, 3]}, id="mixing_schedule"),
    pytest.param({"ffn_blocks": [1, 2]}, id="ffn_block_schedule"),
    pytest.param({"readout_norm": True, "so3_readout": "glu"}, id="readout_norm"),
    pytest.param({"rcut": [1.6, 2.2]}, id="block_cutoffs"),
    pytest.param(
        {"kmax": 0, "readout_kmax": 1, "so3_readout": "mlp", "ffn_so3_grid": True},
        id="readout_kmax",
    ),
    pytest.param({"parity": True}, id="o3"),
    pytest.param({"parity": True, "use_env_seed": False}, id="o3_no_env_seed"),
    pytest.param({"parity": True, "ffn_so3_grid": True, "kmax": 1}, id="o3_ffn_so3"),
    pytest.param(
        {"parity": True, "so3_readout": "mlp", "readout_layers": 2}, id="o3_readout"
    ),
    pytest.param({"parity": True, "node_wise_so3": True}, id="o3_node_wise_so3"),
    pytest.param({"parity": True, "message_node_so3": True}, id="o3_message_so3"),
    pytest.param(
        {"parity": True, "l_schedule": [1, 2], "extra_node_l": 1}, id="o3_extra_node_l"
    ),
    pytest.param(
        {"parity": True, "edge_cartesian": True, "l_schedule": [1, 2]},
        id="o3_edge_cartesian",
    ),
    pytest.param(
        {"parity": True, "node_cartesian": "default:2", "l_schedule": [1, 2]},
        id="o3_node_cartesian",
    ),
]


class TestDescrptDPA4(DPA4Frame):
    @pytest.mark.parametrize(
        ("use_env_seed", "use_mapping"), [(True, True), (False, False)]
    )
    def test_roundtrip(self, use_env_seed: bool, use_mapping: bool) -> None:
        dd0 = active_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            use_env_seed=use_env_seed,
        ).to(self.device)
        self._assert_roundtrip(
            dd0, use_mapping, f"use_env_seed={use_env_seed} use_mapping={use_mapping}"
        )

    @pytest.mark.parametrize("options", DPA45_OPTIONS)
    def test_option_roundtrip(self, options: dict) -> None:
        """The saved block schedule reproduces the geometry-dependent features."""
        options = {"rcut": self.rcut, **options}
        dd0 = active_descriptor(self.nt, self.sel_mix, **options).to(self.device)
        config = dd0.serialize()["config"]
        for key, value in options.items():
            assert config[key] == value, key
        if "mixing_layers" in options:
            assert [len(block.so2_conv.so2_linears) for block in dd0.blocks] == options[
                "mixing_layers"
            ]
        if "readout_layers" in options:
            assert len(dd0.readout_pre_layers) + 1 == options["readout_layers"]
        if "use_env_seed" in options:
            assert (dd0.env_seed_embedding is not None) is options["use_env_seed"]
        if "readout_norm" in options:
            assert (dd0.readout_norm is not None) is options["readout_norm"]
        self._assert_roundtrip(dd0, True, str(options))

    def test_environment_seed_width_is_independent_of_node_width(self) -> None:
        """The environment seed keeps its FiLM output width with a narrower edge MLP."""
        descriptor = active_descriptor(
            self.nt, self.sel_mix, self.rcut, channels=48, env_seed_embed_dim=32
        ).to(self.device)
        seed = descriptor.env_seed_embedding
        assert (seed.embed_dim, seed.type_dim, seed.hidden_dim) == (32, 8, 64)
        assert seed.output_proj.w.shape[-1] == 96
        self._assert_roundtrip(descriptor, True, "independent environment seed width")

    @pytest.mark.parametrize("native", [False, True])  # native spin or not
    def test_record_without_parity_follows_native_spin(self, native: bool) -> None:
        """A record written before ``parity`` existed preserves inversion with spin."""
        dd0 = make_descriptor(
            self.nt, self.sel_mix, self.rcut, use_spin=[True, False] if native else None
        )
        record = dd0.serialize()
        record["config"].pop("parity")
        assert DescrptDPA4.deserialize(record).parity == native

    def _assert_roundtrip(
        self, dd0: DescrptDPA4, use_mapping: bool, err_msg: str
    ) -> None:
        """Check that the saved descriptor reproduces the same features."""
        inputs = self.inputs()
        if not use_mapping:
            # A local-only list needs no extension or owner indices.
            coord, atype, nlist, _ = inputs
            inputs = (
                coord[:, : self.nloc * 3],
                atype[:, : self.nloc],
                nlist.masked_fill(nlist >= self.nloc, -1),
            )
        expected = dd0(*inputs)[0]
        restored = DescrptDPA4.deserialize(dd0.serialize()).to(self.device)
        torch.testing.assert_close(
            restored(*inputs)[0], expected, rtol=1e-12, atol=1e-14, msg=err_msg
        )


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("radial_embedding.net.0.matrix", r"RadialMLP.*0\.matrix"),
        ("blocks.0.so2_conv.adamw_attn_logit_w", "SO2Convolution.*adamw_attn_logit_w"),
    ],
)
def test_descriptor_requires_configured_weights(key: str, reason: str) -> None:
    """Every active projection must restore its trained weights."""
    data = scheduled_descriptor(n_atten_head=1).serialize()
    del data["@variables"][key]
    with pytest.raises(ValueError, match=reason):
        DescrptDPA4.deserialize(data)


@pytest.mark.parametrize(
    ("key", "shape"),
    [
        ("film_scale_strength_log", (16,)),
        ("env_seed_embedding.rbf_proj_layer1.matrix", (1, 32)),
        ("radial_embedding.net.0.matrix", (1, 16)),
        ("blocks.0.adam_ffn_layer_scales.0", (1,)),
        ("blocks.0.so2_conv.so2_linears.0.weight_m.0", (64, 32)),
        ("blocks.0.so2_conv.adamw_attn_logit_w", (1, 1, 1)),
        ("blocks.0.so2_conv.node_wise_grid_product.frame_expand.weight", (3, 1, 48)),
    ],
)
def test_descriptor_rejects_inconsistent_weight_shapes(
    key: str, shape: tuple[int, ...]
) -> None:
    """Broadcasting and reshaping must not redefine a configured projection."""
    data = scheduled_descriptor(
        n_atten_head=1, layer_scale=True, node_wise_so3=True
    ).serialize()
    data["@variables"][key] = np.zeros(shape)
    with pytest.raises(ValueError, match="must have shape"):
        DescrptDPA4.deserialize(data)
