# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 descriptor contracts, geometric symmetries and serialization."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
    EdgeCache,
)

from .....cases.data.cluster import (
    make_inputs,
)
from .....cases.models.dpa4 import (
    jitter_zero_arrays,
)


def make_descriptor(**overrides) -> DescrptDPA4:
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
    return DescrptDPA4(**kwargs)


class TestDescrptDPA4:
    def test_shapes_and_interface(self) -> None:
        dd = make_descriptor()
        coord, atype, nlist = make_inputs()
        nf, nloc = atype.shape
        out = dd.call(coord.reshape(nf, -1), atype, nlist, mapping=None)
        assert out[0].shape == (nf, nloc, dd.get_dim_out())
        # rot_mat, g2, h2 and sw
        assert out[1:] == (None, None, None, None)
        assert np.isfinite(np.asarray(out[0])).all()
        data = dd.serialize()
        assert data["type"] == "SeZM"
        restored = DescrptDPA4.deserialize(data)
        actual = restored.call(coord.reshape(nf, -1), atype, nlist)[0]
        np.testing.assert_array_equal(out[0], actual)

    def test_random_gamma_inference_deterministic(self) -> None:
        """Evaluation uses a fixed local rotation even with training augmentation enabled."""
        data = make_descriptor(random_gamma=True).serialize()
        dd = DescrptDPA4.deserialize(
            jitter_zero_arrays(data, np.random.default_rng(99))
        )
        coord, atype, nlist = make_inputs()
        nf = atype.shape[0]
        out1 = np.asarray(dd.call(coord.reshape(nf, -1), atype, nlist)[0])
        out2 = np.asarray(dd.call(coord.reshape(nf, -1), atype, nlist)[0])
        np.testing.assert_array_equal(out1, out2)

    @pytest.mark.parametrize("so3_grid", [False, True])
    def test_geometric_symmetries_and_padding(self, so3_grid: bool) -> None:
        """Check invariance on a descriptor with nonzero message projections."""
        descriptor = make_descriptor(
            message_node_so3=so3_grid,
            ffn_so3_grid=so3_grid,
            n_focus=2 if so3_grid else 1,
        )
        data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(99))
        dd = DescrptDPA4.deserialize(data)
        coord, atype, nlist = make_inputs()
        nf, nloc = atype.shape
        flat = coord.reshape(nf, -1)
        expected = dd.call(flat, atype, nlist)[0]
        isolated = dd.call(flat, atype, np.full_like(nlist, -1))[0]
        assert np.max(np.abs(expected - isolated)) > 1e-6

        perm = np.random.default_rng(11).permutation(nloc)
        inverse = np.argsort(perm)
        neighbors = nlist[:, perm]
        remapped = np.where(neighbors >= 0, inverse[neighbors], -1)
        permuted = dd.call(coord[:, perm].reshape(nf, -1), atype[:, perm], remapped)[0]
        np.testing.assert_allclose(permuted, expected[:, perm], rtol=1e-10, atol=1e-12)

        rotation, _ = np.linalg.qr(np.random.default_rng(13).normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        rotated = dd.call((coord @ rotation.T).reshape(nf, -1), atype, nlist)[0]
        np.testing.assert_allclose(rotated, expected, rtol=1e-10, atol=1e-12)

        order = np.random.default_rng(7).permutation(nlist.shape[-1])
        shuffled = dd.call(flat, atype, nlist[:, :, order])[0]
        np.testing.assert_allclose(shuffled, expected, rtol=1e-10, atol=1e-12)
        padded = np.pad(nlist, ((0, 0), (0, 0), (0, 1)), constant_values=-1)
        np.testing.assert_allclose(
            dd.call(flat, atype, padded)[0], expected, rtol=1e-12, atol=1e-14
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
        descriptor = make_descriptor(**overrides)
        data = descriptor.serialize()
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
        dd = DescrptDPA4.deserialize(
            jitter_zero_arrays(data, np.random.default_rng(99))
        )
        coord, atype, nlist = make_inputs()
        nf, nloc = atype.shape
        out1 = np.asarray(dd.call(coord.reshape(nf, -1), atype, nlist)[0])
        assert out1.shape == (nf, nloc, dd.get_dim_out())
        assert np.isfinite(out1).all()
        dd2 = DescrptDPA4.deserialize(dd.serialize())
        out2 = np.asarray(dd2.call(coord.reshape(nf, -1), atype, nlist)[0])
        np.testing.assert_array_equal(out1, out2)

    @pytest.mark.parametrize("version", [1.2, 1.3])  # @version of the record
    def test_records_with_the_retired_window_options_load(self, version: float) -> None:
        """Removing null window fields preserves the geometry-dependent readout."""
        descriptor = DescrptDPA4.deserialize(
            jitter_zero_arrays(make_descriptor().serialize(), np.random.default_rng(88))
        )
        plain = descriptor.serialize()
        plain["@version"] = version
        plain["config"].update(
            {"inner_clamp_f_inner": None, "inner_clamp_f_outer": None}
            if version >= 1.3
            else {"inner_clamp_r_inner": None, "inner_clamp_r_outer": None}
        )
        restored = DescrptDPA4.deserialize(plain)
        assert restored.serialize()["@version"] == DescrptDPA4.LATEST_VERSION
        coord, atype, nlist = make_inputs()
        nf = atype.shape[0]
        expected = descriptor.call(coord.reshape(nf, -1), atype, nlist)[0]
        isolated = descriptor.call(
            coord.reshape(nf, -1), atype, np.full_like(nlist, -1)
        )[0]
        assert not np.allclose(expected, isolated)
        actual = restored.call(coord.reshape(nf, -1), atype, nlist)[0]
        np.testing.assert_array_equal(actual, expected)

    def test_pre_spin_record_preserves_the_radial_convention(self) -> None:
        """A fractional edge envelope distinguishes versions 1.0 and 1.1."""
        data = make_descriptor().serialize()
        distance = np.array([[2.0]])
        for version, floor in ((1.0, 1.0e-7), (1.1, 0.25)):
            data["@version"] = version
            descriptor = DescrptDPA4.deserialize(data)
            assert (descriptor.serialize()["@version"] < 1.1) == (version < 1.1)
            assert descriptor._density_floor(descriptor.rcut) == floor
            envelope = descriptor.edge_envelope(distance)
            assert 0.0 < envelope.item() < 1.0
            edge = EdgeCache(
                src=np.array([1]),
                dst=np.array([0]),
                edge_vec=np.array([[2.0, 0.0, 0.0]]),
                edge_len=distance,
                edge_rbf=descriptor.radial_basis(distance),
                edge_env=envelope,
                edge_type_feat=None,
                deg=None,
                inv_sqrt_deg=None,
            )
            features = descriptor._cutoff_features(edge, np.array([0, 1]), None)
            _, radial = features[descriptor.rcut]
            expected = descriptor.radial_embedding(edge.edge_rbf)
            if version == 1.1:
                expected = expected * envelope
            np.testing.assert_array_equal(radial.reshape(expected.shape), expected)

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

    def test_dpa4_nn_does_not_import_torch(self) -> None:
        """Importing the dpmodel DPA4 modules never pulls in PyTorch."""
        import json
        import subprocess
        import sys

        code = """
import importlib
import json
import pkgutil
import sys

sys.path[:] = json.loads(sys.argv[1])
from deepmd.dpmodel.descriptor import dpa4_nn
for module in pkgutil.iter_modules(dpa4_nn.__path__, dpa4_nn.__name__ + "."):
    importlib.import_module(module.name)
import deepmd.dpmodel.descriptor.dpa4
import deepmd.dpmodel.fitting.dpa4_ener
assert "torch" not in sys.modules
"""
        subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", code, json.dumps(sys.path)],
            check=True,
        )
