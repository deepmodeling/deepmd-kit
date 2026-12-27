# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 descriptor contracts, geometric symmetries and serialization."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)
from .case_dpa4 import (
    make_inputs,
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
        # standard descriptor surface
        assert dd.get_rcut() == 4.0
        assert dd.get_rcut_smth() == 4.0
        assert dd.get_sel() == [8]
        assert dd.get_nsel() == 8
        assert dd.get_ntypes() == 3
        assert dd.get_type_map() == []
        assert dd.get_dim_out() == 16
        assert dd.get_dim_emb() == 16
        assert dd.mixed_types() is True
        assert dd.has_message_passing() is True
        assert dd.need_sorted_nlist_for_lower() is False
        assert dd.get_env_protection() == dd.eps

        data = dd.serialize()
        assert data["type"] == "SeZM"
        restored = DescrptDPA4.deserialize(data)
        actual = restored.call(coord.reshape(nf, -1), atype, nlist)[0]
        np.testing.assert_array_equal(out[0], actual)

    def test_random_gamma_inference_deterministic(self) -> None:
        """The dpmodel backend never applies the random local-Z roll, even when configured.

        ``random_gamma`` is a training-only augmentation gated by the
        ``_in_training_mode`` runtime hook; dpmodel has no training mode, so
        the hook is ``False`` and two calls of a ``random_gamma=True``
        descriptor are bit-identical (the pt_expt twin's train-mode
        behavior is pinned in
        ``source/tests/pt_expt/descriptor/test_dpa4.py::test_random_gamma_train_eval_gate``).
        """
        dd = make_descriptor(random_gamma=True)
        assert dd._in_training_mode() is False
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
            pytest.param({"message_node_so3": True}, id="message_node_so3"),
            pytest.param({"ffn_so3_grid": True}, id="ffn_so3_grid"),
            pytest.param(
                {"message_node_so3": True, "ffn_so3_grid": True, "n_focus": 2},
                id="so3_message_and_ffn",
            ),
        ],
    )
    def test_supported_feature_roundtrip(self, overrides) -> None:
        data = make_descriptor(**overrides).serialize()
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

    @pytest.mark.parametrize("enabled", [False, True])
    def test_training_amp_policy_survives_serialization(self, enabled: bool) -> None:
        """Backend conversion preserves the configured training precision."""
        descriptor = make_descriptor(use_amp=enabled)
        assert descriptor.use_amp is enabled
        restored = DescrptDPA4.deserialize(descriptor.serialize())
        assert restored.use_amp is enabled

    @pytest.mark.parametrize("version", [1.2, 1.3])  # @version of the record
    def test_records_with_the_retired_window_options_load(self, version) -> None:
        """A record of an earlier release loads without its window options.

        The options of the retired bridging window are dropped, and the record
        computes the same function under the latest version.
        """
        descriptor = make_descriptor()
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
        actual = restored.call(coord.reshape(nf, -1), atype, nlist)[0]
        np.testing.assert_array_equal(actual, expected)

    def test_pre_spin_versions_keep_their_own_tag(self) -> None:
        """Version 1.0 predates the spin route and the 1.1 forward math.

        Promoting it would silently switch ``deg_norm_floor`` and the radial
        envelope, so a payload below 1.1 is left exactly as it was written.
        """
        data = make_descriptor().serialize()
        data["@version"] = 1.0
        assert DescrptDPA4.deserialize(data).version == 1.0

    def test_value_errors(self) -> None:
        with pytest.raises(ValueError):  # kmax must be <= lmax
            make_descriptor(kmax=4, lmax=3)
        with pytest.raises(ValueError):  # m_schedule entries must be <= l_schedule
            make_descriptor(l_schedule=[2, 2], m_schedule=[3, 1])
        with pytest.raises(ValueError):  # a rising l_schedule needs no attn res
            make_descriptor(l_schedule=[2, 3], full_attn_res="independent")
        with pytest.raises(ValueError):  # sandwich_norm must have length 4
            make_descriptor(sandwich_norm=[True, False])
        with pytest.raises(ValueError):  # env_exp must have length 2
            make_descriptor(env_exp=[7])
        for floor in (0.0, -1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="density_floor"):  # positive, finite
                make_descriptor(density_floor=floor)
        with pytest.raises(ValueError, match="mixing_layers"):  # one entry per block
            make_descriptor(mixing_layers=[1, 2, 3])
        with pytest.raises(ValueError, match="readout_kmax"):  # non-negative
            make_descriptor(readout_kmax=-1)
        with pytest.raises(ValueError):  # attn res mode token
            make_descriptor(full_attn_res="depth")
        with pytest.raises(ValueError):  # wrong class tag
            DescrptDPA4.deserialize({"@class": "NotDescriptor", "type": "SeZM"})
        with pytest.raises(ValueError):  # wrong type tag
            DescrptDPA4.deserialize({"@class": "Descriptor", "type": "se_e2_a"})

    def test_dpa4_nn_does_not_import_torch(self) -> None:
        """Importing the dpmodel DPA4 modules never pulls in PyTorch."""
        import subprocess
        import sys

        code = (
            "import sys; "
            "import deepmd.dpmodel.descriptor.dpa4_nn.indexing, "
            "deepmd.dpmodel.descriptor.dpa4_nn.utils, "
            "deepmd.dpmodel.descriptor.dpa4_nn.norm, "
            "deepmd.dpmodel.descriptor.dpa4_nn.radial, "
            "deepmd.dpmodel.descriptor.dpa4_nn.so3, "
            "deepmd.dpmodel.descriptor.dpa4_nn.activation, "
            "deepmd.dpmodel.descriptor.dpa4_nn.wignerd, "
            "deepmd.dpmodel.descriptor.dpa4_nn.projection, "
            "deepmd.dpmodel.descriptor.dpa4_nn.grid_net, "
            "deepmd.dpmodel.descriptor.dpa4_nn.so2, "
            "deepmd.dpmodel.descriptor.dpa4_nn.attention, "
            "deepmd.dpmodel.descriptor.dpa4_nn.edge_cache, "
            "deepmd.dpmodel.descriptor.dpa4_nn.embedding, "
            "deepmd.dpmodel.descriptor.dpa4_nn.ffn, "
            "deepmd.dpmodel.descriptor.dpa4_nn.block, "
            "deepmd.dpmodel.descriptor.dpa4, "
            "deepmd.dpmodel.fitting.dpa4_ener; "
            "print('torch' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "False"
