# SPDX-License-Identifier: LGPL-3.0-or-later

from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DPDescrptDPA1
from deepmd.dpmodel.neighbor.graph import (
    from_dense_quartet,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
    _dense_pair_types,
    _env_mat,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    PRECISION_DICT,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
    get_tols,
)
from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    export_save_load_and_compare,
    make_descriptor_dynamic_shapes,
)


def test_strip_virtual_neighbor_matches_explicit_padding() -> None:
    """Torch strip-mode pair arithmetic uses the reserved padding type."""
    device = env.DEVICE
    descriptor = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[2, 2],
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        tebd_dim=2,
        tebd_input_mode="strip",
        type_one_side=False,
        seed=GLOBAL_SEED,
    ).to(device)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float64,
        device=device,
    )
    nlist = torch.tensor(
        [[[1, 2, -1, -1], [0, 2, -1, -1]]],
        dtype=torch.long,
        device=device,
    )

    virtual = torch.tensor([[0, 1, -1]], dtype=torch.long, device=device)
    # The fused strip path uses the same padding row for virtual neighbors.
    center, neighbor = _dense_pair_types(virtual, nlist[:, :, :2])
    actual_index = descriptor.se_atten.strip_type_index(center, neighbor, 3)
    torch.testing.assert_close(
        actual_index,
        torch.tensor([[1, 2], [3, 5]], dtype=torch.long, device=device),
    )

    actual = descriptor(coord, virtual, nlist)
    expected = descriptor(
        coord,
        torch.tensor([[0, 1, 2]], dtype=torch.long, device=device),
        nlist,
    )

    for actual_value, expected_value in zip(actual, expected, strict=True):
        if actual_value is not None:
            torch.testing.assert_close(actual_value, expected_value)


def test_fused_env_prologue_clamps_virtual_center_statistics() -> None:
    """Compressed/Triton routes sanitize centers before real-only stats."""
    device = env.DEVICE
    descriptor = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[2, 2],
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        tebd_dim=2,
        tebd_input_mode="strip",
        type_one_side=True,
        seed=GLOBAL_SEED,
    ).to(device)
    descriptor.eval()
    descriptor.se_atten.mean[0, :, :] = 0.25
    descriptor.se_atten.mean[1, :, :] = -0.5
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float64,
        device=device,
    )
    nlist = torch.tensor([[[1, 2, -1, -1]]], dtype=torch.long, device=device)
    virtual_atype = torch.tensor([[-1, 1, 0]], dtype=torch.long, device=device)
    real_atype = torch.tensor([[0, 1, 0]], dtype=torch.long, device=device)

    expected = _env_mat(
        descriptor.se_atten, coord, real_atype, nlist, use_triton=False
    ).rr
    captured_center_types = []

    def fused_env_mat_stub(
        coord_ext,
        nlist_arg,
        center_types,
        mean,
        stddev,
        rcut,
        rcut_smth,
        **kwargs,
    ):
        """Mirror the dense result while exposing the fused center-type input."""
        captured_center_types.append(center_types.clone())
        return descriptor.se_atten.env_mat.call(
            coord_ext, real_atype, nlist_arg, mean, stddev
        )

    with patch(
        "deepmd.pt_expt.descriptor.dpa1._env_mat_triton",
        side_effect=fused_env_mat_stub,
    ):
        actual = _env_mat(
            descriptor.se_atten, coord, virtual_atype, nlist, use_triton=True
        ).rr

    assert len(captured_center_types) == 1
    torch.testing.assert_close(
        captured_center_types[0],
        torch.zeros((1, 1), dtype=torch.long, device=device),
    )
    torch.testing.assert_close(actual, expected)


class TestDescrptDPA1(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

    @pytest.mark.parametrize("trainable", [True, False])
    def test_degree_gain_preserves_trainable_after_deserialization(
        self, trainable: bool
    ) -> None:
        descriptor = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            lmax=4,
            attn_layer=0,
            precision="float64",
            seed=GLOBAL_SEED,
            trainable=trainable,
        )
        restored = DescrptDPA1.deserialize(descriptor.serialize())
        key = "se_atten.adam_degree_gain_raw"
        assert key in dict(descriptor.named_parameters())
        assert key in dict(restored.named_parameters())
        assert restored.se_atten.trainable is trainable
        assert dict(restored.named_parameters())[key].requires_grad is trainable
        assert all(
            parameter.requires_grad is trainable for parameter in restored.parameters()
        )
        torch.testing.assert_close(
            dict(restored.named_parameters())[key],
            dict(descriptor.named_parameters())[key],
        )

    @pytest.mark.parametrize(
        ("resnet_dt", "smooth", "one_side", "mode", "econf"),
        [
            (False, True, False, "concat", False),
            (True, False, True, "concat", True),
            (True, True, False, "concat", True),
            (False, False, True, "concat", False),
            (True, True, True, "strip", False),
            (False, True, False, "strip", True),
            (True, False, False, "strip", False),
            (False, False, True, "strip", True),
        ],
    )
    def test_consistency(
        self,
        resnet_dt: bool,
        smooth: bool,
        one_side: bool,
        mode: str,
        econf: bool,
    ) -> None:
        prec = "float64"
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        err_msg = f"{resnet_dt=} {smooth=} {one_side=} {mode=} {econf=}"

        dd0 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            precision=prec,
            resnet_dt=resnet_dt,
            smooth_type_embedding=smooth,
            type_one_side=one_side,
            tebd_input_mode=mode,
            use_econf_tebd=econf,
            type_map=["O", "H"] if econf else None,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)
        rd0, _, _, _, _ = dd0(
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=int, device=self.device),
            torch.tensor(self.nlist, dtype=int, device=self.device),
        )
        # serialization round-trip
        dd1 = DescrptDPA1.deserialize(dd0.serialize())
        rd1, _, _, _, _ = dd1(
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=int, device=self.device),
            torch.tensor(self.nlist, dtype=int, device=self.device),
        )
        np.testing.assert_allclose(
            rd0.detach().cpu().numpy(),
            rd1.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
            err_msg=err_msg,
        )
        # dp impl
        dd2 = DPDescrptDPA1.deserialize(dd0.serialize())
        rd2, _, _, _, _ = dd2.call(
            self.coord_ext,
            self.atype_ext,
            self.nlist,
        )
        np.testing.assert_allclose(
            rd0.detach().cpu().numpy(),
            rd2,
            rtol=rtol,
            atol=atol,
            err_msg=err_msg,
        )

    @pytest.mark.parametrize(
        ("resnet_dt", "prec", "excl_types"),
        [
            (False, "float64", []),
            (True, "float64", [(0, 1)]),
            (False, "float32", [(0, 1)]),
            (True, "float32", []),
        ],
    )
    def test_exportable(
        self, resnet_dt: bool, prec: str, excl_types: list[tuple[int, int]]
    ) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        dd0 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            precision=prec,
            resnet_dt=resnet_dt,
            exclude_types=excl_types,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)
        dd0 = dd0.eval()
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)
        # An explicit neighbor list preserves slot order with or without
        # the ghost mapping. Both signatures support export.
        torch.export.export(dd0, (coord_ext, atype_ext, nlist))
        mapping = torch.tensor(self.mapping, dtype=int, device=self.device)
        torch.export.export(dd0, (coord_ext, atype_ext, nlist, mapping))

    def test_type_compression_with_empty_slots(self) -> None:
        """Half precision must keep the attention direction finite on empty slots."""
        descriptor = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            neuron=[4, 8],
            axis_neuron=2,
            tebd_input_mode="strip",
            attn=4,
            attn_layer=2,
            precision="float16",
            seed=GLOBAL_SEED,
        ).to(self.device)
        descriptor.enable_compression(0.5)
        assert not descriptor.uses_graph_lower()
        result = descriptor(
            torch.as_tensor(self.coord_ext, device=self.device),
            torch.as_tensor(self.atype_ext, device=self.device),
            torch.as_tensor(self.nlist, device=self.device),
        )
        assert torch.isfinite(result[0]).all()

    @pytest.mark.parametrize("prec", ["float64", "float32"])  # precision
    def test_compressed_forward(self, prec) -> None:
        from deepmd.pt_expt.runtime.cxx_op import (
            ENABLE_CUSTOMIZED_OP,
        )

        if not ENABLE_CUSTOMIZED_OP:
            pytest.skip("Custom OP library not built")
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        # float32 tabulation error grows with embedding-net output magnitude;
        # bias init N(0,1) (matching pt) widens the range vs. the earlier
        # Glorot bias init, observed max-abs diff ~3.2e-5 — set 4e-5 with
        # ~25% headroom over the measured value.
        atol = 4e-5 if prec == "float32" else 1e-10
        dd0 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            precision=prec,
            tebd_input_mode="strip",
            attn_layer=0,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)

        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        mapping = torch.as_tensor(self.mapping, device=self.device)
        graph = from_dense_quartet(
            coord_ext.view(self.nf, self.nall, 3), nlist, mapping
        )
        atype = atype_ext[:, : self.nloc].reshape(-1)
        types = dd0.type_embedding.call()
        reference = dd0.call_graph(graph, atype, types).invariant
        rd0, _, _, _, _ = dd0(coord_ext, atype_ext, nlist)
        # enable compression and forward again
        dd0.enable_compression(0.5)
        dd0.train()
        with (
            patch(
                "deepmd.pt_expt.descriptor.dpa1.triton_infer_level",
                return_value=1,
            ),
            patch("deepmd.pt_expt.descriptor.dpa1._env_mat_triton") as env_mat_triton,
        ):
            rd1, _, _, _, _ = dd0(coord_ext, atype_ext, nlist)
        env_mat_triton.assert_not_called()

        assert dd0.uses_graph_lower()
        actual = dd0.call_graph(graph, atype, types).invariant
        torch.testing.assert_close(actual, reference, rtol=atol, atol=atol)
        # The geometric output must depend on the table even in the absence
        # of a fused graph operator. The concatenated type features remain.
        with torch.no_grad():
            dd0.compress_data[0].zero_()
            zeroed = dd0.call_graph(graph, atype, types).invariant
        width = dd0.se_atten.neuron[-1] * dd0.se_atten.axis_neuron
        assert torch.count_nonzero(zeroed[:, :width]) == 0

        assert rd0.shape == rd1.shape
        np.testing.assert_allclose(
            rd0.detach().cpu().numpy(),
            rd1.detach().cpu().numpy(),
            atol=atol,
        )

    @pytest.mark.parametrize("prec", ["float64"])  # precision
    def test_make_fx(self, prec) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        dd0 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            precision=prec,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)
        dd0 = dd0.eval()
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        def fn(coord_ext, atype_ext, nlist):
            coord_ext = coord_ext.detach().requires_grad_(True)
            rd = dd0(coord_ext, atype_ext, nlist)[0]
            grad = torch.autograd.grad(rd.sum(), coord_ext, create_graph=False)[0]
            return rd, grad

        rd_eager, grad_eager = fn(coord_ext, atype_ext, nlist)
        traced = make_fx(fn)(coord_ext, atype_ext, nlist)
        rd_traced, grad_traced = traced(coord_ext, atype_ext, nlist)
        np.testing.assert_allclose(
            rd_eager.detach().cpu().numpy(),
            rd_traced.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            grad_eager.detach().cpu().numpy(),
            grad_traced.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
        )

        # --- symbolic trace + export + .pte round-trip ---
        dynamic_shapes = make_descriptor_dynamic_shapes(has_mapping=False)
        inputs = (coord_ext, atype_ext, nlist)
        export_save_load_and_compare(
            fn,
            inputs,
            (rd_eager, grad_eager),
            dynamic_shapes,
            rtol=rtol,
            atol=atol,
        )

    @pytest.mark.parametrize(
        ("attn_layer", "mode", "smooth", "excl_types"),
        [
            (0, "concat", True, []),
            (0, "strip", True, [(0, 1)]),
            (2, "concat", False, [(0, 1)]),
            (2, "concat", True, []),
            (2, "strip", True, [(0, 1)]),
            (2, "strip", False, []),
        ],
    )
    def test_make_fx_graph(
        self,
        attn_layer: int,
        mode: str,
        smooth: bool,
        excl_types: list[tuple[int, int]],
    ) -> None:
        """Trace each neighborhood and its coordinate gradient with pair masks."""
        prec = "float64"
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(rng.normal(size=(self.nt, nnei, 4)))

        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        dd0 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=attn_layer,
            tebd_input_mode=mode,
            attn_dotr=True,
            smooth_type_embedding=smooth,
            precision=prec,
            exclude_types=excl_types,
            seed=GLOBAL_SEED,
        ).to(self.device)
        assert dd0.get_numb_attn_layer() == attn_layer
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)
        dd0 = dd0.eval()
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)
        mapping = torch.tensor(self.mapping, dtype=int, device=self.device)

        def fn(
            coord_ext: torch.Tensor,
            atype_ext: torch.Tensor,
            nlist: torch.Tensor,
            mapping: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            coord_ext = coord_ext.detach().requires_grad_(True)
            dense = dd0(coord_ext, atype_ext, nlist, mapping)[0]
            dense_grad = torch.autograd.grad(dense.sum(), coord_ext)[0]
            graph = from_dense_quartet(
                coord_ext.view(self.nf, self.nall, 3), nlist, mapping, compact=False
            )
            rd = dd0.call_graph(
                graph,
                atype_ext[:, : self.nloc].reshape(-1),
                type_embedding=dd0.type_embedding.call(),
                static_nnei=nnei,
            ).invariant
            grad = torch.autograd.grad(rd.sum(), coord_ext)[0]
            return dense, dense_grad, rd, grad

        inputs = coord_ext, atype_ext, nlist, mapping
        expected = fn(*inputs)
        traced = make_fx(fn)(*inputs)
        torch.testing.assert_close(traced(*inputs), expected, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("shared_level", [0, 1])  # sharing level
    def test_share_params(self, shared_level) -> None:
        """share_params level 0: share all; level 1: share type_embedding only."""
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg0 = rng.normal(size=(self.nt, nnei, 4))
        dstd0 = 0.1 + np.abs(rng.normal(size=(self.nt, nnei, 4)))

        dd0 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd1 = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            seed=GLOBAL_SEED + 1,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg0, dtype=torch.float64, device=self.device)
        dd0.se_atten.stddev = torch.tensor(
            dstd0, dtype=torch.float64, device=self.device
        )

        dd1.share_params(dd0, shared_level=shared_level)

        # type_embedding is always shared
        assert dd1._modules["type_embedding"] is dd0._modules["type_embedding"]

        if shared_level == 0:
            assert dd1._modules["se_atten"] is dd0._modules["se_atten"]
        elif shared_level == 1:
            assert dd1._modules["se_atten"] is not dd0._modules["se_atten"]

        # invalid level raises
        with pytest.raises(NotImplementedError):
            dd1.share_params(dd0, shared_level=2)


def test_has_message_passing_across_ranks() -> None:
    """DPA1 (se_atten) is single-layer attention; no cross-rank
    feature exchange is needed at multi-rank deployment.
    """
    import copy

    from deepmd.dpmodel.model.model import (
        get_model,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "sel": 20,
            "neuron": [2, 4],
            "axis_neuron": 2,
            "attn": 5,
            "attn_layer": 1,
            "type_one_side": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [4, 4],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1,
        },
    }
    desc = get_model(copy.deepcopy(config)).atomic_model.descriptor
    assert desc.has_message_passing() is False
    assert desc.has_message_passing_across_ranks() is False
