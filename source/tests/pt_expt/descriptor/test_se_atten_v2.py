# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.se_atten_v2 import DescrptSeAttenV2 as DPDescrptSeAttenV2
from deepmd.pt_expt.descriptor.se_atten_v2 import (
    DescrptSeAttenV2,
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


class TestDescrptSeAttenV2(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

    def test_frozen_degree_gain_remains_frozen_after_deserialization(self) -> None:
        descriptor = DescrptSeAttenV2(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            lmax=4,
            attn_layer=0,
            trainable=False,
            precision="float64",
            seed=GLOBAL_SEED,
        )
        restored = DescrptSeAttenV2.deserialize(descriptor.serialize())
        assert restored.se_atten.trainable is False
        assert not any(parameter.requires_grad for parameter in restored.parameters())

    def test_compressed_state_round_trip(self) -> None:
        """The task neighborhood and frozen table ownership survive reloads."""
        descriptor = DescrptSeAttenV2(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=0,
            neuron=[8, 16],
            seed=GLOBAL_SEED,
        ).eval()
        descriptor.enable_compression(0.5)
        assert descriptor.uses_graph_lower()
        restored = DescrptSeAttenV2.deserialize(descriptor.serialize())
        assert restored.state_dict().keys() == descriptor.state_dict().keys()
        assert not restored.compress_data[0].requires_grad
        assert not restored.compress_info[0].requires_grad
        descriptor.disable_graph_lower()
        restored.load_state_dict(descriptor.state_dict())
        assert not restored.uses_graph_lower()
        restored = DescrptSeAttenV2.deserialize(descriptor.serialize())
        assert not restored.uses_graph_lower()

    @pytest.mark.parametrize("idt", [False, True])  # resnet_dt
    @pytest.mark.parametrize("to", [False, True])  # type_one_side
    @pytest.mark.parametrize("prec", ["float64"])  # precision
    @pytest.mark.parametrize("ect", [False, True])  # use_econf_tebd
    def test_consistency(self, idt, to, prec, ect) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        err_msg = f"idt={idt} to={to} prec={prec} ect={ect}"

        dd0 = DescrptSeAttenV2(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            precision=prec,
            resnet_dt=idt,
            type_one_side=to,
            use_econf_tebd=ect,
            type_map=["O", "H"] if ect else None,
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
        dd1 = DescrptSeAttenV2.deserialize(dd0.serialize())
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
        dd2 = DPDescrptSeAttenV2.deserialize(dd0.serialize())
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

    @pytest.mark.parametrize("idt", [False, True])  # resnet_dt
    @pytest.mark.parametrize("prec", ["float64", "float32"])  # precision
    def test_exportable(self, idt, prec) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        dd0 = DescrptSeAttenV2(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            precision=prec,
            resnet_dt=idt,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)
        dd0 = dd0.eval()
        inputs = (
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=int, device=self.device),
            torch.tensor(self.nlist, dtype=int, device=self.device),
        )
        torch.export.export(dd0, inputs)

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
        dd0 = DescrptSeAttenV2(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            precision=prec,
            attn_layer=0,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd0.se_atten.mean = torch.tensor(davg, dtype=dtype, device=self.device)
        dd0.se_atten.stddev = torch.tensor(dstd, dtype=dtype, device=self.device)

        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        # uncompressed forward
        rd0, _, _, _, _ = dd0(coord_ext, atype_ext, nlist)
        # enable compression and forward again
        dd0.enable_compression(0.5)
        rd1, _, _, _, _ = dd0(coord_ext, atype_ext, nlist)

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
        dd0 = DescrptSeAttenV2(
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

    @pytest.mark.parametrize("shared_level", [0, 1])  # sharing level
    def test_share_params(self, shared_level) -> None:
        """share_params level 0: share all; level 1: share type_embedding only."""
        rng = np.random.default_rng(GLOBAL_SEED)
        _, _, nnei = self.nlist.shape
        davg0 = rng.normal(size=(self.nt, nnei, 4))
        dstd0 = 0.1 + np.abs(rng.normal(size=(self.nt, nnei, 4)))

        dd0 = DescrptSeAttenV2(
            self.rcut,
            self.rcut_smth,
            self.sel_mix,
            self.nt,
            attn_layer=2,
            seed=GLOBAL_SEED,
        ).to(self.device)
        dd1 = DescrptSeAttenV2(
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
