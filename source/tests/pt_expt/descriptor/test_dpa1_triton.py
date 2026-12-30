# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 graph parity and Triton dispatch for concat and strip embeddings."""

import dataclasses
import os
import unittest
from unittest.mock import (
    patch,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_neighbor_graph,
)
from deepmd.pt_expt.descriptor import (
    dpa1,
)

_GPU = unittest.skipUnless(
    torch.cuda.is_available() and dpa1.TRITON_AVAILABLE,
    "CUDA and Triton are required for the DPA1 graph edge kernel",
)


def _build_dpa1_expt(
    device: torch.device,
    neuron: list[int],
    one_side: bool = False,
    act: str = "tanh",
    precision: str = "float64",
    tebd_input_mode: str = "concat",
    smooth: bool = True,
    exclude_types: tuple[tuple[int, int], ...] = (),
) -> dpa1.DescrptDPA1:
    des = dpa1.DescrptDPA1(
        rcut=6.0,
        rcut_smth=2.0,
        sel=40,
        ntypes=2,
        neuron=neuron,
        axis_neuron=4,
        tebd_dim=8,
        tebd_input_mode=tebd_input_mode,
        attn_layer=0,
        type_one_side=one_side,
        activation_function=act,
        precision=precision,
        smooth_type_embedding=smooth,
        exclude_types=list(exclude_types),
        seed=1,
    ).to(device)
    des.eval()
    return des


@_GPU
class TestDpa1GraphRouting(unittest.TestCase):
    """Compare physical outputs and gradients through the deployed graph route."""

    def setUp(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device("cuda")
        gen = torch.Generator(device=self.device).manual_seed(3)
        n = 24
        self.coord = (torch.rand(1, n, 3, generator=gen, device=self.device) * 8.0).to(
            torch.float64
        )
        self.atype = torch.randint(0, 2, (1, n), generator=gen, device=self.device)
        self.box = (
            (torch.eye(3, device=self.device) * 8.0).reshape(1, 9).to(torch.float64)
        )

    def _graph(self, des: dpa1.DescrptDPA1) -> tuple[NeighborGraph, torch.Tensor]:
        graph = build_neighbor_graph(self.coord, self.atype, self.box, des.get_rcut())
        return graph, self.atype.reshape(-1)

    def _assert_parity(self, des: dpa1.DescrptDPA1) -> None:
        self.assertTrue(des._fused_eligible("triton"))
        tebd = des.graph_type_embedding_table()
        graph, atype = self._graph(des)

        def run(level: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ev = graph.edge_vec.detach().clone().requires_grad_(True)
            g = dataclasses.replace(graph, edge_vec=ev)
            with patch.dict(os.environ, DP_CUDA_INFER="0", DP_TRITON_INFER=level):
                features = des.call_graph(g, atype, type_embedding=tebd)
                grrg, rot = features.invariant, features.rot_mat
                (gvec,) = torch.autograd.grad(grrg.sum(), ev)
            return grrg.detach(), rot.detach(), gvec.detach()

        ref = run("0")
        result = run("1")
        self.assertEqual(result[0].dtype, tebd.dtype)
        self.assertEqual(result[2].dtype, torch.float64)
        self.assertTrue(torch.isfinite(result[2]).all())
        tolerance = 1e-5 if tebd.dtype == torch.float32 else 1e-6
        torch.testing.assert_close(result, ref, atol=tolerance, rtol=tolerance)

    def test_parity_concat_doubling(self) -> None:
        self._assert_parity(_build_dpa1_expt(self.device, [8, 16, 32]))

    def test_parity_concat_identity(self) -> None:
        self._assert_parity(_build_dpa1_expt(self.device, [8, 16, 16]))

    def test_parity_concat_one_side(self) -> None:
        self._assert_parity(_build_dpa1_expt(self.device, [8, 16, 32], one_side=True))

    def test_parity_concat_silu(self) -> None:
        self._assert_parity(_build_dpa1_expt(self.device, [8, 16, 32], act="silu"))

    def test_parity_concat_nonpow2(self) -> None:
        self._assert_parity(_build_dpa1_expt(self.device, [12, 25, 50]))

    def _strip(self, neuron: list[int], **kw: object) -> dpa1.DescrptDPA1:
        return _build_dpa1_expt(self.device, neuron, tebd_input_mode="strip", **kw)

    def test_parity_strip_doubling(self) -> None:
        # Strip: the type feature enters as the multiplicative type-pair gate
        # ``1 + tt[idx] * sw`` (smooth switch on by default); ``edge_conv`` runs
        # with ``gated == 1``.
        self._assert_parity(self._strip([8, 16, 32]))

    def test_parity_strip_identity(self) -> None:
        self._assert_parity(self._strip([8, 16, 16]))

    def test_parity_strip_one_side(self) -> None:
        # One-side folds the gate index by neighbor type alone (vs. the two-side
        # (center, neighbor) pair).
        self._assert_parity(self._strip([8, 16, 32], one_side=True))

    def test_parity_strip_silu(self) -> None:
        self._assert_parity(self._strip([8, 16, 32], act="silu"))

    def test_parity_strip_nonpow2(self) -> None:
        self._assert_parity(self._strip([12, 25, 50]))

    def test_parity_strip_nonsmooth(self) -> None:
        # The non-smooth gate uses unit weights at the cutoff.
        self._assert_parity(self._strip([8, 16, 32], smooth=False))

    def test_call_graph_fp32_edge_vec_cast(self) -> None:
        """The FP64 edge leaf receives the gradient of an FP32 calculation."""
        self._assert_parity(
            _build_dpa1_expt(self.device, [8, 16, 32], precision="float32")
        )

    def test_call_graph_routes_on_level(self) -> None:
        """Both embeddings trace the environment matrix and convolution together."""
        for mode in ("concat", "strip"):
            des = _build_dpa1_expt(self.device, [8, 16, 32], tebd_input_mode=mode)
            graph, atype = self._graph(des)
            for level in ("0", "1"):
                with self.subTest(mode=mode, level=level):
                    targets = _trace_targets(des, graph, atype, level)
                    for op in ("edge_conv", "edge_env_mat"):
                        self.assertEqual(any(op in t for t in targets), level == "1")


def _trace_targets(
    des: dpa1.DescrptDPA1,
    graph: NeighborGraph,
    atype: torch.Tensor,
    level: str,
) -> list[str]:
    tebd = des.graph_type_embedding_table()

    def compute(edge_vec: torch.Tensor) -> torch.Tensor:
        g = dataclasses.replace(graph, edge_vec=edge_vec)
        return des.call_graph(g, atype, type_embedding=tebd).invariant

    with patch.dict(os.environ, DP_CUDA_INFER="0", DP_TRITON_INFER=level):
        traced = make_fx(compute, tracing_mode="real")(graph.edge_vec)
    return [str(n.target) for n in traced.graph.nodes]


def test_fused_env_prologue_clamps_virtual_center_statistics() -> None:
    """Guard edges can target a padded node, which has no statistics row."""
    descriptor = _build_dpa1_expt(
        torch.device("cpu"), [8, 16, 32], tebd_input_mode="strip"
    )
    descriptor.se_atten.mean[0].fill_(0.25)
    descriptor.se_atten.mean[1].fill_(-0.5)
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=torch.float64)
    atype = torch.tensor([-1, 1, 0])
    graph = build_neighbor_graph(coord, atype[None, :], None, descriptor.get_rcut())
    centers = atype[graph.edge_index[1]]
    assert torch.any(centers < 0)
    with (
        patch.dict(os.environ, DP_CUDA_INFER="0", DP_TRITON_INFER="1"),
        patch.object(dpa1, "TRITON_AVAILABLE", True),
        patch.object(
            dpa1, "_edge_env_mat_triton", wraps=dpa1._edge_env_mat_triton
        ) as env_mat,
    ):
        result = descriptor.call_graph(
            graph, atype, descriptor.graph_type_embedding_table()
        )
    env_mat.assert_called_once()
    torch.testing.assert_close(env_mat.call_args.args[1], centers.clamp_min(0))
    torch.testing.assert_close(result, descriptor.call_graph(graph, atype))


def test_descriptor_exclusions_preserve_the_graph_mask() -> None:
    """Only unfiltered full graphs can use the fused edge convolution."""
    device = torch.device("cpu")
    coord = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
    atype = torch.tensor([0, 1], dtype=torch.int64)
    plain = _build_dpa1_expt(device, [8, 16, 32])
    masked = _build_dpa1_expt(device, [8, 16, 32], exclude_types=((0, 1),))
    graph = build_neighbor_graph(coord, atype[None, :], None, plain.get_rcut())
    with patch.object(dpa1, "TRITON_AVAILABLE", True):
        assert any("edge_conv" in t for t in _trace_targets(plain, graph, atype, "1"))
        assert not any(
            "edge_conv" in t for t in _trace_targets(masked, graph, atype, "1")
        )
    excluded = masked.call_graph(graph, atype).invariant
    empty = dataclasses.replace(graph, edge_mask=torch.zeros_like(graph.edge_mask))
    torch.testing.assert_close(excluded, plain.call_graph(empty, atype).invariant)
    assert not torch.allclose(excluded, plain.call_graph(graph, atype).invariant)


if __name__ == "__main__":
    unittest.main()
