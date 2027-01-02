# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    build_pair_graph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    build_mesh_grid,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.kernels.device.nv.graph.triton_force import (
    FORCE_ASSEMBLY_TRITON_AVAILABLE,
)
from deepmd.execution.kernels.device.nv.launch.cutile_configs import (
    CUTILE_AVAILABLE,
)
from deepmd.execution.kernels.graph.frame_sum import (
    frame_scalar_sum,
    frame_scalar_sum_available,
)
from deepmd.execution.response.edges import (
    edge_energy_deriv,
    edge_force_virial,
    fit_output_to_model_output_graph,
)
from deepmd.execution.response.topology import (
    releaf_topologies,
)
from deepmd.execution.response.virial import (
    CoordinateVirial,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
    kernel_target,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)


class TestEdgeEnergyDeriv(unittest.TestCase):
    @pytest.mark.native_ci
    @unittest.skipUnless(
        frame_scalar_sum_available(),
        "the native frame scalar reduction is unavailable",
    )
    def test_frame_scalar_sum_ignores_padding_and_preserves_autograd(self) -> None:
        """The native frame reduction differentiates only its real node spans."""
        values = torch.arange(5, dtype=torch.float64, device=default_device())
        values = torch.stack((values, values), dim=1)[:, :1].requires_grad_()
        for counts, sums, gradients in (
            ([], [], [0, 0, 0, 0, 0]),
            ([0], [0], [0, 0, 0, 0, 0]),
            ([3], [3], [1, 1, 1, 0, 0]),
            ([2, 0, 1], [1, 0, 2], [1, 1, 3, 0, 0]),
        ):
            with self.subTest(counts=counts):
                reduced = frame_scalar_sum(
                    values,
                    torch.tensor(counts, dtype=torch.int64, device=default_device()),
                )
                torch.testing.assert_close(reduced, values.new_tensor(sums)[:, None])
                weights = torch.arange(1, len(counts) + 1, device=default_device())
                (gradient,) = torch.autograd.grad(
                    reduced[:, 0] @ weights.double(), values
                )
                torch.testing.assert_close(
                    gradient, values.new_tensor(gradients)[:, None]
                )

    def test_force_and_virial_ignore_masked_edges(self) -> None:
        """Only real displacements depend on the atom coordinates and strain."""
        coord = torch.tensor(
            [[0.0, 0.1, 0.2], [1.3, 0.2, -0.1], [2.0, 1.4, 0.3]],
            dtype=torch.float64,
            device=default_device(),
            requires_grad=True,
        )
        strain = coord.new_zeros((3, 3), requires_grad=True)
        src = torch.tensor([0, 1, 1, 2, 0], device=default_device())
        dst = torch.tensor([1, 0, 2, 1, 2], device=default_device())
        real = coord[src[:-1]] - coord[dst[:-1]]
        # The guard carries a nonzero gradient and unread coordinates.
        guard = coord.new_tensor([[99.0, torch.nan, torch.inf]])
        vec = torch.cat((real + real @ strain.T, guard))
        mask = src.new_tensor([True, True, True, True, False], dtype=torch.bool)
        graph = NeighborGraph(src.new_tensor([3]), torch.stack((src, dst)), vec, mask)
        energy = (
            vec[:-1].square().sum()
            + torch.sin(vec[:-1]).sum(-1).square().sum()
            + vec[-1, 0].square()
        )
        # The frame has three nodes even when the CSR contains padding rows.
        force, atomic, frame, _ = edge_energy_deriv(
            energy, attach_edge_csr(graph, 5), do_atomic_virial=True
        )
        dcoord, dstrain = torch.autograd.grad(energy, (coord, strain))
        torch.testing.assert_close(force, -dcoord, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(frame, -dstrain[None], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(atomic.sum(0), frame[0], rtol=1e-12, atol=1e-12)

    @staticmethod
    def _energy_def(*, intensive: bool = False) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                    intensive=intensive,
                )
            ]
        )

    def test_ranked_self_image_virial(self) -> None:
        """A self image contributes strain but no net force or virial transfer."""
        coord = torch.tensor(
            [[0, 0, 0], [1, 0, 0]], dtype=torch.float64, device=default_device()
        )
        # The geometry of the energy and the physical image vectors under
        # strain can differ both in precision and by a fixed site offset.
        vec = coord.new_tensor(
            [[1, 0, 1], [0, 4, 0]], dtype=torch.float32, requires_grad=True
        )
        physical = coord.new_tensor([[1, 0, 0], [0, 1, 0]])
        graph = NeighborGraph(
            n_node=torch.tensor([2], device=default_device()),
            edge_index=torch.tensor([[1, 1], [0, 1]], device=default_device()),
            edge_vec=vec,
            edge_mask=torch.ones(2, dtype=torch.bool, device=default_device()),
            selection=NeighborSelection(1, coord, physical),
        )
        graph = attach_edge_csr(graph, 2)
        # A unit contribution disappears if accumulated with the self-image
        # gradient before cancellation of its two endpoint contributions.
        large = 2.0**56
        atomic = torch.stack((large * vec[1, 0], vec[0, 0]))[:, None]
        result = fit_output_to_model_output_graph(
            {"energy": atomic},
            self._energy_def(),
            graph,
            do_atomic_virial=True,
            coordinate_virial=CoordinateVirial(coord, multihop=True),
            create_graph=False,
        )
        expected = coord.new_zeros((2, 1, 9))
        expected[0, 0, 0] = -1
        expected[1, 0, 1] = -large
        torch.testing.assert_close(
            result["energy_derv_r"][:, 0], coord.new_tensor([[1, 0, 0], [-1, 0, 0]])
        )
        torch.testing.assert_close(result["energy_derv_c"], expected)
        torch.testing.assert_close(result["energy_derv_c_redu"][0], expected.sum(0))

    def test_periodic_self_image_zero_force_nonzero_virial(self) -> None:
        """A single periodic atom has zero net force and nonzero frame virial."""
        coord = torch.tensor(
            [[[0.3, 1.1, 2.7]]], dtype=torch.float64, device=default_device()
        )
        atype = torch.zeros((1, 1), dtype=torch.int64, device=default_device())
        box = torch.diag(
            torch.tensor(
                [2.5, 20.0, 20.0], dtype=torch.float64, device=default_device()
            )
        )
        rcut, r0, k_val = 3.4, 2.0, 2.0

        # Only the two images at ±2.5 Å contribute. The spring pair has
        # energy k (2.5 - r0)^2 / 2 and W_xx = -k (2.5 - r0) 2.5.
        expected_force = coord.new_zeros((1, 3))
        expected_virial = torch.diag(coord.new_tensor([-2.5, 0.0, 0.0])).reshape(
            1, 1, 9
        )
        built = build_neighbor_graph(coord, atype, box.reshape(1, 9), rcut)
        self.assertEqual(int(built.edge_mask.sum().item()), 2)
        for ranked, with_csr in ((False, False), (False, True), (True, False)):
            for create_graph in (False, True):
                with self.subTest(
                    ranked=ranked, with_csr=with_csr, create_graph=create_graph
                ):
                    vec = built.edge_vec.detach().clone().requires_grad_(True)
                    stiffness = coord.new_tensor(k_val, requires_grad=True)
                    graph = NeighborGraph(
                        n_node=built.n_node,
                        edge_index=built.edge_index,
                        edge_vec=vec,
                        edge_mask=built.edge_mask,
                        selection=NeighborSelection(4, coord[0], None)
                        if ranked
                        else None,
                    )
                    if with_csr:
                        graph = attach_edge_csr(graph, 1)
                    dist = torch.linalg.norm(
                        torch.where(built.edge_mask[:, None], vec, 1.0), dim=-1
                    )
                    edge_e = torch.where(
                        built.edge_mask, 0.25 * stiffness * (dist - r0) ** 2, 0.0
                    )
                    atomic_e = edge_e.sum().reshape(1, 1)
                    full = fit_output_to_model_output_graph(
                        {"energy": atomic_e},
                        self._energy_def(),
                        graph,
                        compute_force=True,
                        compute_virial=True,
                        create_graph=create_graph,
                    )
                    virial_only = fit_output_to_model_output_graph(
                        {"energy": atomic_e},
                        self._energy_def(),
                        graph,
                        compute_force=False,
                        compute_virial=True,
                        create_graph=create_graph,
                    )
                    self.assertNotIn("energy_derv_r", virial_only)
                    torch.testing.assert_close(
                        full["energy_redu"], coord.new_tensor([[0.25]])
                    )
                    torch.testing.assert_close(
                        full["energy_derv_r"][:, 0], expected_force, atol=1e-12, rtol=0
                    )
                    torch.testing.assert_close(
                        full["energy_derv_c_redu"],
                        expected_virial,
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    torch.testing.assert_close(
                        virial_only["energy_derv_c_redu"],
                        expected_virial,
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    if create_graph:
                        (dk,) = torch.autograd.grad(
                            virial_only["energy_derv_c_redu"][0, 0, 0],
                            stiffness,
                            retain_graph=True,
                        )
                        # W_xx(k) = -k * (2.5 - 2.0) * 2.5 = -1.25 * k.
                        torch.testing.assert_close(dk, coord.new_tensor(-1.25))

    def test_multihop_energy_center(self) -> None:
        """A two-hop energy transfers the full virial to the distant atom."""
        index = torch.tensor([[1, 2], [0, 1]], device=default_device())
        owned = index.new_tensor([1])
        for mode in ("molecule", "graph", "argument", "mean"):
            with self.subTest(mode=mode):
                coord = torch.tensor(
                    [[2, 0, 0], [3, 0, 0], [5, 0, 0]],
                    dtype=torch.float64,
                    device=default_device(),
                    requires_grad=True,
                )
                vec = coord[1:] - coord[:-1]
                graph = NeighborGraph(
                    n_node=index.new_tensor([3]),
                    edge_index=index,
                    edge_vec=vec,
                    edge_mask=index.new_ones(2, dtype=torch.bool),
                    n_local=owned if mode == "graph" else None,
                    coord=coord if mode == "molecule" else None,
                )
                weight = coord.new_tensor(1.0, requires_grad=True)
                value = weight * vec.sum(dim=0).square().sum() / 2
                # Only the first site contributes to the energy and its
                # moments. For a mean the two participating sites divide
                # its double contribution by two. The third site is
                # excluded either by the mask or by ownership.
                mean = mode == "mean"
                atomic = value * coord.new_tensor([[2 if mean else 1], [0], [2]])
                mask = index.new_tensor([True, True, False], dtype=torch.bool)
                result = fit_output_to_model_output_graph(
                    {"energy": atomic},
                    self._energy_def(intensive=mean),
                    graph,
                    do_atomic_virial=True,
                    mask=mask if mode in ("molecule", "mean") else None,
                    n_local=owned if mode == "argument" else None,
                    coordinate_virial=CoordinateVirial(coord, multihop=True),
                    hvp_probes=coord.detach()[..., None],
                )
                force = coord.new_tensor([[3, 0, 0], [0, 0, 0], [-3, 0, 0]])
                expected = coord.new_zeros((3, 1, 9))
                expected[2, 0, 0] = -9
                torch.testing.assert_close(
                    result["energy_redu"], coord.new_tensor([[4.5]])
                )
                torch.testing.assert_close(result["energy_derv_r"][:, 0], force)
                torch.testing.assert_close(result["hvp"][..., 0], -force)
                torch.testing.assert_close(result["energy_derv_c"], expected)
                torch.testing.assert_close(
                    result["energy_derv_c_redu"], expected.sum(0, keepdim=True)
                )
                # Both the edge and its center moment depend linearly on weight.
                # Differentiating the two contributions gives -9.
                (dw,) = torch.autograd.grad(result["energy_derv_c"][2, 0, 0], weight)
                torch.testing.assert_close(dw, weight.new_tensor(-9.0))

    def test_single_hop_coordinate_virial_is_translation_invariant(self) -> None:
        """Single-hop relative graphs omit redistribution and keep exact derivatives."""
        edge_index = torch.tensor(
            [[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]], device=default_device()
        )
        base_coord = torch.tensor(
            [[0.2, -0.3, 0.5], [1.4, 0.7, -0.2], [-0.6, 1.3, 0.9]],
            dtype=torch.float64,
            device=default_device(),
        )
        shift = base_coord.new_tensor([100.0, -50.0, 25.0])
        mask = torch.tensor(
            [True, True, False], dtype=torch.bool, device=default_device()
        )
        weights = base_coord.new_tensor([1.0, 2.5, 4.0])[:, None, None]
        for intensive in (False, True):
            with self.subTest(intensive=intensive):
                outputs = []
                for offset in (torch.zeros_like(shift), shift):
                    coord = (base_coord + offset).requires_grad_(True)
                    vec = coord[edge_index[0]] - coord[edge_index[1]]
                    scale = base_coord.new_tensor(1.5, requires_grad=True)
                    edge_e = scale * (vec.square().sum(dim=-1) + torch.sin(vec[:, 0]))
                    atomic = torch.zeros(
                        3, dtype=coord.dtype, device=coord.device
                    ).index_add(0, edge_index[1], edge_e)[:, None]
                    graph = NeighborGraph(
                        n_node=edge_index.new_tensor([3]),
                        edge_index=edge_index,
                        edge_vec=vec,
                        edge_mask=torch.ones(
                            6, dtype=torch.bool, device=default_device()
                        ),
                        selection=NeighborSelection(4, coord, None),
                    )
                    proj = CoordinateVirial(coord, multihop=False)
                    self.assertFalse(proj.active)
                    self.assertIsNone(proj.component(graph, atomic, 0))
                    res = fit_output_to_model_output_graph(
                        {"energy": atomic},
                        self._energy_def(intensive=intensive),
                        graph,
                        do_atomic_virial=True,
                        mask=mask if intensive else None,
                        coordinate_virial=proj,
                        create_graph=True,
                    )
                    loss = (res["energy_derv_c"] * weights).sum()
                    gc, gs = torch.autograd.grad(loss, (coord, scale))
                    torch.testing.assert_close(
                        gc.sum(dim=0), torch.zeros_like(gc[0]), atol=1e-12, rtol=0.0
                    )
                    outputs.append((res["energy_derv_c"].detach(), gc, gs))
                for actual, expected in zip(outputs[1], outputs[0], strict=True):
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                # Verify parameter derivative against closed-form linear scaling in scale.
                expected_ds = (outputs[0][0] * weights).sum() / 1.5
                torch.testing.assert_close(
                    outputs[0][2], expected_ds, rtol=1e-12, atol=1e-12
                )

    def test_empty_domain_gradients(self) -> None:
        """An empty rank retains zero parameter gradients through every derivative."""
        vec = torch.zeros((2, 3), device=default_device(), requires_grad=True)
        weight = vec.new_tensor(1.0, requires_grad=True)
        graph = NeighborGraph(
            n_node=torch.tensor([0], device=default_device()),
            edge_index=torch.zeros((2, 2), dtype=torch.int64, device=default_device()),
            edge_vec=vec,
            edge_mask=vec.new_zeros(2, dtype=torch.bool),
        )
        result = fit_output_to_model_output_graph(
            {"energy": weight * vec.square().sum(dim=1, keepdim=True)[:0]},
            self._energy_def(),
            graph,
            do_atomic_virial=True,
            coordinate_virial=CoordinateVirial(vec[:0], multihop=True),
            hvp_probes=vec.new_empty((0, 3, 2)),
            hessian_layout=(graph.edge_index[0, :0], 0),
        )
        self.assertEqual(result["hvp"].shape, (0, 3, 2))
        self.assertEqual(result["energy_derv_r_derv_r"].shape, (1, 1, 0, 0))
        for name, value in result.items():
            with self.subTest(name=name):
                (dw,) = torch.autograd.grad(value.sum(), weight, retain_graph=True)
                torch.testing.assert_close(dw, weight.new_zeros(()))

    def test_optional_virials(self) -> None:
        """Force-only and virial-only pullbacks preserve every active geometry contract."""
        N = 3
        n_node = torch.tensor([N], dtype=torch.int64, device=default_device())
        coord = torch.tensor(
            [[0.13, 0.27, 0.32], [0.51, 0.44, 0.87], [0.18, 0.96, 0.03]],
            dtype=torch.float64,
            device=default_device(),
            requires_grad=True,
        )
        edge_index = torch.tensor([[0, 1], [1, 0]], device=default_device())
        edge_mask = torch.ones(2, dtype=torch.bool, device=default_device())
        edge_vec = coord[edge_index[0]] - coord[edge_index[1]]
        box = torch.eye(3, dtype=coord.dtype, device=default_device())[None]
        atype = torch.zeros(N, dtype=torch.int64, device=default_device())
        physical = {
            "mesh": build_mesh_grid(box, 0.25, coord, n_node),
            "pairs": build_pair_graph(coord, n_node, atype),
        }
        direct = (
            edge_vec.square().sum()
            + physical["mesh"].coord.square().sum()
            + physical["pairs"].vec.square().sum()
        )
        expected = -torch.autograd.grad(direct, coord)[0]
        topologies = releaf_topologies(physical)
        energy = (
            edge_vec.square().sum()
            + topologies["mesh"].coord.square().sum()
            + topologies["pairs"].vec.square().sum()
        )
        graph = NeighborGraph(n_node, edge_index, edge_vec, edge_mask)
        geometry = tuple(topologies.values())
        force, av, gv, _ = edge_energy_deriv(
            energy + topologies["mesh"].strain.sum(),
            graph,
            topologies=geometry,
        )
        self.assertIsNone(av)
        self.assertEqual(force.shape, (N, 3))
        self.assertEqual(gv.shape, (1, 3, 3))
        only_force, av, gv, _ = edge_energy_deriv(
            energy,
            graph,
            topologies=geometry,
            compute_virial=False,
        )
        torch.testing.assert_close(force, expected)
        torch.testing.assert_close(only_force, expected)
        self.assertIsNone(av)
        self.assertIsNone(gv)

        # A virial-only request omits forces while preserving edge, topology,
        # atomic virial, spin, direct-coordinate and Hessian/HVP contracts.
        spin = coord.detach().clone().requires_grad_(True)
        atomic_e = (
            (energy + topologies["mesh"].strain.sum() + spin.square().sum()) / N
        ).expand(N, 1)
        probes = torch.eye(3, dtype=coord.dtype, device=default_device()).repeat(
            N, 1, 1
        )
        layout = (torch.arange(N, device=default_device()), N)
        full_ret = fit_output_to_model_output_graph(
            {"energy": atomic_e},
            self._energy_def(),
            graph,
            do_atomic_virial=True,
            create_graph=False,
            spin_leaf=spin,
            topologies=topologies,
            compute_force=True,
            compute_virial=True,
            hvp_probes=probes,
            hessian_layout=layout,
        )
        vonly_ret = fit_output_to_model_output_graph(
            {"energy": atomic_e},
            self._energy_def(),
            graph,
            do_atomic_virial=True,
            create_graph=False,
            spin_leaf=spin,
            topologies=topologies,
            compute_force=False,
            compute_virial=True,
            hvp_probes=probes,
            hessian_layout=layout,
        )
        self.assertNotIn("energy_derv_r", vonly_ret)
        for key in (
            "energy_derv_c_redu",
            "energy_derv_c",
            "energy_derv_r_mag",
            "hvp",
            "energy_derv_r_derv_r",
        ):
            torch.testing.assert_close(vonly_ret[key], full_ret[key])
        mol_graph = NeighborGraph(n_node, edge_index, edge_vec, edge_mask, coord=coord)
        mol_e = (coord.square().sum() / N).expand(N, 1)
        mol_full = fit_output_to_model_output_graph(
            {"energy": mol_e},
            self._energy_def(),
            mol_graph,
            do_atomic_virial=True,
            create_graph=False,
            compute_force=True,
            compute_virial=True,
        )
        mol_vonly = fit_output_to_model_output_graph(
            {"energy": mol_e},
            self._energy_def(),
            mol_graph,
            do_atomic_virial=True,
            create_graph=False,
            compute_force=False,
            compute_virial=True,
        )
        self.assertNotIn("energy_derv_r", mol_vonly)
        torch.testing.assert_close(
            mol_vonly["energy_derv_c_redu"], mol_full["energy_derv_c_redu"]
        )
        torch.testing.assert_close(
            mol_vonly["energy_derv_c"], mol_full["energy_derv_c"]
        )

    def test_cpu_does_not_select_cutile_force_assembly(self) -> None:
        """A global cuTile level must not route CPU tensors to a CUDA kernel."""
        vec = torch.tensor(
            [[0.3, -0.2, 0.7], [-0.5, 0.4, 0.1], [0.8, -0.6, 0.2]],
            dtype=torch.float64,
            requires_grad=True,
        )
        index = torch.tensor([[0, 1, 2], [1, 2, 0]])
        graph = attach_edge_csr(
            NeighborGraph(
                torch.tensor([3]), index, vec, torch.ones(3, dtype=torch.bool)
            ),
            3,
        )
        settings = {
            "DP_CUDA_INFER": "0",
            "DP_TRITON_INFER": "0",
            "DP_CUTILE_INFER": "1",
        }
        with mock.patch.dict(os.environ, settings):
            force, atomic, frame, _ = edge_energy_deriv(
                vec.square().sum(), graph, do_atomic_virial=True
            )
        expected = -2 * vec[:, :, None] * vec[:, None, :]
        torch.testing.assert_close(force, 2 * (vec.roll(1, dims=0) - vec))
        torch.testing.assert_close(atomic, expected)
        torch.testing.assert_close(frame, expected.sum(0, keepdim=True))

    @pytest.mark.cuda_ci
    @unittest.skipUnless(
        is_nvidia(default_device())
        and torch.cuda.is_available()
        and (FORCE_ASSEMBLY_TRITON_AVAILABLE or CUTILE_AVAILABLE),
        "an accelerated force-assembly backend and a CUDA device are required",
    )
    def test_accelerated_csr_paths_preserve_full_source_atom_virial(self) -> None:
        """The accelerated graph assembly matches the canonical CSR scatter."""
        device = default_device()
        n_node = torch.tensor([3, 4], dtype=torch.int64, device=device)
        src = torch.tensor(
            [0, 1, 2, 1, 3, 4, 5, 6, 4, 3, 4, 0],
            dtype=torch.int64,
            device=device,
        )
        dst = torch.tensor(
            [1, 2, 0, 0, 4, 5, 6, 3, 6, 5, 4, 0],
            dtype=torch.int64,
            device=device,
        )
        edge_index = torch.stack([src, dst])
        edge_mask = torch.tensor([True] * 11 + [False], dtype=torch.bool, device=device)
        generator = torch.Generator(device=device).manual_seed(20260820)
        edge_value = torch.randn(
            src.shape[0], 3, dtype=torch.float32, device=device, generator=generator
        )
        edge_value[-2, 0] = 2**13  # A self image dominates the virial only.
        edge_value[-1] = edge_value.new_tensor([100.0, torch.nan, torch.inf])
        n_nodes = 9

        def run(
            triton_level: str,
            cutile_level: str,
            *,
            do_atomic_virial: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            edge_vec = edge_value.detach().clone().requires_grad_(True)
            energy = (edge_vec[:-1] ** 3).sum() + edge_vec[-1, 0] ** 3
            # Keep the excluded edge inside both CSR rows.
            graph = attach_edge_csr(
                NeighborGraph(n_node, edge_index, edge_vec, torch.ones_like(edge_mask)),
                n_nodes,
            )
            graph.edge_mask = edge_mask
            # Interleave unused entries to distinguish strides from shapes.
            for name in (
                "destination_order",
                "destination_row_ptr",
                "source_order",
                "source_row_ptr",
            ):
                view = getattr(graph, name).repeat_interleave(2)[::2]
                setattr(graph, name, view)
            with kernel_target(
                device,
                trace_levels={
                    "DP_TRITON_INFER": triton_level,
                    "DP_CUDA_INFER": "0",
                    "DP_CUTILE_INFER": cutile_level,
                },
            ):
                force, atom_virial, virial, _ = edge_energy_deriv(
                    energy,
                    graph,
                    node_capacity=n_nodes,
                    do_atomic_virial=do_atomic_virial,
                )
            return force, atom_virial, virial

        active = edge_value[:-1]
        edge_virial = -torch.einsum("ek,ej->ekj", 3.0 * active**2, active)
        expected_atom_virial = torch.zeros(
            n_nodes, 3, 3, dtype=edge_value.dtype, device=device
        )
        expected_atom_virial.index_add_(0, src[:-1], edge_virial)
        backends = []
        if FORCE_ASSEMBLY_TRITON_AVAILABLE:
            from deepmd.execution.kernels.device.nv.graph import (
                triton_force,
            )

            backends.append((triton_force, "1", "0"))
        if CUTILE_AVAILABLE:
            from deepmd.execution.kernels.device.nv.graph import (
                cutile_force,
            )

            backends.append((cutile_force, "0", "1"))
        for backend, triton_level, cutile_level in backends:
            with (
                self.subTest(backend=backend.__name__),
                mock.patch.object(
                    backend, "edge_force_assembly", wraps=backend.edge_force_assembly
                ) as assemble,
            ):
                force_ref, atom_virial_ref, virial_ref = run("0", "0")
                assemble.assert_not_called()
                force, atom_virial, virial = run(triton_level, cutile_level)
                assemble.assert_called_once()
                assemble.reset_mock()

                torch.testing.assert_close(force, force_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    atom_virial, atom_virial_ref, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(virial, virial_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    atom_virial, expected_atom_virial, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(force[7:], torch.zeros_like(force[7:]))
                torch.testing.assert_close(
                    atom_virial[7:], torch.zeros_like(atom_virial[7:])
                )

                force_without_atomic, atom_virial_none, virial_without_atomic = run(
                    triton_level,
                    cutile_level,
                    do_atomic_virial=False,
                )
                assemble.assert_called_once()
                self.assertIsNone(atom_virial_none)
                torch.testing.assert_close(
                    force_without_atomic, force, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    virial_without_atomic, virial, rtol=1e-5, atol=1e-5
                )


def test_ragged_force_and_source_virial() -> None:
    """The empty middle frame and both padded axes contribute exactly zero."""
    # The last real edge reaches the last physical node. Invalid endpoints
    # on the guard must be masked before accumulation.
    src = np.array([1, 0, 4, 5, 7, 7, 99])
    dst = np.array([0, 1, 3, 4, 6, 7, 77])
    displacement = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 4, 0], [9, 9, 9]],
        dtype=np.float64,
    )
    grad = np.array(
        [
            [0.5, 0.2, 0],
            [0.3, 0, 0.1],
            [0, 0, 0.7],
            [0.1, 0, 0],
            [0, 0.2, 0],
            [0, 2.0**60, 0],
            [np.nan, 7, 7],
        ]
    )
    force, atomic, frame = edge_force_virial(
        grad,
        displacement,
        np.stack((src, dst)),
        np.array([True] * 6 + [False]),
        np.array([3, 0, 5]),
        node_capacity=10,
    )
    expected_force = np.zeros((10, 3))
    expected_atomic = np.zeros((10, 3, 3))
    for edge in range(6):
        # A self-image strains with the cell but translates with its owner.
        if src[edge] != dst[edge]:
            expected_force[dst[edge]] += grad[edge]
            expected_force[src[edge]] -= grad[edge]
        expected_atomic[src[edge]] -= np.outer(grad[edge], displacement[edge])
    np.testing.assert_allclose(force, expected_force)
    np.testing.assert_allclose(atomic, expected_atomic)
    expected_frame = np.stack(
        [expected_atomic[:3].sum(0), np.zeros((3, 3)), expected_atomic[3:8].sum(0)]
    )
    np.testing.assert_allclose(frame, expected_frame)


@pytest.mark.parametrize("counts", [[0], [3], [2, 3]])
def test_only_masked_edges(counts: list[int]) -> None:
    """An empty rank and isolated nodes have no response to guard gradients."""
    force, atomic, frame = edge_force_virial(
        np.full((2, 3), 7.0),
        np.full((2, 3), 9.0),
        np.zeros((2, 2), dtype=np.int64),
        np.zeros(2, dtype=np.bool_),
        np.array(counts),
    )
    np.testing.assert_array_equal(force, np.zeros((sum(counts), 3)))
    np.testing.assert_array_equal(atomic, np.zeros((sum(counts), 3, 3)))
    np.testing.assert_array_equal(frame, np.zeros((len(counts), 3, 3)))
