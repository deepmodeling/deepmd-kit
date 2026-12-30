# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest
from unittest import (
    mock,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    attach_edge_csr,
    build_mesh_grid,
    build_pair_graph,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.execution.geometry.derivatives import (
    edge_energy_deriv,
    fit_output_to_model_output_graph,
)
from deepmd.execution.geometry.topology import (
    releaf_topologies,
)
from deepmd.execution.geometry.virial import (
    CoordinateVirial,
)
from deepmd.execution.kernels.graph.edge_force_virial import (
    frame_scalar_sum,
    frame_scalar_sum_available,
)
from deepmd.execution.kernels.graph.gpu.nv.triton_force import (
    FORCE_ASSEMBLY_TRITON_AVAILABLE,
)
from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
)
from deepmd.execution.runtime import (
    env,
)


class TestEdgeEnergyDeriv(unittest.TestCase):
    @unittest.skipUnless(
        frame_scalar_sum_available(),
        "the native frame scalar reduction is unavailable",
    )
    def test_frame_scalar_sum_ignores_padding_and_preserves_autograd(self) -> None:
        """The native frame reduction differentiates only its real node spans."""
        values = torch.arange(
            5, dtype=torch.float64, device=env.DEVICE, requires_grad=True
        ).reshape(5, 1)
        for counts, sums, gradients in (
            ([0], [0], [0, 0, 0, 0, 0]),
            ([3], [3], [1, 1, 1, 0, 0]),
            ([2, 0, 1], [1, 0, 2], [1, 1, 3, 0, 0]),
        ):
            with self.subTest(counts=counts):
                reduced = frame_scalar_sum(
                    values, torch.tensor(counts, device=env.DEVICE)
                )
                torch.testing.assert_close(reduced, values.new_tensor(sums)[:, None])
                weights = torch.arange(1, len(counts) + 1, device=env.DEVICE)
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
            device=env.DEVICE,
            requires_grad=True,
        )
        strain = coord.new_zeros((3, 3), requires_grad=True)
        src = torch.tensor([0, 1, 1, 2, 0], device=env.DEVICE)
        dst = torch.tensor([1, 0, 2, 1, 2], device=env.DEVICE)
        real = coord[src[:-1]] - coord[dst[:-1]]
        # A large nonzero gradient on the guard would affect distinct endpoints.
        vec = torch.cat((real + real @ strain.T, coord.new_full((1, 3), 99.0)))
        mask = src.new_tensor([True, True, True, True, False], dtype=torch.bool)
        graph = NeighborGraph(src.new_tensor([3]), torch.stack((src, dst)), vec, mask)
        energy = vec.square().sum() + torch.sin(vec).sum(-1).square().sum()
        force, atomic, frame, _ = edge_energy_deriv(
            energy, graph, do_atomic_virial=True
        )
        dcoord, dstrain = torch.autograd.grad(energy, (coord, strain))
        torch.testing.assert_close(force, -dcoord, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(frame, -dstrain[None], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(atomic.sum(0), frame[0], rtol=1e-12, atol=1e-12)

    @staticmethod
    def _energy_def() -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                )
            ]
        )

    def test_ranked_self_image_virial(self) -> None:
        """A self image contributes strain but no net force or virial transfer."""
        coord = torch.tensor(
            [[0, 0, 0], [1, 0, 0]], dtype=torch.float64, device=env.DEVICE
        )
        # The geometry of the energy and the physical image vectors under
        # strain can differ both in precision and by a fixed site offset.
        vec = coord.new_tensor(
            [[1, 0, 1], [0, 4, 0]], dtype=torch.float32, requires_grad=True
        )
        physical = coord.new_tensor([[1, 0, 0], [0, 1, 0]])
        graph = NeighborGraph(
            n_node=torch.tensor([2], device=env.DEVICE),
            edge_index=torch.tensor([[1, 1], [0, 1]], device=env.DEVICE),
            edge_vec=vec,
            edge_mask=torch.ones(2, dtype=torch.bool, device=env.DEVICE),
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

    def test_multihop_energy_center(self) -> None:
        """A two-hop energy transfers the full virial to the distant atom."""
        index = torch.tensor([[1, 2], [0, 1]], device=env.DEVICE)
        owned = index.new_tensor([1])
        for mode in ("molecule", "graph", "argument"):
            with self.subTest(mode=mode):
                coord = torch.tensor(
                    [[2, 0, 0], [3, 0, 0], [5, 0, 0]],
                    dtype=torch.float64,
                    device=env.DEVICE,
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
                # Only the first site contributes. A ghost prediction must
                # seed neither the energy nor its coordinate-weighted moments.
                ghost = 0 if mode == "molecule" else 2
                atomic = value * coord.new_tensor([[1], [0], [ghost]])
                result = fit_output_to_model_output_graph(
                    {"energy": atomic},
                    self._energy_def(),
                    graph,
                    do_atomic_virial=True,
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
                # The center moment is fixed on the parameter backward.
                # Only F_2 x_2 contributes, giving -3 * 5.
                (dw,) = torch.autograd.grad(result["energy_derv_c"][2, 0, 0], weight)
                torch.testing.assert_close(dw, weight.new_tensor(-15.0))

    def test_empty_domain_gradients(self) -> None:
        """An empty rank retains zero parameter gradients through every derivative."""
        vec = torch.zeros((2, 3), device=env.DEVICE, requires_grad=True)
        weight = vec.new_tensor(1.0, requires_grad=True)
        graph = NeighborGraph(
            n_node=torch.tensor([0], device=env.DEVICE),
            edge_index=torch.zeros((2, 2), dtype=torch.int64, device=env.DEVICE),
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

    def test_force_precision_downcasts_inference_only(self) -> None:
        """``force_precision`` assembles force / virial in that dtype for
        inference, matching the fp64 assembly in content (the gradient carries
        only the model precision); it is ignored when a graph is retained, so
        training / double-backward keeps the fp64 leaf dtype.
        """
        torch.manual_seed(2)
        N = 6
        n_node = torch.tensor([N], dtype=torch.int64, device=env.DEVICE)
        coord = torch.randn(N, 3, dtype=torch.float64, device=env.DEVICE)
        src = torch.tensor([0, 1, 2, 3, 4, 5], device=env.DEVICE)
        dst = torch.tensor([1, 0, 3, 2, 5, 4], device=env.DEVICE)
        edge_index = torch.stack([src, dst], 0)
        edge_mask = torch.ones(src.shape[0], dtype=torch.bool, device=env.DEVICE)

        def deriv(force_precision: torch.dtype | None, create_graph: bool) -> tuple:
            ev = (coord[src] - coord[dst]).detach().requires_grad_(True)
            energy = (torch.sin(ev).sum(-1) ** 2).sum()
            return edge_energy_deriv(
                energy,
                NeighborGraph(n_node, edge_index, ev, edge_mask),
                do_atomic_virial=True,
                create_graph=create_graph,
                force_precision=force_precision,
            )

        f64, av64, gv64, _ = deriv(None, False)
        f32, av32, gv32, _ = deriv(torch.float32, False)
        # inference: force / virial are emitted in the requested precision ...
        self.assertEqual(f32.dtype, torch.float32)
        self.assertEqual(gv32.dtype, torch.float32)
        self.assertEqual(av32.dtype, torch.float32)
        # ... and match the fp64 assembly to the fp32 floor.
        torch.testing.assert_close(f32.double(), f64, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gv32.double(), gv64, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(av32.double(), av64, rtol=1e-5, atol=1e-5)
        # a retained graph keeps the fp64 leaf dtype (downcast suppressed).
        f_train, _, _, _ = deriv(torch.float32, True)
        self.assertEqual(f_train.dtype, torch.float64)

    def test_optional_virials(self) -> None:
        """A force-only pullback includes every topology without a strain derivative."""
        N = 3
        n_node = torch.tensor([N], dtype=torch.int64, device=env.DEVICE)
        coord = torch.randn(
            N, 3, dtype=torch.float64, device=env.DEVICE, requires_grad=True
        )
        edge_index = torch.tensor([[0, 1], [1, 0]], device=env.DEVICE)
        edge_mask = torch.ones(2, dtype=torch.bool, device=env.DEVICE)
        edge_vec = coord[edge_index[0]] - coord[edge_index[1]]
        box = torch.eye(3, dtype=coord.dtype, device=env.DEVICE)[None]
        atype = torch.zeros(N, dtype=torch.int64, device=env.DEVICE)
        topologies = releaf_topologies(
            {
                "mesh": build_mesh_grid(box, 0.5, coord),
                "pairs": build_pair_graph(coord, n_node, atype),
            }
        )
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
        torch.testing.assert_close(only_force, force)
        self.assertIsNone(av)
        self.assertIsNone(gv)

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

    @unittest.skipUnless(
        torch.cuda.is_available()
        and (FORCE_ASSEMBLY_TRITON_AVAILABLE or CUTILE_AVAILABLE),
        "an accelerated force-assembly backend and a CUDA device are required",
    )
    def test_accelerated_csr_paths_preserve_full_source_atom_virial(self) -> None:
        """The accelerated graph assembly matches the canonical CSR scatter."""
        device = torch.device("cuda")
        n_node = torch.tensor([3, 4], dtype=torch.int64, device=device)
        src = torch.tensor(
            [0, 1, 2, 1, 3, 4, 5, 6, 4, 3, 0],
            dtype=torch.int64,
            device=device,
        )
        dst = torch.tensor(
            [1, 2, 0, 0, 4, 5, 6, 3, 6, 5, 0],
            dtype=torch.int64,
            device=device,
        )
        edge_index = torch.stack([src, dst])
        edge_mask = torch.tensor([True] * 10 + [False], dtype=torch.bool, device=device)
        generator = torch.Generator(device=device).manual_seed(20260820)
        edge_value = torch.randn(
            src.shape[0], 3, dtype=torch.float32, device=device, generator=generator
        )
        edge_value[-1] = 100.0
        n_nodes = 9

        def run(
            triton_level: str,
            cutile_level: str,
            *,
            do_atomic_virial: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            edge_vec = edge_value.detach().clone().requires_grad_(True)
            energy = (edge_vec**3).sum()
            with mock.patch.dict(
                os.environ,
                {
                    "DP_TRITON_INFER": triton_level,
                    "DP_CUDA_INFER": "0",
                    "DP_CUTILE_INFER": cutile_level,
                },
            ):
                force, atom_virial, virial, _ = edge_energy_deriv(
                    energy,
                    attach_edge_csr(
                        NeighborGraph(n_node, edge_index, edge_vec, edge_mask), n_nodes
                    ),
                    node_capacity=n_nodes,
                    do_atomic_virial=do_atomic_virial,
                )
            return force, atom_virial, virial

        force_ref, atom_virial_ref, virial_ref = run("0", "0")
        edge_grad = torch.where(
            edge_mask[:, None], 3.0 * edge_value**2, torch.zeros_like(edge_value)
        )
        edge_virial = -torch.einsum("ek,ej->ekj", edge_grad, edge_value)
        expected_atom_virial = torch.zeros(
            n_nodes, 3, 3, dtype=edge_value.dtype, device=device
        )
        expected_atom_virial.index_add_(0, src, edge_virial)
        backends = []
        if FORCE_ASSEMBLY_TRITON_AVAILABLE:
            backends.append(("triton", "1", "0"))
        if CUTILE_AVAILABLE:
            backends.append(("cutile", "0", "1"))
        for backend, triton_level, cutile_level in backends:
            with self.subTest(backend=backend):
                force, atom_virial, virial = run(triton_level, cutile_level)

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
                self.assertIsNone(atom_virial_none)
                torch.testing.assert_close(
                    force_without_atomic, force, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    virial_without_atomic, virial, rtol=1e-5, atol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
