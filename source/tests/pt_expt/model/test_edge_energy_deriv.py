# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import os
import unittest
from unittest import (
    mock,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    build_mesh_grid,
    build_pair_graph,
)
from deepmd.pt_expt.kernels.cutile import (
    CUTILE_AVAILABLE,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    frame_scalar_sum,
    frame_scalar_sum_available,
)
from deepmd.pt_expt.kernels.triton.sezm.force_assembly import (
    FORCE_ASSEMBLY_TRITON_AVAILABLE,
)
from deepmd.pt_expt.model.edge_transform_output import (
    edge_energy_deriv,
    releaf_topologies,
)
from deepmd.pt_expt.runtime import (
    env,
)


class TestEdgeEnergyDeriv(unittest.TestCase):
    @unittest.skipUnless(
        frame_scalar_sum_available(),
        "the native frame scalar reduction is unavailable",
    )
    def test_frame_scalar_sum_ignores_padding_and_preserves_autograd(self) -> None:
        """The native frame reduction differentiates only its real node spans."""
        devices = ("cpu", "cuda") if env.DEVICE.type == "cuda" else ("cpu",)
        for device, counts in itertools.product(devices, ([0], [3], [2, 1])):
            with self.subTest(device=device, counts=counts):
                node_scalar = torch.arange(
                    5,
                    dtype=torch.float64,
                    device=device,
                    requires_grad=True,
                ).reshape(5, 1)
                n_node = torch.tensor(counts, dtype=torch.int64, device=device)
                reduced = frame_scalar_sum(node_scalar, n_node)

                offset = 0
                expected_values = []
                for count in counts:
                    expected_values.append(node_scalar[offset : offset + count].sum())
                    offset += count
                expected = torch.stack(expected_values).reshape(-1, 1)
                torch.testing.assert_close(reduced, expected)

                frame_weight = torch.arange(
                    1,
                    len(counts) + 1,
                    dtype=node_scalar.dtype,
                    device=node_scalar.device,
                ).reshape(-1, 1)
                (gradient,) = torch.autograd.grad(
                    (reduced * frame_weight).sum(), node_scalar
                )
                expected_gradient = torch.zeros_like(node_scalar)
                offset = 0
                for frame, count in enumerate(counts):
                    expected_gradient[offset : offset + count] = frame + 1
                    offset += count
                torch.testing.assert_close(gradient, expected_gradient)

    def test_force_matches_autograd_wrt_node_coords(self) -> None:
        """The graph force equals -dE/d(node coord): build edge_vec from node
        coords, so force from edge_energy_deriv == -autograd.grad(E, coords).
        """
        torch.manual_seed(0)
        N, nf = 5, 1
        n_node = torch.tensor([N], dtype=torch.int64, device=env.DEVICE)
        coord = torch.randn(
            N, 3, dtype=torch.float64, device=env.DEVICE, requires_grad=True
        )
        # a connected edge set (both directions), all real
        src = torch.tensor([0, 1, 1, 2, 3, 4], device=env.DEVICE)
        dst = torch.tensor([1, 0, 2, 1, 4, 3], device=env.DEVICE)
        edge_index = torch.stack([src, dst], 0)
        edge_mask = torch.ones(src.shape[0], dtype=torch.bool, device=env.DEVICE)
        edge_vec = coord[src] - coord[dst]  # differentiable wrt coord
        energy = (torch.sin(edge_vec).sum(-1) ** 2).sum()  # toy scalar energy
        force, av, gv, _ = edge_energy_deriv(
            energy, edge_vec, edge_index, edge_mask, n_node, do_atomic_virial=True
        )
        # reference physical force = -dE/d(coord)
        f_ref = -torch.autograd.grad(energy, coord, retain_graph=True)[0]
        torch.testing.assert_close(force, f_ref, rtol=1e-10, atol=1e-10)
        # atom-virial sums (per frame) to the global virial
        torch.testing.assert_close(av.sum(0), gv[0], rtol=1e-10, atol=1e-10)
        self.assertEqual(gv.shape, (nf, 3, 3))

    def test_padding_edges_contribute_nothing(self) -> None:
        """A masked guard edge with a huge edge_vec must not change force/virial."""
        torch.manual_seed(1)
        N = 4
        n_node = torch.tensor([N], dtype=torch.int64, device=env.DEVICE)
        coord = torch.randn(
            N, 3, dtype=torch.float64, device=env.DEVICE, requires_grad=True
        )
        src = torch.tensor([0, 1, 2], device=env.DEVICE)
        dst = torch.tensor([1, 2, 3], device=env.DEVICE)
        ev = coord[src] - coord[dst]
        # append a masked guard edge with a huge vec
        guard = torch.tensor(
            [[99.0, 99.0, 99.0]], dtype=torch.float64, device=env.DEVICE
        )
        edge_vec = torch.cat([ev, guard], 0).detach().requires_grad_(True)
        edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 3, 0]], device=env.DEVICE)
        edge_mask = torch.tensor([True, True, True, False], device=env.DEVICE)
        energy = (edge_vec**2).sum()
        force, av, gv, _ = edge_energy_deriv(
            energy, edge_vec, edge_index, edge_mask, n_node, do_atomic_virial=True
        )
        # run again with ONLY the real edges; results must match
        ev2 = edge_vec[:3].detach().requires_grad_(True)
        e2 = (ev2**2).sum()
        f2, av2, gv2, _ = edge_energy_deriv(
            e2, ev2, edge_index[:, :3], edge_mask[:3], n_node, do_atomic_virial=True
        )
        torch.testing.assert_close(force, f2, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gv, gv2, rtol=1e-12, atol=1e-12)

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

        def deriv(force_precision, create_graph):
            ev = (coord[src] - coord[dst]).detach().requires_grad_(True)
            energy = (torch.sin(ev).sum(-1) ** 2).sum()
            return edge_energy_deriv(
                energy,
                ev,
                edge_index,
                edge_mask,
                n_node,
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
        geometry = tuple(topologies.values())
        force, av, gv, _ = edge_energy_deriv(
            energy + topologies["mesh"].strain.sum(),
            edge_vec,
            edge_index,
            edge_mask,
            n_node,
            topologies=geometry,
        )
        self.assertIsNone(av)
        self.assertEqual(force.shape, (N, 3))
        self.assertEqual(gv.shape, (1, 3, 3))
        only_force, av, gv, _ = edge_energy_deriv(
            energy,
            edge_vec,
            edge_index,
            edge_mask,
            n_node,
            topologies=geometry,
            compute_virial=False,
        )
        torch.testing.assert_close(only_force, force)
        self.assertIsNone(av)
        self.assertIsNone(gv)

    def test_cpu_does_not_select_cutile_force_assembly(self) -> None:
        """A global cuTile level must not route CPU tensors to a CUDA kernel."""
        device = torch.device("cpu")
        n_node = torch.tensor([3], dtype=torch.int64, device=device)
        src = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
        dst = torch.tensor([1, 2, 0], dtype=torch.int64, device=device)
        edge_index = torch.stack([src, dst])
        edge_mask = torch.ones(src.shape[0], dtype=torch.bool, device=device)
        destination_order = torch.argsort(dst, stable=True)
        source_order = torch.argsort(src, stable=True)
        boundaries = torch.arange(4, dtype=torch.int64, device=device)
        destination_row_ptr = torch.searchsorted(
            dst.index_select(0, destination_order), boundaries
        )
        source_row_ptr = torch.searchsorted(
            src.index_select(0, source_order), boundaries
        )
        edge_value = torch.tensor(
            [[0.3, -0.2, 0.7], [-0.5, 0.4, 0.1], [0.8, -0.6, 0.2]],
            dtype=torch.float64,
            device=device,
        )

        def run(
            triton_level: int, cutile_enabled: bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            edge_vec = edge_value.clone().requires_grad_(True)
            energy = (edge_vec**2).sum()
            with (
                mock.patch(
                    "deepmd.pt_expt.model.edge_transform_output."
                    "fused_operators_enabled",
                    return_value=False,
                ),
                mock.patch(
                    "deepmd.pt_expt.model.edge_transform_output.triton_infer_level",
                    return_value=triton_level,
                ),
                mock.patch(
                    "deepmd.pt_expt.model.edge_transform_output.use_cutile_infer",
                    return_value=cutile_enabled,
                ),
            ):
                force, atom_virial, virial, _ = edge_energy_deriv(
                    energy,
                    edge_vec,
                    edge_index,
                    edge_mask,
                    n_node,
                    destination_order,
                    destination_row_ptr,
                    source_order,
                    source_row_ptr,
                    do_atomic_virial=True,
                    create_graph=False,
                )
            assert atom_virial is not None
            return force, atom_virial, virial

        reference = run(0, False)
        accelerated = run(1, True)
        for actual, expected in zip(accelerated, reference, strict=True):
            torch.testing.assert_close(actual, expected)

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
        boundaries = torch.arange(n_nodes + 1, dtype=src.dtype, device=device)
        destination_order = torch.argsort(dst, stable=True)
        source_order = torch.argsort(src, stable=True)
        destination_row_ptr = torch.searchsorted(
            dst.index_select(0, destination_order), boundaries
        )
        source_row_ptr = torch.searchsorted(
            src.index_select(0, source_order), boundaries
        )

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
                    edge_vec,
                    edge_index,
                    edge_mask,
                    n_node,
                    destination_order,
                    destination_row_ptr,
                    source_order,
                    source_row_ptr,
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
