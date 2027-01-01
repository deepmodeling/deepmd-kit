# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-contract regression tests for PyTorch tabulation custom ops."""

import unittest
from collections.abc import (
    Callable,
)

import torch

from deepmd.pt_expt.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)


@unittest.skipIf(not ENABLE_CUSTOMIZED_OP, "PyTorch customized OPs are not built")
@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestTabulateDeviceValidation(unittest.TestCase):
    """Check the device and storage contracts of native tabulation."""

    def setUp(self) -> None:
        self.table_info = torch.zeros(6, dtype=torch.float64, device="cpu")

    def _se_r_cuda_inputs(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build minimal valid SeR inputs for backward device checks."""
        table = torch.zeros((1, 132), dtype=torch.float64, device="cuda")
        table_info = torch.tensor(
            [0.0, 0.2, 0.4, 0.01, 0.1, -1.0],
            dtype=torch.float64,
            device="cpu",
        )
        em = torch.full(
            (1, 1),
            0.1,
            dtype=torch.float64,
            device="cuda",
            requires_grad=True,
        )
        return table, table_info, em

    @staticmethod
    def _offload_saved_tensor(
        target: torch.Tensor,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Pack one saved CUDA tensor on CPU to emulate a wiring mismatch."""
        target_data_ptr = target.data_ptr()

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.device.type == "cuda" and tensor.data_ptr() == target_data_ptr:
                return tensor.cpu()
            return tensor

        return pack

    def test_se_r_rejects_embedding_on_different_device(self) -> None:
        table = torch.zeros((1, 6), dtype=torch.float64, device="cpu")
        em = torch.zeros((1, 1), dtype=torch.float64, device="cuda")

        with self.assertRaisesRegex(
            RuntimeError, r"em must be on the same device as table"
        ):
            torch.ops.deepmd.tabulate_fusion_se_r(table, self.table_info, em, 1)

    def test_se_r_rejects_cpu_embedding_for_cuda_table(self) -> None:
        table = torch.zeros((1, 6), dtype=torch.float64, device="cuda")
        em = torch.zeros((1, 1), dtype=torch.float64, device="cpu")

        with self.assertRaisesRegex(
            RuntimeError, r"em must be on the same device as table"
        ):
            torch.ops.deepmd.tabulate_fusion_se_r(table, self.table_info, em, 1)

    def test_se_atten_rejects_optional_embedding_on_different_device(self) -> None:
        table = torch.zeros((1, 6), dtype=torch.float64, device="cuda")
        em_x = torch.zeros((1, 1), dtype=torch.float64, device="cuda")
        em = torch.zeros((1, 1, 1), dtype=torch.float64, device="cuda")
        two_embed = torch.zeros((1, 1), dtype=torch.float64, device="cpu")

        with self.assertRaisesRegex(
            RuntimeError, r"two_embed must be on the same device as table"
        ):
            torch.ops.deepmd.tabulate_fusion_se_atten(
                table,
                self.table_info,
                em_x,
                em,
                two_embed,
                1,
                True,
            )

    def test_se_t_variants_reject_embedding_on_different_device(self) -> None:
        table = torch.zeros((1, 6), dtype=torch.float64, device="cuda")
        em_x = torch.zeros((1, 1), dtype=torch.float64, device="cpu")
        em = torch.zeros((1, 1, 1), dtype=torch.float64, device="cuda")

        for op_name in ("tabulate_fusion_se_t", "tabulate_fusion_se_t_tebd"):
            with self.subTest(op_name=op_name):
                op = getattr(torch.ops.deepmd, op_name)
                with self.assertRaisesRegex(
                    RuntimeError, r"em_x must be on the same device as table"
                ):
                    op(table, self.table_info, em_x, em, 1)

    def test_se_r_rejects_strided_embedding(self) -> None:
        table, table_info, _ = self._se_r_cuda_inputs()
        em = table.new_zeros((1, 4))[:, ::2]
        with self.assertRaisesRegex(RuntimeError, "em must be contiguous"):
            torch.ops.deepmd.tabulate_fusion_se_r(table, table_info, em, 1)

    @unittest.skipUnless(torch.version.cuda, "Requires CUDA column tiling")
    def test_wide_se_a_graph_replays_gradients(self) -> None:
        """Capture a partial column tile and both derivatives on the caller stream."""
        width = 513
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Every output column is x**2 times the environment basis.
            table = torch.zeros((1, width * 6), dtype=torch.float64, device="cuda")
            table[0, 2::6] = 1
            info = self.table_info.new_tensor([0, 1, 1, 1, 1])
            x = table.new_full((1, 1), 0.25, requires_grad=True)
            basis = table.new_ones((1, 1, 25), requires_grad=True)
            dy = table.new_ones((1, 25, width), requires_grad=True)

            def evaluate() -> tuple[torch.Tensor, ...]:
                y = torch.ops.deepmd.tabulate_fusion_se_a(table, info, x, basis, width)[
                    0
                ]
                dx, db = torch.autograd.grad(y, (x, basis), dy, create_graph=True)
                (ddy,) = torch.autograd.grad(dx.sum() + db.sum(), dy)
                return y, dx, db, ddy

            evaluate()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = evaluate()
            for value in (0.5, 0.75):
                x.detach().fill_(value)
                graph.replay()
                expected = (
                    value**2,
                    2 * value * 25 * width,
                    value**2 * width,
                    2 * value + value**2,
                )
                for actual, ref in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(actual, torch.full_like(actual, ref))

    def test_se_r_backward_checks_saved_tensor_devices(self) -> None:
        table, table_info, em = self._se_r_cuda_inputs()
        pack = self._offload_saved_tensor(em)

        # saved_tensors_hooks models a copy/paste wiring error without asking
        # autograd to accept a gradient tensor on the wrong device.
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            descriptor = torch.ops.deepmd.tabulate_fusion_se_r(
                table, table_info, em, 1
            )[0]

        with self.assertRaisesRegex(
            RuntimeError, r"em must be on the same device as table"
        ):
            descriptor.sum().backward()

    def test_se_r_double_backward_checks_saved_tensor_devices(self) -> None:
        table, table_info, em = self._se_r_cuda_inputs()
        descriptor = torch.ops.deepmd.tabulate_fusion_se_r(table, table_info, em, 1)[0]
        pack = self._offload_saved_tensor(em)

        # The first backward creates TabulateFusionSeRGradOp; offloading the
        # tensor it saves makes its subsequent GradGrad device check observable.
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            (gradient,) = torch.autograd.grad(descriptor.sum(), em, create_graph=True)

        with self.assertRaisesRegex(
            RuntimeError, r"em must be on the same device as table"
        ):
            gradient.sum().backward()

    def test_table_info_remains_cpu_only(self) -> None:
        table = torch.zeros((1, 6), dtype=torch.float64, device="cuda")
        table_info = self.table_info.to("cuda")
        em = torch.zeros((1, 1), dtype=torch.float64, device="cuda")

        with self.assertRaisesRegex(RuntimeError, r"table_info must be on the CPU"):
            torch.ops.deepmd.tabulate_fusion_se_r(table, table_info, em, 1)


if __name__ == "__main__":
    unittest.main()
