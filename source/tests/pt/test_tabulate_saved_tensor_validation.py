# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate tensors restored by autograd before native tabulation dispatch."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DPDescrptSeA
from deepmd.dpmodel.utils.nlist import build_neighbor_list as dp_build_neighbor_list
from deepmd.dpmodel.utils.nlist import (
    extend_coord_with_ghosts as dp_extend_coord_with_ghosts,
)
from deepmd.dpmodel.utils.tabulate import tabulate_fusion as dpmodel_tabulate_fusion
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)
from deepmd.pt.entrypoints import compress as pt_compress
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.tabulate import (
    DPTabulate,
)
from deepmd.pt.utils.utils import (
    ActivationFn,
)
from deepmd.utils.tabulate import (
    BaseTabulate,
    _build_tabulate_grid,
)

pytestmark = pytest.mark.skipif(
    not ENABLE_CUSTOMIZED_OP, reason="PyTorch customized OPs are not built"
)

OP_NAMES = ("se_a", "se_atten", "se_t", "se_t_tebd", "se_r")


def _inputs(op_name: str) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...]]:
    """Use distinct buffers so a hook can identify every saved tensor."""
    tensors = {
        "table": torch.linspace(
            0.1, 0.9, 96, dtype=torch.float64, device=env.DEVICE
        ).reshape(8, 12),
        "table_info": torch.tensor(
            [0.0, 1.0, 2.0, 0.5, 0.5], dtype=torch.float64, device="cpu"
        ),
    }

    def data(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.full(
            shape, 0.3, dtype=torch.float64, device=env.DEVICE, requires_grad=True
        )

    if op_name == "se_r":
        tensors["em"] = data((2, 2))
        return tensors, (tensors["em"],)

    se_a = op_name in ("se_a", "se_atten")
    tensors["em_x"] = data((2, 2 if se_a else 4))
    tensors["em"] = data((2, 2, 4 if se_a else 2))
    inputs = (tensors["em_x"],)
    if op_name != "se_t_tebd":
        inputs += (tensors["em"],)
    if op_name == "se_atten":
        tensors["two_embed"] = data((4, 2))
        inputs += (tensors["two_embed"],)
    return tensors, inputs


def _forward(op_name: str, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    args = [tensors["table"], tensors["table_info"]]
    if op_name != "se_r":
        args.append(tensors["em_x"])
    args.append(tensors["em"])
    if op_name == "se_atten":
        args.append(tensors["two_embed"])
    args.append(2)
    if op_name == "se_atten":
        args.append(False)
    return getattr(torch.ops.deepmd, f"tabulate_fusion_{op_name}")(*args)[0]


@pytest.mark.parametrize("op_name", OP_NAMES)
@pytest.mark.parametrize("derivative_order", (1, 2))
@pytest.mark.parametrize(
    "invalid_tensor", ("table_info", "table", "embedding", "descriptor")
)
def test_rejects_invalid_saved_tensor(
    op_name: str, derivative_order: int, invalid_tensor: str
) -> None:
    """First and second derivatives must recheck restored buffer contracts."""
    tensors, inputs = _inputs(op_name)
    target_name = invalid_tensor
    if invalid_tensor == "embedding":
        target_name = "em" if op_name == "se_r" else "em_x"
    messages = {
        "table_info": "table_info must contain at least 5 values",
        "table": "table does not contain enough coefficients",
        "embedding": f"{target_name} must be rank 2",
        "descriptor": "descriptor must have shape",
    }
    unpack_count = 0

    def unpack(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal unpack_count
        target = tensors[target_name]
        if tensor.device != target.device or tensor.data_ptr() != target.data_ptr():
            return tensor
        unpack_count += 1
        if invalid_tensor == "table_info":
            # Keep the complete backing allocation: the pre-fix implementation
            # can demonstrate the missing guard without an out-of-allocation read.
            return tensor[:4]
        if invalid_tensor == "embedding":
            if op_name == "se_r":
                return tensor.reshape(-1)
            return tensor.reshape(-1)[:-1].reshape(1, -1)
        return tensor[:1]

    hooks = torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, unpack)
    if derivative_order == 1:
        with hooks:
            descriptor = _forward(op_name, tensors)
        tensors["descriptor"] = descriptor
        with pytest.raises(RuntimeError, match=messages[invalid_tensor]):
            torch.autograd.grad(descriptor.sum(), inputs)
    else:
        descriptor = _forward(op_name, tensors)
        tensors["descriptor"] = descriptor
        dy = torch.ones_like(descriptor, requires_grad=True)
        # Only the gradient op saves through the hook. Its inputs remain valid
        # for the first backward and become invalid when the second unpacks them.
        with hooks:
            gradients = torch.autograd.grad(descriptor, inputs, dy, create_graph=True)
        with pytest.raises(RuntimeError, match=messages[invalid_tensor]):
            torch.autograd.grad(sum(gradient.sum() for gradient in gradients), dy)
    assert unpack_count > 0


@pytest.mark.parametrize("op_name", OP_NAMES)
def test_forward_rejects_short_table_info(op_name: str) -> None:
    """Every forward op must reject table_info with fewer than 5 elements."""
    tensors, _ = _inputs(op_name)
    tensors["table_info"] = tensors["table_info"][:4]
    with pytest.raises(RuntimeError, match="table_info must contain at least 5 values"):
        _forward(op_name, tensors)


@pytest.mark.parametrize("op_name", OP_NAMES)
def test_forward_rejects_short_table(op_name: str) -> None:
    """Every forward op must enforce its exact table row requirement.

    With table_info = [0, 1, 2, 0.5, 0.5], non-symmetric ops require 4 rows
    while symmetric ops (se_t, se_t_tebd) require 8 rows, catching both a
    missing forward check and a flipped symmetric_range flag.
    """
    required_rows = 8 if op_name in ("se_t", "se_t_tebd") else 4
    tensors, _ = _inputs(op_name)
    tensors["table"] = tensors["table"][: required_rows - 1].contiguous()
    with pytest.raises(RuntimeError, match="table does not contain enough"):
        _forward(op_name, tensors)

    tensors["table"] = torch.zeros(
        (required_rows, 12), dtype=torch.float64, device=env.DEVICE
    )
    descriptor = _forward(op_name, tensors)
    assert descriptor.shape[-1] == 2


@pytest.mark.parametrize("op_name", ("se_a", "se_atten", "se_t", "se_t_tebd"))
def test_forward_rejects_short_em_x(op_name: str) -> None:
    """Forward ops consuming em_x must reject truncated em_x buffers."""
    tensors, _ = _inputs(op_name)
    tensors["em_x"] = tensors["em_x"].reshape(-1)[:-1].reshape(1, -1).contiguous()
    with pytest.raises(RuntimeError, match="em_x must be rank 2"):
        _forward(op_name, tensors)


@pytest.mark.parametrize("op_name", OP_NAMES)
def test_forward_rejects_mismatched_em_rank(op_name: str) -> None:
    """Every forward op must reject em tensors with the wrong rank."""
    tensors, _ = _inputs(op_name)
    if op_name == "se_r":
        tensors["em"] = tensors["em"].unsqueeze(-1).contiguous()
        expected_error = "em must be rank 2"
    else:
        tensors["em"] = tensors["em"].reshape(2, -1).contiguous()
        expected_error = "em must be rank 3"
    with pytest.raises(RuntimeError, match=expected_error):
        _forward(op_name, tensors)


@pytest.mark.parametrize("op_name", OP_NAMES)
def test_cpu_rejects_last_layer_size_above_int_max(op_name: str) -> None:
    """CPU forward, first-backward, and second-backward must reject widths > INT_MAX."""
    oversized = 2**31
    cpu_tensors = {
        "table": torch.zeros((8, 12), dtype=torch.float64, device="cpu"),
        "table_info": torch.tensor(
            [0.0, 1.0, 2.0, 0.5, 0.5], dtype=torch.float64, device="cpu"
        ),
    }

    def cpu_data(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.full(
            shape, 0.3, dtype=torch.float64, device="cpu", requires_grad=True
        )

    if op_name == "se_r":
        cpu_tensors["em"] = cpu_data((2, 2))
        inputs: tuple[torch.Tensor, ...] = (cpu_tensors["em"],)
    else:
        se_a = op_name in ("se_a", "se_atten")
        cpu_tensors["em_x"] = cpu_data((2, 2 if se_a else 4))
        cpu_tensors["em"] = cpu_data((2, 2, 4 if se_a else 2))
        inputs = (cpu_tensors["em_x"],)
        if op_name != "se_t_tebd":
            inputs += (cpu_tensors["em"],)
        if op_name == "se_atten":
            cpu_tensors["two_embed"] = cpu_data((4, 2))
            inputs += (cpu_tensors["two_embed"],)

    # Forward check on CPU with oversized last_layer_size (fails before allocation).
    args: list[object] = [cpu_tensors["table"], cpu_tensors["table_info"]]
    if op_name != "se_r":
        args.append(cpu_tensors["em_x"])
    args.append(cpu_tensors["em"])
    if op_name == "se_atten":
        args.append(cpu_tensors["two_embed"])
    args.append(oversized)
    if op_name == "se_atten":
        args.append(False)
    with pytest.raises(
        RuntimeError, match="last_layer_size exceeds the supported 32-bit integer range"
    ):
        getattr(torch.ops.deepmd, f"tabulate_fusion_{op_name}")(*args)

    # Backward & second-order backward checks via zero-atom oversized descriptor.
    for derivative_order in (1, 2):
        descriptor_ref: list[torch.Tensor] = []

        def unpack(tensor: torch.Tensor) -> torch.Tensor:
            if descriptor_ref and tensor.data_ptr() == descriptor_ref[0].data_ptr():
                bad_shape = (0, *tensor.shape[1:-1], oversized)
                return torch.empty(bad_shape, dtype=tensor.dtype, device=tensor.device)
            return tensor

        hooks = torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, unpack)
        if derivative_order == 1:
            with hooks:
                desc = _forward(op_name, cpu_tensors)
            descriptor_ref.append(desc)
            with pytest.raises(
                RuntimeError,
                match="last_layer_size exceeds the supported 32-bit integer range",
            ):
                torch.autograd.grad(desc.sum(), inputs)
        else:
            desc = _forward(op_name, cpu_tensors)
            descriptor_ref.append(desc)
            dy = torch.ones_like(desc, requires_grad=True)
            with hooks:
                grads = torch.autograd.grad(desc, inputs, dy, create_graph=True)
            with pytest.raises(
                RuntimeError,
                match="last_layer_size exceeds the supported 32-bit integer range",
            ):
                torch.autograd.grad(sum(g.sum() for g in grads), dy)


@pytest.mark.parametrize("op_name", OP_NAMES)
def test_rejects_flattened_table_index_range_above_int_max(op_name: str) -> None:
    """Forward, first-backward, and second-backward must reject 32-bit table overflow."""
    tensors, inputs = _inputs(op_name)
    huge_table_info = torch.tensor(
        [0.0, 200000000.0, 200000000.0, 1.0, 1.0],
        dtype=torch.float64,
        device="cpu",
    )

    bad_forward = dict(tensors)
    bad_forward["table_info"] = huge_table_info
    with pytest.raises(
        RuntimeError,
        match="required table size exceeds the supported 32-bit integer range",
    ):
        _forward(op_name, bad_forward)

    for derivative_order in (1, 2):
        table_info_ptr = tensors["table_info"].data_ptr()

        def unpack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.data_ptr() == table_info_ptr:
                return huge_table_info
            return tensor

        hooks = torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, unpack)
        if derivative_order == 1:
            with hooks:
                desc = _forward(op_name, tensors)
            with pytest.raises(
                RuntimeError,
                match="required table size exceeds the supported 32-bit integer range",
            ):
                torch.autograd.grad(desc.sum(), inputs)
        else:
            desc = _forward(op_name, tensors)
            dy = torch.ones_like(desc, requires_grad=True)
            with hooks:
                grads = torch.autograd.grad(desc, inputs, dy, create_graph=True)
            with pytest.raises(
                RuntimeError,
                match="required table size exceeds the supported 32-bit integer range",
            ):
                torch.autograd.grad(sum(g.sum() for g in grads), dy)


def test_forward_rejects_flattened_descriptor_index_range_above_int_max() -> None:
    """Forward ops must reject flattened descriptor extents > INT_MAX before allocation."""
    table = torch.zeros((8, 6 * 512), dtype=torch.float64, device=env.DEVICE)
    table_info = torch.tensor(
        [0.0, 1.0, 2.0, 0.5, 0.5], dtype=torch.float64, device="cpu"
    )
    empty_em_x_a = torch.zeros((1100000, 0), dtype=torch.float64, device=env.DEVICE)
    empty_em_a = torch.zeros((1100000, 0, 4), dtype=torch.float64, device=env.DEVICE)
    empty_two = torch.zeros((1100000, 0), dtype=torch.float64, device=env.DEVICE)

    with pytest.raises(
        RuntimeError,
        match="descriptor flattened index range exceeds the supported 32-bit integer range",
    ):
        torch.ops.deepmd.tabulate_fusion_se_a(
            table, table_info, empty_em_x_a, empty_em_a, 512
        )

    with pytest.raises(
        RuntimeError,
        match="descriptor flattened index range exceeds the supported 32-bit integer range",
    ):
        torch.ops.deepmd.tabulate_fusion_se_atten(
            table, table_info, empty_em_x_a, empty_em_a, empty_two, 512, True
        )

    with pytest.raises(
        RuntimeError,
        match="descriptor flattened index range exceeds the supported 32-bit integer range",
    ):
        torch.ops.deepmd.tabulate_fusion_se_t(
            table,
            table_info,
            torch.zeros((4200000, 0), dtype=torch.float64, device=env.DEVICE),
            torch.zeros((4200000, 0, 1), dtype=torch.float64, device=env.DEVICE),
            512,
        )


class _DummyTabulate(BaseTabulate):
    """Minimal concrete BaseTabulate for testing producer grid alignment."""

    def __init__(
        self,
        descrpt_type: str,
        lower: float,
        upper: float,
        data_type: type,
        last_layer_size: int = 2,
    ) -> None:
        super().__init__(
            descrpt=None, neuron=[last_layer_size], type_one_side=True, exclude_types=[]
        )
        self.descrpt_type = descrpt_type
        self.ntypes = 1
        self.sel_a = [1]
        self.table_size = 1
        self.data_type = data_type
        self.last_layer_size = last_layer_size
        self._lower_bound = lower
        self._upper_bound = upper

    def _get_env_mat_range(self, min_nbor_dist: float) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self._lower_bound], dtype=np.float64), np.array(
            [self._upper_bound], dtype=np.float64
        )

    @staticmethod
    def eval_embedding(xx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Channel 0: identity x; channel 1: smooth nonlinear tanh(0.3x) + 0.1x.

        Channel 0 catches any row-index shift at region boundaries immediately,
        while channel 1 catches wrong Hermite step widths (``tt``) at interval
        midpoints on both sides of each fine/coarse boundary.
        """
        x = np.asarray(xx, dtype=np.float64)
        t = np.tanh(0.3 * x)
        sech2 = 1.0 - t * t
        v0, d1_0, d2_0 = x, np.ones_like(x), np.zeros_like(x)
        v1 = t + 0.1 * x
        d1_1 = 0.3 * sech2 + 0.1
        d2_1 = -0.18 * t * sech2
        vals = np.stack([v0, v1], axis=-1)
        d1 = np.stack([d1_0, d1_1], axis=-1)
        d2 = np.stack([d2_0, d2_1], axis=-1)
        return vals, d1, d2

    def _make_data(
        self, xx: np.ndarray, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vals, d1, d2 = self.eval_embedding(xx)
        return (
            vals.astype(self.data_type, copy=True),
            d1.astype(self.data_type, copy=True),
            d2.astype(self.data_type, copy=True),
        )

    def _get_descrpt_type(self) -> str:
        return self.descrpt_type

    def _get_layer_size(self) -> int:
        return 1

    def _get_bias(self) -> dict:
        return {}

    def _get_matrix(self) -> dict:
        return {}

    def _convert_numpy_to_tensor(self) -> None:
        self._convert_numpy_float_to_int()


def _expected_extrapolated_values(
    xs: np.ndarray, min_bound: float, max_bound: float
) -> np.ndarray:
    """Reference embedding values with C1 linear extrapolation outside [min, max]."""
    vals, _, _ = _DummyTabulate.eval_embedding(xs)
    v_min, d_min, _ = _DummyTabulate.eval_embedding(np.array([min_bound]))
    v_max, d_max, _ = _DummyTabulate.eval_embedding(np.array([max_bound]))
    out = vals.copy()
    low_mask = xs < min_bound
    if np.any(low_mask):
        out[low_mask] = v_min[0] + d_min[0] * (xs[low_mask, None] - min_bound)
    high_mask = xs >= max_bound
    if np.any(high_mask):
        out[high_mask] = v_max[0] + d_max[0] * (xs[high_mask, None] - max_bound)
    return out


def _eval_native_op_per_sample(
    op_name: str,
    table: torch.Tensor,
    table_info: torch.Tensor,
    xs: np.ndarray,
    torch_dtype: torch.dtype,
) -> torch.Tensor:
    """Evaluate a native PyTorch tabulate op at scalar inputs ``xs``."""
    n = len(xs)
    if op_name == "se_r":
        em = torch.tensor(xs, dtype=torch_dtype, device=env.DEVICE).reshape(n, 1)
        out = torch.ops.deepmd.tabulate_fusion_se_r(table, table_info, em, 2)[0]
        return out[:, 0, :]
    if op_name in ("se_a", "se_atten"):
        em_x = torch.tensor(xs, dtype=torch_dtype, device=env.DEVICE).reshape(n, 1)
        em = torch.zeros((n, 1, 4), dtype=torch_dtype, device=env.DEVICE)
        em[:, 0, 0] = 1.0
        if op_name == "se_a":
            out = torch.ops.deepmd.tabulate_fusion_se_a(table, table_info, em_x, em, 2)[
                0
            ]
        else:
            # se_atten computes var * two_embed + var; zeros recover var directly.
            two_embed = torch.zeros((n, 2), dtype=torch_dtype, device=env.DEVICE)
            out = torch.ops.deepmd.tabulate_fusion_se_atten(
                table, table_info, em_x, em, two_embed, 2, False
            )[0]
        return out[:, 0, :]
    em_x = torch.tensor(xs, dtype=torch_dtype, device=env.DEVICE).reshape(n, 1)
    em = torch.ones((n, 1, 1), dtype=torch_dtype, device=env.DEVICE)
    op = getattr(torch.ops.deepmd, f"tabulate_fusion_{op_name}")
    out = op(table, table_info, em_x, em, 2)[0]
    return out.reshape(n, 2)


@pytest.mark.parametrize(
    ("descrpt_type", "lower", "upper", "extrapolate", "stride0", "dtype"),
    [
        # Documented non-divisible step: 1 / 0.009 = 111.111... collides at x = 1.
        ("A", 0.0, 1.0, 5.0, 0.009, np.float64),
        ("A", 0.0, 1.0, 5.0, 0.009, np.float32),
        ("R", 0.0, 1.0, 5.0, 0.009, np.float64),
        ("Atten", 0.0, 1.0, 5.0, 0.009, np.float64),
        # Genuinely non-divisible stride close to 0.001 must still be rejected.
        ("A", 0.0, 1.0, 5.0, 0.001001, np.float32),
        # Non-divisible span: (7 - (-3)) / 0.07 = 142.857... collides in both precisions.
        ("A", -3.0, 7.0, 5.0, 0.07, np.float64),
        ("A", -3.0, 7.0, 5.0, 0.07, np.float32),
        # Symmetric SE-T / SE-T-TEBD lower coarse mismatch: (-21 - (-105)) / 10 = 8.4.
        ("T", -21.0, 21.0, 5.0, 1.0, np.float64),
        ("T_TEBD", -21.0, 21.0, 5.0, 1.0, np.float64),
        # Symmetric fine region mismatch.
        ("T", -2.0, 2.0, 5.0, 0.09, np.float64),
        # Large float32 bounds must not inflate tolerance past stride (or mask
        # sub-ULP-of-origin residuals when start + count * stride rounds to end).
        ("A", 10000.0, 10001.0, 2.0, 0.009, np.float32),
        ("A", 10000.0, 10001.0, 2.0, 0.001001, np.float32),
        ("A", 2500.0, 2501.0, 2.0, 0.0009, np.float32),
        ("A", 0.0, 10000.0, 2.0, 0.001, np.float32),
    ],
)
def test_producer_rejects_misaligned_grids(
    descrpt_type: str,
    lower: float,
    upper: float,
    extrapolate: float,
    stride0: float,
    dtype: type,
) -> None:
    """BaseTabulate.build must reject grids that collide under native locators."""
    tab = _DummyTabulate(descrpt_type, lower, upper, dtype, last_layer_size=2)
    with pytest.raises(ValueError, match="Unsupported tabulation grid"):
        tab.build(
            min_nbor_dist=0.5,
            extrapolate=extrapolate,
            stride0=stride0,
            stride1=10.0 * stride0,
        )


@pytest.mark.parametrize(
    ("descrpt_type", "op_name", "lower", "upper", "extrapolate", "stride0", "dtype"),
    [
        ("A", "se_a", 0.0, 1.0, 5.0, 0.01, np.float64),
        ("A", "se_a", 0.0, 1.0, 5.0, 0.01, np.float32),
        # Standard documented decimal step 0.001 in float32 (1/float32(0.001) = 999.99994)
        # must work via 1-ULP downward stride resolution with consistent interval ownership.
        ("A", "se_a", 0.0, 1.0, 5.0, 0.001, np.float32),
        ("A", "se_a", 0.0, 1.0, 1.0, 0.001, np.float32),
        ("A", "se_a", -2.0, 5.0, 5.0, 0.001, np.float32),
        ("A", "se_a", -2.0, 5.0, 5.0, 0.01, np.float32),
        # Mathematically divisible 7 / 0.07 = 100 in float64 (where 7/0.07 = 99.99999999999999).
        ("A", "se_a", -2.0, 5.0, 5.0, 0.07, np.float64),
        ("A", "se_a", 0.0, 1.0, 1.0, 0.01, np.float64),
        ("A", "se_a", 0.0, 1.0, 2.5, 0.1, np.float64),
        ("R", "se_r", 0.0, 1.0, 5.0, 0.01, np.float64),
        ("R", "se_r", 0.0, 1.0, 5.0, 0.001, np.float32),
        ("R", "se_r", 0.0, 1.0, 1.0, 0.01, np.float64),
        ("Atten", "se_atten", 0.0, 1.0, 5.0, 0.01, np.float64),
        ("Atten", "se_atten", 0.0, 1.0, 5.0, 0.001, np.float32),
        ("T", "se_t", -2.0, 2.0, 5.0, 0.1, np.float64),
        ("T", "se_t", -2.0, 2.0, 5.0, 0.1, np.float32),
        ("T", "se_t", -2.0, 2.0, 5.0, 0.001, np.float32),
        # Lower coarse region [-2, -1] uses stride1 = 0.001 in float32.
        ("T", "se_t", -1.0, 1.0, 2.0, 0.0001, np.float32),
        ("T", "se_t", -2.0, 2.0, 1.0, 0.1, np.float64),
        ("T_TEBD", "se_t_tebd", -2.0, 2.0, 5.0, 0.1, np.float64),
        ("T_TEBD", "se_t_tebd", -2.0, 2.0, 5.0, 0.001, np.float32),
        ("T_TEBD", "se_t_tebd", -21.0, 21.0, 1.0, 0.1, np.float64),
    ],
)
def test_producer_to_native_op_boundary_accuracy(
    descrpt_type: str,
    op_name: str,
    lower: float,
    upper: float,
    extrapolate: float,
    stride0: float,
    dtype: type,
) -> None:
    """Compressed tables must agree numerically across every region boundary."""
    stride1 = 10.0 * stride0
    symmetric = descrpt_type in ("T", "T_TEBD")
    tab = _DummyTabulate(descrpt_type, lower, upper, dtype, last_layer_size=2)
    lowers, uppers = tab.build(
        min_nbor_dist=0.5, extrapolate=extrapolate, stride0=stride0, stride1=stride1
    )
    assert tab.stride0 > 0.0 and tab.stride1 > 0.0
    net = next(iter(tab.data))
    max_bound = float(uppers[net] * extrapolate)
    min_bound = -max_bound if symmetric else float(lowers[net])
    torch_dtype = torch.float32 if dtype is np.float32 else torch.float64
    table = torch.as_tensor(tab.data[net], dtype=torch_dtype, device=env.DEVICE)
    table_info = torch.tensor(
        [lowers[net], uppers[net], max_bound, tab.stride0, tab.stride1, -1.0],
        dtype=torch_dtype,
        device="cpu",
    )

    # Probe both sides of every region boundary (lower extrapolation, lower
    # coarse/fine boundary for symmetric ops, fine/upper coarse boundary
    # including the final representable float below upper, and upper/high-tail
    # extrapolation).
    fp = np.dtype(dtype).type
    probes = [
        min_bound - 0.35,
        min_bound,
        lower + 0.35 * stride0,
        upper - 0.5 * stride0,
        float(np.nextafter(fp(upper), fp(lower), dtype=fp)),
        upper,
        max_bound,
        max_bound + 0.45,
    ]
    if symmetric and lower > min_bound:
        probes.extend(
            [
                lower - 0.35 * stride1,
                float(np.nextafter(fp(lower), fp(min_bound), dtype=fp)),
                lower,
            ]
        )
    if max_bound > upper:
        probes.extend(
            [
                upper + 0.35 * stride1,
                max_bound - 0.35 * stride1,
            ]
        )
    xs = np.array(probes, dtype=dtype)
    expected_np = _expected_extrapolated_values(xs, min_bound, max_bound)
    expected_op_np = (
        expected_np * xs.astype(np.float64)[:, None]
        if op_name == "se_t"
        else expected_np
    )
    expected = torch.tensor(
        expected_op_np,
        dtype=torch_dtype,
        device=env.DEVICE,
    )
    actual = _eval_native_op_per_sample(op_name, table, table_info, xs, torch_dtype)
    atol = 2e-4 if dtype is np.float32 else 1e-7
    torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-5)

    # Non-symmetric producer tables must also match the dpmodel Array API path.
    if not symmetric:
        dp_out = dpmodel_tabulate_fusion(
            tab.data[net],
            table_info.numpy(),
            xs.reshape(-1, 1),
            2,
        )[:, 0, :]
        np.testing.assert_allclose(
            dp_out,
            expected_np,
            atol=atol,
            rtol=1e-5,
        )


def test_float32_full_model_compress_to_inference_step_001_and_nondivisible(
    tmp_path: Path,
) -> None:
    """Full Float32 model compression-to-inference with --step 0.001 and rejection of 0.009.

    Uses default descriptor stats (davg=0, dstd=1) with min_nbor_dist=1.0 so the
    tabulated fine domain is [lower=0, upper=1] in float32, directly reproducing
    the documented ``dp --pt compress --step 0.001`` scenario through model
    serialization, compression, reloading, and inference across both fine
    (r >= 1.0, s <= 1.0) and coarse (r < 1.0, s > 1.0) regions.
    """
    model_params = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut_smth": 5.5,
            "rcut": 6.0,
            "neuron": [6, 12],
            "axis_neuron": 4,
            "type_one_side": True,
            "seed": 42,
            "precision": "float32",
        },
        "fitting_net": {
            "neuron": [8, 8],
            "seed": 42,
            "precision": "float32",
        },
    }
    model = get_model(model_params).to(env.DEVICE)
    model.min_nbor_dist = torch.tensor(1.0, dtype=torch.float32, device=env.DEVICE)
    scripted = torch.jit.script(model)
    input_pth = tmp_path / "float32_se_e2_a.pth"
    compressed_pth = tmp_path / "float32_se_e2_a_compressed_001.pth"
    rejected_pth = tmp_path / "float32_se_e2_a_compressed_009.pth"
    torch.jit.save(scripted, str(input_pth))

    # Genuinely non-divisible step 0.009 on [0, 1] must be rejected at compression time.
    with pytest.raises(ValueError, match="Unsupported tabulation grid"):
        pt_compress.enable_compression(
            str(input_pth),
            str(rejected_pth),
            stride=0.009,
            extrapolate=5,
        )
    assert not rejected_pth.exists()

    # Documented decimal step 0.001 must compress, serialize, reload, and match inference.
    pt_compress.enable_compression(
        str(input_pth),
        str(compressed_pth),
        stride=0.001,
        extrapolate=5,
    )
    loaded = torch.jit.load(str(compressed_pth), map_location=env.DEVICE)

    # Verify the compressed table spans [0, 1, 5] and stores the 1-ULP aligned float32 stride.
    state = loaded.state_dict()
    info0 = state["atomic_model.descriptor.sea.compress_info.0"].detach().cpu().numpy()
    assert info0[0] == 0.0 and info0[1] == 1.0 and info0[2] == 5.0
    assert info0[3] == np.nextafter(np.float32(0.001), np.float32(0.0))

    # Frame 0: normal spacing (r = 1.25 -> s = 0.8 in fine region [0, 1]).
    # Frame 1: close pair (r = 0.65 -> s = 1.54 in coarse region [1, 5]) plus
    # boundary-adjacent pair (r = 1.0005 -> s = 0.9995 just below upper = 1.0).
    coords_list = [
        np.array(
            [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=np.float64
        ),
        np.array(
            [[0.0, 0.0, 0.0], [0.65, 0.0, 0.0], [0.0, 1.0005, 0.0]], dtype=np.float64
        ),
    ]
    box = torch.tensor(
        np.diag([15.0, 15.0, 15.0]).reshape(1, 9),
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1, 1]], dtype=torch.int64, device=env.DEVICE)

    for coords_np in coords_list:
        coords = torch.tensor(
            coords_np.reshape(1, 3, 3), dtype=torch.float64, device=env.DEVICE
        )
        ref = scripted(coords, atype, box)
        comp = loaded(coords, atype, box)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(comp[key], ref[key], atol=1e-4, rtol=1e-4)


def test_dpmodel_float32_compression_step_001_and_nondivisible() -> None:
    """Float32 dpmodel compression must accept step 0.001 and reject 0.009."""
    descrpt = DPDescrptSeA(
        rcut=6.0,
        rcut_smth=5.5,
        sel=[4, 4],
        neuron=[6, 12],
        axis_neuron=4,
        type_one_side=True,
        seed=42,
        precision="float32",
    )
    # Two frames probing fine region (r = 1.0005, s = 0.9995) and coarse region (r = 0.65, s = 1.54).
    coords = np.array(
        [[[0.0, 0.0, 0.0], [0.65, 0.0, 0.0], [0.0, 1.0005, 0.0]]], dtype=np.float32
    )
    atype = np.array([[0, 1, 1]], dtype=np.int32)
    box = np.diag([15.0, 15.0, 15.0]).reshape(1, 3, 3).astype(np.float32)

    def _eval(obj: DPDescrptSeA) -> np.ndarray:
        ext_c, ext_t, mapping = dp_extend_coord_with_ghosts(coords, atype, box, 6.0)
        nlist = dp_build_neighbor_list(ext_c, ext_t, 3, 6.0, [4, 4])
        out, _, _, _, _ = obj(ext_c, ext_t, nlist, mapping=mapping)
        return out

    ref = _eval(descrpt)

    with pytest.raises(ValueError, match="Unsupported tabulation grid"):
        descrpt.enable_compression(
            min_nbor_dist=1.0,
            table_extrapolate=5,
            table_stride_1=0.009,
            table_stride_2=0.09,
        )
    assert not descrpt.compress

    descrpt.enable_compression(
        min_nbor_dist=1.0,
        table_extrapolate=5,
        table_stride_1=0.001,
        table_stride_2=0.01,
    )
    comp = _eval(descrpt)
    np.testing.assert_allclose(comp, ref, atol=1e-4, rtol=1e-4)


def _build_legacy_se_a_hermite_table(
    vv: np.ndarray,
    dd: np.ndarray,
    d2: np.ndarray,
    lower: float,
    upper: float,
    extrapolate: float,
    stride0: float,
    stride1: float,
    last_layer_size: int,
    data_type: type,
) -> np.ndarray:
    """Assemble fifth-order Hermite spline coefficients using the legacy formula.

    Reproduces the pre-PR #5932 ``BaseTabulate`` row-count and interval-width
    calculation without calling ``_build_tabulate_grid`` or
    ``_resolve_aligned_stride`` so tests can construct genuine legacy compressed
    artifacts.
    """
    nspline = int((upper - lower) / stride0 + (extrapolate * upper - upper) / stride1)
    coeffs = np.zeros([nspline, 6 * last_layer_size], dtype=data_type)
    tt = np.full((nspline, last_layer_size), stride1, dtype=np.float64)
    tt[: int((upper - lower) / stride0), :] = stride0
    hh = vv[1 : nspline + 1, :last_layer_size] - vv[:nspline, :last_layer_size]

    coeffs[:, : 6 * last_layer_size : 6] = vv[:nspline, :last_layer_size]
    coeffs[:, 1 : 6 * last_layer_size : 6] = dd[:nspline, :last_layer_size]
    coeffs[:, 2 : 6 * last_layer_size : 6] = 0.5 * d2[:nspline, :last_layer_size]
    coeffs[:, 3 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**3)) * (
        20.0 * hh
        - (
            8.0 * dd[1 : nspline + 1, :last_layer_size]
            + 12.0 * dd[:nspline, :last_layer_size]
        )
        * tt
        - (3.0 * d2[:nspline, :last_layer_size] - d2[1 : nspline + 1, :last_layer_size])
        * tt
        * tt
    )
    coeffs[:, 4 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**4)) * (
        -30.0 * hh
        + (
            14.0 * dd[1 : nspline + 1, :last_layer_size]
            + 16.0 * dd[:nspline, :last_layer_size]
        )
        * tt
        + (
            3.0 * d2[:nspline, :last_layer_size]
            - 2.0 * d2[1 : nspline + 1, :last_layer_size]
        )
        * tt
        * tt
    )
    coeffs[:, 5 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**5)) * (
        12.0 * hh
        - 6.0
        * (dd[1 : nspline + 1, :last_layer_size] + dd[:nspline, :last_layer_size])
        * tt
        + (d2[1 : nspline + 1, :last_layer_size] - d2[:nspline, :last_layer_size])
        * tt
        * tt
    )
    return coeffs


def _build_legacy_pt_se_a_tables(
    descrpt: torch.nn.Module,
    min_nbor_dist: float,
    extrapolate: float,
    stride0: float,
    stride1: float,
) -> tuple[dict[str, torch.Tensor], dict[str, int], dict[str, int]]:
    """Build legacy pre-PR #5932 SE-A tables for a PyTorch descriptor."""
    data = descrpt.serialize()
    tab = DPTabulate(
        descrpt,
        data["neuron"],
        data["type_one_side"],
        data["exclude_types"],
        ActivationFn(data["activation_function"]),
    )
    lower, upper = tab._get_env_mat_range(min_nbor_dist)
    if lower.ndim > 1:
        lower = np.min(lower, axis=tuple(range(1, lower.ndim)))
        upper = np.max(upper, axis=tuple(range(1, upper.ndim)))

    lower_dict: dict[str, int] = {}
    upper_dict: dict[str, int] = {}
    table_data: dict[str, torch.Tensor] = {}
    for ii in range(tab.table_size):
        net = f"filter_-1_net_{ii}"
        idx = [
            (type_i, ii) not in tab.exclude_types and tab.sel_a[type_i] > 0
            for type_i in range(tab.ntypes)
        ]
        ll = int(np.min(lower[idx]))
        uu = int(np.max(upper[idx]))
        xx = np.arange(ll, uu, stride0, dtype=tab.data_type)
        xx = np.append(
            xx, np.arange(uu, extrapolate * uu, stride1, dtype=tab.data_type)
        )
        xx = np.append(xx, np.array([extrapolate * uu], dtype=tab.data_type))
        vv, dd, d2 = tab._make_data(xx, ii)
        coeffs = _build_legacy_se_a_hermite_table(
            vv,
            dd,
            d2,
            ll,
            uu,
            extrapolate,
            stride0,
            stride1,
            tab.last_layer_size,
            tab.data_type,
        )
        lower_dict[net] = ll
        upper_dict[net] = uu
        table_data[net] = torch.tensor(coeffs, device=env.DEVICE)
    return table_data, lower_dict, upper_dict


@pytest.mark.parametrize("precision", ("float64", "float32"))
def test_legacy_compressed_pth_loading_and_numerical_parity(
    tmp_path: Path, precision: str
) -> None:
    """Pin positive-control loading/parity for adequate legacy ``.pth`` archives.

    Also verifies that an inadequate legacy ``extrapolate=1`` archive (100 rows
    vs. 101 required rows) fails cleanly at inference and recovers when
    recompressed from the original uncompressed frozen model.
    """
    model_params = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut_smth": 5.5,
            "rcut": 6.0,
            "neuron": [6, 12],
            "axis_neuron": 4,
            "type_one_side": True,
            "seed": 42,
            "precision": precision,
        },
        "fitting_net": {
            "neuron": [8, 8],
            "seed": 42,
            "precision": precision,
        },
    }
    np_dtype = np.float32 if precision == "float32" else np.float64
    torch_dtype = torch.float32 if precision == "float32" else torch.float64

    uncompressed_model = get_model(model_params).to(env.DEVICE)
    uncompressed_model.min_nbor_dist = torch.tensor(
        1.0, dtype=torch_dtype, device=env.DEVICE
    )
    uncompressed_pth = tmp_path / f"uncompressed_{precision}.pth"
    torch.jit.save(torch.jit.script(uncompressed_model), str(uncompressed_pth))

    # Build an adequate legacy compressed archive (extrapolate=5, step=0.01 ->
    # 140 rows with raw unadjusted legacy strides in compress_info).
    legacy_model = get_model(model_params).to(env.DEVICE)
    legacy_model.load_state_dict(uncompressed_model.state_dict())
    legacy_model.min_nbor_dist = torch.tensor(1.0, dtype=torch_dtype, device=env.DEVICE)
    legacy_data, legacy_lower, legacy_upper = _build_legacy_pt_se_a_tables(
        legacy_model.atomic_model.descriptor,
        min_nbor_dist=1.0,
        extrapolate=5,
        stride0=0.01,
        stride1=0.1,
    )
    legacy_model.atomic_model.descriptor.sea.enable_compression(
        legacy_data, [5, 0.01, 0.1, -1], legacy_lower, legacy_upper
    )
    legacy_model.atomic_model.descriptor.compress = True
    legacy_pth = tmp_path / f"legacy_adequate_{precision}.pth"
    torch.jit.save(torch.jit.script(legacy_model), str(legacy_pth))

    # Verify the serialized archive contains the untouched legacy metadata/shape.
    reloaded_jit = torch.jit.load(str(legacy_pth), map_location=env.DEVICE)
    state = reloaded_jit.state_dict()
    info0 = state["atomic_model.descriptor.sea.compress_info.0"].detach().cpu().numpy()
    table0 = state["atomic_model.descriptor.sea.compress_data.0"].detach().cpu().numpy()
    assert info0.tolist()[:5] == pytest.approx(
        [0.0, 1.0, 5.0, float(np_dtype(0.01)), float(np_dtype(0.1))]
    )
    assert info0[3] == np_dtype(0.01)
    assert info0[4] == np_dtype(0.1)
    assert table0.shape == (140, 6 * 12)

    # Positive control: load through DeepPot and confirm numerical parity across
    # both fine (r >= 1.0) and coarse (r < 1.0) neighbor distances.
    dp_ref = DeepPot(str(uncompressed_pth))
    dp_legacy = DeepPot(str(legacy_pth))
    box = np.diag([15.0, 15.0, 15.0]).reshape(1, 9)
    atype = [0, 1, 1]
    coords_frames = [
        np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [0.0, 1.5, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.65, 0.0, 0.0], [0.0, 1.005, 0.0]]),
    ]
    atol = 1e-4 if precision == "float32" else 1e-6
    rtol = 1e-4 if precision == "float32" else 1e-5
    for coords in coords_frames:
        e_ref, f_ref, v_ref = dp_ref.eval(coords.reshape(1, -1), box, atype)
        e_leg, f_leg, v_leg = dp_legacy.eval(coords.reshape(1, -1), box, atype)
        np.testing.assert_allclose(e_leg, e_ref, atol=atol, rtol=rtol)
        np.testing.assert_allclose(f_leg, f_ref, atol=atol, rtol=rtol)
        np.testing.assert_allclose(v_leg, v_ref, atol=atol, rtol=rtol)

    # Negative control: a legacy extrapolate=1 archive has only 100 rows while
    # the native high-tail locator reaches index 100 (101 rows required).
    short_legacy_model = get_model(model_params).to(env.DEVICE)
    short_legacy_model.load_state_dict(uncompressed_model.state_dict())
    short_legacy_model.min_nbor_dist = torch.tensor(
        1.0, dtype=torch_dtype, device=env.DEVICE
    )
    short_data, short_lower, short_upper = _build_legacy_pt_se_a_tables(
        short_legacy_model.atomic_model.descriptor,
        min_nbor_dist=1.0,
        extrapolate=1,
        stride0=0.01,
        stride1=0.1,
    )
    assert short_data["filter_-1_net_0"].shape[0] == 100
    short_legacy_model.atomic_model.descriptor.sea.enable_compression(
        short_data, [1, 0.01, 0.1, -1], short_lower, short_upper
    )
    short_legacy_model.atomic_model.descriptor.compress = True
    short_legacy_pth = tmp_path / f"legacy_short_extrap1_{precision}.pth"
    torch.jit.save(torch.jit.script(short_legacy_model), str(short_legacy_pth))

    dp_short_legacy = DeepPot(str(short_legacy_pth))
    with pytest.raises(
        RuntimeError, match="table does not contain enough coefficients"
    ):
        dp_short_legacy.eval(coords_frames[0].reshape(1, -1), box, atype)

    # Documented recovery: recompressing from the original uncompressed frozen
    # model produces an adequately sized 101-row table that loads and matches.
    recompressed_pth = tmp_path / f"recompressed_extrap1_{precision}.pth"
    pt_compress.enable_compression(
        str(uncompressed_pth),
        str(recompressed_pth),
        stride=0.01,
        extrapolate=1,
    )
    dp_recomp = DeepPot(str(recompressed_pth))
    e_ref, f_ref, v_ref = dp_ref.eval(coords_frames[0].reshape(1, -1), box, atype)
    e_rec, f_rec, v_rec = dp_recomp.eval(coords_frames[0].reshape(1, -1), box, atype)
    np.testing.assert_allclose(e_rec, e_ref, atol=atol, rtol=rtol)
    np.testing.assert_allclose(f_rec, f_ref, atol=atol, rtol=rtol)
    np.testing.assert_allclose(v_rec, v_ref, atol=atol, rtol=rtol)
    # High-tail input (r = 0.65 -> s = 1.54 > max = 1.0) must evaluate safely
    # using the 101st row (index 100) without error.
    e_tail, f_tail, v_tail = dp_recomp.eval(coords_frames[1].reshape(1, -1), box, atype)
    assert np.all(np.isfinite(e_tail))
    assert np.all(np.isfinite(f_tail))
    assert np.all(np.isfinite(v_tail))


def test_legacy_locator_unchanged_for_adequate_float32_step_001_table() -> None:
    """Keep legacy native ``locate_xx`` semantics unchanged for adequate tables.

    An older ``float32`` table with raw ``stride0 = float32(0.001)`` and 1400
    rows satisfies ``required_rows == 1399``, so it must still execute and
    preserve ``first_upper = int(1.0f / 0.001f) == 999`` at ``x = 1.0``.
    """
    stride0 = 0.001
    stride1 = 0.01
    xx = np.arange(0.0, 1.0, stride0, dtype=np.float32)
    xx = np.append(xx, np.arange(1.0, 5.0, stride1, dtype=np.float32))
    xx = np.append(xx, np.array([5.0], dtype=np.float32))
    vv, dd, d2 = _DummyTabulate.eval_embedding(xx)
    legacy_table = _build_legacy_se_a_hermite_table(
        vv.astype(np.float32),
        dd.astype(np.float32),
        d2.astype(np.float32),
        0.0,
        1.0,
        5.0,
        stride0,
        stride1,
        last_layer_size=2,
        data_type=np.float32,
    )
    assert legacy_table.shape == (1400, 12)

    table = torch.as_tensor(legacy_table, dtype=torch.float32, device=env.DEVICE)
    # Raw unadjusted float32(0.001) stride — NOT the new 1-ULP adjusted stride.
    table_info = torch.tensor(
        [0.0, 1.0, 5.0, stride0, stride1, -1.0], dtype=torch.float32, device="cpu"
    )
    xs = np.array([0.25, 0.75, 1.0], dtype=np.float32)
    actual = _eval_native_op_per_sample("se_a", table, table_info, xs, torch.float32)

    # Fine-region probes match the analytic embedding.
    fine_expected = torch.tensor(
        _expected_extrapolated_values(xs[:2], 0.0, 5.0),
        dtype=torch.float32,
        device=env.DEVICE,
    )
    torch.testing.assert_close(actual[:2], fine_expected, atol=2e-4, rtol=1e-5)
    # At x = 1.0 (dx = 0 in the upper coarse branch), unchanged locate_xx reads
    # row 999's constant term (a0 = legacy_table[999, 0::6]), NOT row 1000.
    row_999_a0 = torch.as_tensor(
        legacy_table[999, 0::6], dtype=torch.float32, device=env.DEVICE
    )
    torch.testing.assert_close(actual[2], row_999_a0, atol=1e-6, rtol=1e-6)


def test_producer_large_float32_bounds_resolves_divisible_stride_and_rejects_raw() -> (
    None
):
    """At large float32 bounds, raw 0.001f must fail direct validation and step down in build."""
    with pytest.raises(ValueError, match="Unsupported tabulation grid"):
        _build_tabulate_grid(10000.0, 10001.0, 10005.0, 0.001, 0.01, False, np.float32)

    tab = _DummyTabulate("A", 10000.0, 10001.0, np.float32, last_layer_size=2)
    lowers, uppers = tab.build(
        min_nbor_dist=0.5,
        extrapolate=1.001,
        stride0=0.001,
        stride1=0.01,
    )
    assert tab.stride0 < float(np.float32(0.001))
    net = next(iter(tab.data))
    max_bound = float(uppers[net] * 1.001)
    table = torch.as_tensor(tab.data[net], dtype=torch.float32, device=env.DEVICE)
    table_info = torch.tensor(
        [lowers[net], uppers[net], max_bound, tab.stride0, tab.stride1, -1.0],
        dtype=torch.float32,
        device="cpu",
    )
    probes = np.array(
        [
            10000.0,
            10000.5,
            np.nextafter(np.float32(10001.0), np.float32(10000.0)),
            10001.0,
        ],
        dtype=np.float32,
    )
    actual = _eval_native_op_per_sample(
        "se_a", table, table_info, probes, torch.float32
    )
    expected = torch.tensor(
        _expected_extrapolated_values(probes, 10000.0, max_bound),
        dtype=torch.float32,
        device=env.DEVICE,
    )
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-5)
