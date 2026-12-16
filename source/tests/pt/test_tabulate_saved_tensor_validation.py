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
from deepmd.utils.tabulate import (
    BaseTabulate,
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
