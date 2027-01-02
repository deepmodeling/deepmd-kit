# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
    RepFlowArgs,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    compute_exp_sw,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStat,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.descriptors.invariants.descriptor_checks import (
    NSEL,
    NTYPES,
    RCUT,
    RCUT_SMTH,
    check_consistency,
    check_export,
    check_gradients,
    sample_graph,
    set_statistics,
)


def _descriptor(
    precision: str = "float64",
    *,
    update_angle: bool = True,
    angle_width: int = 8,
    compress: int = 0,
    edge_rate: int = 1,
    split: bool = False,
    optim_update: bool = True,
    messages: int = 1,
    dynamic: bool = False,
    residual: str = "const",
    charge_spin: bool = False,
    default: list[float] | None = None,
) -> DescrptDPA3:
    repflow = RepFlowArgs(
        n_dim=20,
        e_dim=10,
        a_dim=angle_width,
        nlayers=3,
        e_rcut=RCUT,
        e_rcut_smth=RCUT_SMTH,
        e_sel=NSEL,
        a_rcut=RCUT - 0.1,
        a_rcut_smth=RCUT_SMTH,
        a_sel=NSEL - 1,
        a_compress_rate=compress,
        a_compress_e_rate=edge_rate,
        a_compress_use_split=split,
        n_multi_edge_message=messages,
        axis_neuron=4,
        update_angle=update_angle,
        update_style="res_residual",
        update_residual_init=residual,
        optim_update=optim_update,
        smooth_edge_update=True,
        use_dynamic_sel=dynamic,
    )
    return DescrptDPA3(
        NTYPES,
        repflow=repflow,
        precision=precision,
        add_chg_spin_ebd=charge_spin,
        default_chg_spin=default,
        seed=GLOBAL_SEED,
    ).to(default_device())


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"update_angle": False, "residual": "norm"}, id="fixed-angle"),
        pytest.param({"messages": 2}, id="two-messages"),
        pytest.param({"compress": 1}, id="compress"),
        pytest.param(
            {"compress": 1, "edge_rate": 2, "messages": 2, "residual": "norm"},
            id="compress-edge",
        ),
        pytest.param({"compress": 1, "split": True, "messages": 2}, id="split"),
        pytest.param(
            {"compress": 1, "edge_rate": 2, "split": True, "residual": "norm"},
            id="split-edge",
        ),
        pytest.param(
            {"angle_width": 6, "compress": 2, "edge_rate": 2, "split": True},
            id="split-odd-projection",
        ),
        pytest.param(
            {
                "angle_width": 4,
                "compress": 8,
                "edge_rate": 4,
                "split": True,
                "optim_update": False,
            },
            id="split-zero-width-unoptimized",
        ),
        pytest.param(
            {
                "angle_width": 4,
                "compress": 8,
                "edge_rate": 4,
                "split": False,
                "optim_update": False,
            },
            id="compress-zero-width-unoptimized",
        ),
    ],
)
def test_consistency(options: dict) -> None:
    descriptor = _descriptor(**options)
    check_consistency(descriptor, atol=1e-8)


@pytest.mark.parametrize("default", [None, [5.0, 1.0]])
def test_consistency_chg_spin(default: list[float] | None) -> None:
    descriptor = _descriptor(charge_spin=True, default=default)
    charge_spin = torch.tensor([[5, 1]], dtype=torch.float64, device=default_device())
    check_consistency(descriptor, atol=1e-8, charge_spin=charge_spin.expand(2, -1))
    graph, types = sample_graph(descriptor, "float64")
    restored = DescrptDPA3.deserialize(descriptor.serialize()).to(default_device())
    if default is None:
        with pytest.raises(ValueError, match="charge_spin"):
            restored.call_graph(graph, types)
    else:
        torch.testing.assert_close(
            restored.call_graph(graph, types),
            descriptor.call_graph(graph, types, charge_spin=charge_spin),
            rtol=0.0,
            atol=1e-8,
        )


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(prec: str) -> None:
    check_export(_descriptor(prec), prec)


def test_image_owners_are_frame_local() -> None:
    """An unmapped image is a vacant slot even next to another charged frame."""
    flow = RepFlowArgs(
        n_dim=8,
        e_dim=4,
        a_dim=4,
        nlayers=1,
        e_sel=1,
        a_sel=1,
        axis_neuron=2,
        smooth_edge_update=True,
        use_dynamic_sel=True,
    )
    descriptor = DescrptDPA3(1, flow, seed=5, add_chg_spin_ebd=True)
    coord = torch.tensor(
        [[[0.0, 0, 0], [1.5, 0, 0]]] * 2, dtype=torch.float64, device=default_device()
    )
    types = torch.zeros((2, 2), dtype=torch.int64, device=default_device())
    slots = torch.ones((2, 1, 1), dtype=torch.int64, device=default_device())
    charge_spin = torch.tensor([[1, 1], [0, 1]], device=default_device())
    mapping = torch.tensor([[0, 0], [0, -1]], device=default_device())
    actual = descriptor(coord, types, slots, mapping, charge_spin=charge_spin)
    expected = descriptor(
        coord[1:], types[1:], -slots[1:], mapping[:1], charge_spin=charge_spin[1:]
    )
    for index in (0, 1):
        torch.testing.assert_close(
            actual[index][1:], expected[index], atol=1e-14, rtol=0
        )
    assert actual[-1].shape == (1,)
    assert actual[-1][0] > 0


def test_empty_angular_prefix() -> None:
    """An empty prefix and a cutoff below every bond leave the same projection."""
    coord = torch.tensor(
        [[[0, 0, 0], [0, 1, 0], [0, 0, 1]]],
        device=default_device(),
        dtype=torch.float64,
        requires_grad=True,
    )
    atype = torch.tensor([[0, 0, 1]], device=default_device())

    def features(a_sel: int) -> tuple[torch.Tensor, ...]:
        descriptor = DescrptDPA3(
            NTYPES,
            repflow=RepFlowArgs(
                n_dim=8,
                e_dim=6,
                a_dim=4,
                nlayers=2,
                e_rcut=RCUT,
                e_rcut_smth=RCUT_SMTH,
                e_sel=NSEL,
                a_rcut=0.9,
                a_rcut_smth=0.8,
                a_sel=a_sel,
                smooth_edge_update=True,
                use_dynamic_sel=True,
            ),
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(default_device())
        graph = build_bounded_graph(
            coord, atype, None, RCUT, NSEL, edge_dtype=coord.dtype
        )
        result = descriptor.call_graph(graph, atype.flatten())
        loss = result.invariant.sum() + result.rot_mat.sum()
        return result.invariant, result.rot_mat, torch.autograd.grad(loss, coord)[0]

    torch.testing.assert_close(features(0), features(2), rtol=0, atol=1e-12)


@pytest.mark.parametrize(("messages", "dynamic"), [(1, False), (2, True)])
def test_make_fx(messages: int, dynamic: bool) -> None:
    descriptor = _descriptor(messages=messages, dynamic=dynamic)
    set_statistics(descriptor)
    check_gradients(descriptor, atol=1e-8)


@pytest.mark.parametrize("split", [True, False])
def test_zero_width_angle_compression_parity(split: bool) -> None:
    """Zero-width compressed channels agree between optimized and direct paths."""
    optimized = _descriptor(
        angle_width=4, compress=8, edge_rate=4, split=split, optim_update=True
    )
    direct = _descriptor(
        angle_width=4, compress=8, edge_rate=4, split=split, optim_update=False
    )
    set_statistics(optimized)
    set_statistics(direct)
    graph, types = sample_graph(optimized, "float64")
    torch.testing.assert_close(
        direct.call_graph(graph, types),
        optimized.call_graph(graph, types),
        rtol=0.0,
        atol=1e-12,
    )


def test_frozen_electronic_projections() -> None:
    """Frozen embeddings and projections retain their weights through a reload."""
    descriptor = DescrptDPA3(
        1,
        RepFlowArgs(nlayers=1, n_dim=8, e_dim=4, a_dim=4),
        add_chg_spin_ebd=True,
        trainable=False,
        seed=GLOBAL_SEED,
    )
    for model in (descriptor, DescrptDPA3.deserialize(descriptor.serialize())):
        for layer in (model.chg_embedding, model.spin_embedding, model.mix_cs_mlp):
            assert not any(weight.requires_grad for weight in layer.parameters())
        residuals = list(model.repflows.layers[0].n_residual)
        assert residuals and all(weight.requires_grad for weight in residuals)


def test_projection_width_follows_the_block() -> None:
    """A one-column weight must never broadcast across the configured channels."""
    descriptor = DescrptDPA3(
        1, RepFlowArgs(nlayers=1, n_dim=8, e_dim=4, a_dim=4), add_chg_spin_ebd=True
    )
    for path, expected in (
        (
            ("repflow_variable", "repflow_layers", 0, "node_self_mlp"),
            r"RepFlowLayer\[0\].node_self_mlp.w",
        ),
        (("repflow_variable", "edge_embd"), "edge_embd.w"),
        (("mix_cs_mlp",), "mix_cs_mlp.w"),
    ):
        record = descriptor.serialize()
        layer = record
        for key in path:
            layer = layer[key]
        values = layer["@variables"]
        values["w"] = values["w"][:, :1]
        values["b"] = values["b"][:1]
        with pytest.raises(ValueError, match=expected):
            DescrptDPA3.deserialize(record)
    record = descriptor.serialize()
    stats = record["repflow_variable"]["@variables"]
    stats["davg"] = stats["davg"][:, :1]
    with pytest.raises(ValueError, match="davg"):
        DescrptDPA3.deserialize(record)


def test_fixed_scale_and_switch_precision() -> None:
    """Check the stored scale and the active smoothing interval."""
    with pytest.raises(ValueError, match="fix_stat_std"):
        DescrptDPA3(1, {"fix_stat_std": 1e-50}, precision="float32")
    for exponential in (False, True):
        with pytest.raises(ValueError, match="finite"):
            DescrptDPA3(1, {"use_exp_switch": exponential, "e_rcut_smth": np.nan})


def test_exp_switch_input_stats_and_archive_preservation(tmp_path: Path) -> None:
    """Exponential switch stats match raw environment rows and keep saved weights."""
    coord = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    atype = np.zeros((1, 2), dtype=np.int64)
    nlist = np.array([[[1, -1], [0, -1]]])
    cache = DirectoryCache(str(tmp_path), "a")

    hashes = {}
    fitted = {}
    for use_exp in (False, True):
        flow = RepFlowArgs(
            e_rcut=3.0,
            e_rcut_smth=2.0,
            e_sel=2,
            a_rcut=2.0,
            a_rcut_smth=1.0,
            a_sel=1,
            n_dim=8,
            e_dim=6,
            a_dim=4,
            nlayers=1,
            use_exp_switch=use_exp,
            fix_stat_std=0.0,
        )
        descriptor = DescrptDPA3(1, flow, env_protection=0.1, seed=GLOBAL_SEED)
        block = descriptor.repflows
        hashes[use_exp] = str(cache.scope(EnvMatStat(block).settings()))
        descriptor.compute_input_stats([{"coord": coord, "atype": atype}], cache)
        raw = block.env_mat_edge.call(coord, atype, nlist)[0]
        fitted[use_exp] = block.stddev.cpu().numpy().copy()
        np.testing.assert_allclose(
            fitted[use_exp][0, :, 0], raw[..., 0].std(), rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            fitted[use_exp][0, :, 1:],
            np.sqrt(np.square(raw[..., 1:]).mean()),
            rtol=1e-14,
            atol=1e-14,
        )

        # Reloading from the shared cache retrieves the matching switch statistics.
        cached = DescrptDPA3(1, flow, env_protection=0.1, seed=GLOBAL_SEED)
        cached.compute_input_stats([], cache)
        np.testing.assert_array_equal(
            cached.repflows.stddev.cpu().numpy(), fitted[use_exp]
        )

        record = descriptor.serialize()
        assert record["repflow_variable"]["env_mat"]["use_exp_switch"] is use_exp
        assert record["repflow_variable"]["env_mat"]["protection"] == 0.1

    assert hashes[True] != hashes[False]
    sw = float(compute_exp_sw(np.array(2.0), 2.0, 3.0))
    radial_val = sw / (2.0 + 0.1)
    angular_val = sw * 2.0 / ((2.0 + 0.1) ** 2)
    np.testing.assert_allclose(fitted[True][0, :, 0], radial_val / 2.0, rtol=1e-14)
    np.testing.assert_allclose(
        fitted[True][0, :, 1:], angular_val / np.sqrt(6.0), rtol=1e-14
    )

    # Restoring a legacy record keeps its recorded normalization and weights.
    pt_flow = RepFlowArgs(
        e_rcut=3.0,
        e_rcut_smth=2.0,
        e_sel=2,
        a_rcut=2.0,
        a_rcut_smth=1.0,
        a_sel=1,
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=1,
        use_exp_switch=True,
        fix_stat_std=0.0,
    )
    pt_descriptor = DescrptDPA3(1, pt_flow, seed=GLOBAL_SEED).to(default_device())
    legacy_std = torch.as_tensor(
        fitted[False],
        dtype=pt_descriptor.repflows.stddev.dtype,
        device=default_device(),
    )
    with torch.no_grad():
        pt_descriptor.repflows.stddev.copy_(legacy_std)
    legacy_record = pt_descriptor.serialize()
    legacy_record["repflow_variable"]["env_mat"]["use_exp_switch"] = False
    restored = DescrptDPA3.deserialize(legacy_record).to(default_device())
    assert restored.repflows.use_exp_switch is True
    assert restored.repflows.env_mat_edge.use_exp_switch is True
    torch.testing.assert_close(restored.repflows.stddev, legacy_std, rtol=0.0, atol=0.0)
    graph = build_bounded_graph(
        torch.as_tensor(coord, dtype=torch.float64, device=default_device()),
        torch.as_tensor(atype, dtype=torch.int64, device=default_device()),
        None,
        3.0,
        2,
        edge_dtype=torch.float64,
    )
    torch.testing.assert_close(
        restored.call_graph(
            graph, torch.as_tensor(atype.ravel(), device=default_device())
        ),
        pt_descriptor.call_graph(
            graph, torch.as_tensor(atype.ravel(), device=default_device())
        ),
        rtol=0.0,
        atol=0.0,
    )


def test_dpa3_mapped_images_use_their_local_owner() -> None:
    """Looking up an image by its owner or by its element yields the same features."""
    positions = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    slots = np.array([[[1, 2, -1, -1], [0, 2, -1, -1]]])
    inputs = [
        to_torch_tensor(value)
        for value in (positions, np.array([[0, 1, 0]]), slots, np.array([[0, 1, 0]]))
    ]
    outputs = []
    for local in (False, True):
        descriptor = DescrptDPA3(
            ntypes=2,
            repflow=RepFlowArgs(
                n_dim=8,
                e_dim=4,
                a_dim=4,
                nlayers=1,
                e_rcut=4.0,
                e_rcut_smth=0.5,
                e_sel=4,
                a_rcut=4.0,
                a_rcut_smth=0.5,
                a_sel=3,
                axis_neuron=2,
                update_angle=False,
            ),
            use_loc_mapping=local,
            seed=17,
        )
        outputs.append(descriptor(*inputs))
    torch.testing.assert_close(*outputs)
    # Misassigning the last image to the other element changes its message.
    wrong = inputs[-1].clone()
    wrong[0, -1] = 1
    mismatched = descriptor(*inputs[:-1], wrong)
    assert not torch.allclose(outputs[-1][0], mismatched[0])
