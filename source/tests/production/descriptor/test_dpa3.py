# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.dpa3 import (
    DescrptDPA3,
)

from ...seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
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
    compress: int = 0,
    edge_rate: int = 1,
    split: bool = False,
    messages: int = 1,
    dynamic: bool = False,
    residual: str = "const",
    charge_spin: bool = False,
    default: list[float] | None = None,
    seed: int = GLOBAL_SEED,
) -> DescrptDPA3:
    repflow = RepFlowArgs(
        n_dim=20,
        e_dim=10,
        a_dim=8,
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
        smooth_edge_update=True,
        use_dynamic_sel=dynamic,
    )
    return DescrptDPA3(
        NTYPES,
        repflow=repflow,
        precision=precision,
        add_chg_spin_ebd=charge_spin,
        default_chg_spin=default,
        seed=seed,
    ).to(env.DEVICE)


@pytest.mark.parametrize(
    ("update_angle", "compress", "edge_rate", "split", "messages", "residual"),
    [
        (False, 0, 1, False, 1, "norm"),
        (True, 0, 1, False, 2, "const"),
        (True, 1, 1, False, 1, "const"),
        (True, 1, 2, False, 2, "norm"),
        (True, 1, 1, True, 2, "const"),
        (True, 1, 2, True, 1, "norm"),
    ],
)
def test_consistency(
    update_angle: bool,
    compress: int,
    edge_rate: int,
    split: bool,
    messages: int,
    residual: str,
) -> None:
    descriptor = _descriptor(
        update_angle=update_angle,
        compress=compress,
        edge_rate=edge_rate,
        split=split,
        messages=messages,
        residual=residual,
    )
    check_consistency(descriptor, atol=1e-8)


@pytest.mark.parametrize("default", [None, [5.0, 1.0]])
def test_consistency_chg_spin(default: list[float] | None) -> None:
    descriptor = _descriptor(charge_spin=True, default=default)
    charge_spin = torch.tensor([[5, 1]], dtype=torch.float64, device=env.DEVICE)
    check_consistency(descriptor, atol=1e-8, charge_spin=charge_spin.expand(2, -1))
    graph, types = sample_graph(descriptor, "float64")
    restored = DescrptDPA3.deserialize(descriptor.serialize()).to(env.DEVICE)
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


def test_empty_angular_prefix() -> None:
    """An empty prefix and a cutoff below every bond leave the same projection."""
    coord = torch.tensor(
        [[[0, 0, 0], [0, 1, 0], [0, 0, 1]]],
        device=env.DEVICE,
        dtype=torch.float64,
        requires_grad=True,
    )
    atype = torch.tensor([[0, 0, 1]], device=env.DEVICE)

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
        ).to(env.DEVICE)
        graph = build_bounded_graph(
            coord, atype, None, RCUT, NSEL, edge_dtype=coord.dtype
        )
        result = descriptor.call_graph(graph, atype.flatten())
        loss = result.invariant.sum() + result.rot_mat.sum()
        return result.invariant, result.rot_mat, torch.autograd.grad(loss, coord)[0]

    torch.testing.assert_close(features(0), features(2), rtol=0, atol=1e-12)


@pytest.mark.parametrize(("messages", "dynamic"), [(1, False), (2, False), (2, True)])
def test_make_fx(messages: int, dynamic: bool) -> None:
    descriptor = _descriptor(messages=messages, dynamic=dynamic)
    set_statistics(descriptor)
    check_gradients(descriptor, atol=1e-8)


@pytest.mark.parametrize("shared_level", [0, 1])
def test_share_params(shared_level: int) -> None:
    first = _descriptor()
    second = _descriptor(seed=GLOBAL_SEED + 1)
    set_statistics(first)
    second.share_params(first, shared_level=shared_level)
    assert first.type_embedding is second.type_embedding
    assert (first.repflows is second.repflows) == (shared_level == 0)
    with pytest.raises(NotImplementedError):
        second.share_params(first, shared_level=2)


@pytest.mark.parametrize("use_loc_mapping", [True, False])
def test_has_message_passing_across_ranks(use_loc_mapping: bool) -> None:
    """DPA3 always reports message passing; cross-rank only when
    ``use_loc_mapping=False`` (so per-layer node embeddings must flow
    via MPI ghost exchange instead of a local gather).
    """
    import copy

    from deepmd.dpmodel.model.model import (
        get_model,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa3",
            "repflow": {
                "n_dim": 8,
                "e_dim": 6,
                "a_dim": 4,
                "nlayers": 1,
                "e_rcut": 4.0,
                "e_rcut_smth": 0.5,
                "e_sel": 8,
                "a_rcut": 3.5,
                "a_rcut_smth": 0.5,
                "a_sel": 4,
                "axis_neuron": 4,
                "update_angle": False,
            },
            "use_loc_mapping": use_loc_mapping,
        },
        "fitting_net": {"neuron": [16, 16], "seed": 1},
    }
    model = get_model(copy.deepcopy(config))
    desc = model.atomic_model.descriptor
    assert desc.has_message_passing() is True
    assert desc.has_message_passing_across_ranks() is (not use_loc_mapping)
