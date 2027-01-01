# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.local.selection import (
    ordered_edge_view,
)
from deepmd.execution.exchange.local import (
    BorderPlan,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa3 import (
    EXCHANGE_CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import (
    native_spin_config,
)
from tests.python.execution.graph_inputs.border_plans import (
    self_exchange,
)
from tests.python.execution.graph_inputs.bridging import (
    _bridged_model,
    _dpa4c_model,
)
from tests.support.execution.tracing import (
    graph_example,
    trace_graph,
)


def _arguments(
    inputs: GraphInputs, plan: BorderPlan
) -> tuple[torch.Tensor | None, ...]:
    return (
        *inputs.tensor_args(magnetic=inputs.spin is not None),
        plan.send_nodes,
        plan.swaps,
        plan.communicator,
    )


@pytest.mark.native_cpu_ci
def test_border_program_round_trip(tmp_path: Path) -> None:
    """Self exchange must reproduce the periodic image owners on all outputs."""
    model = build(copy.deepcopy(EXCHANGE_CONFIG)).to(default_device()).eval()

    # In a ten-angstrom cell each atom sees only the other atom's image.
    # Distinct species make a reversed exchange visible in the energy.
    nloc = 2
    coord = torch.zeros((1, 4, 3), dtype=torch.float64, device=default_device())
    coord[0, :, 0] = coord.new_tensor([1.0, 9.0, 11.0, -1.0])
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=default_device())
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    (owned,) = torch.where(batch.graph.edge_index[1] < nloc)
    graph = GraphInputs.from_graph(
        ordered_edge_view(batch.graph, owned),
        batch.atype,
        n_local=atype.new_tensor([nloc]),
    )
    mapping = atype.new_tensor([0, 1, 0, 1])
    owners = mapping[nloc:].to(torch.int32)
    expected = graph.evaluate(
        model, {}, comm_dict={"owner_index": mapping}, do_atomic_virial=True
    )

    plan = self_exchange(owners, nloc, 2)
    traced = trace_graph(model, graph, border=plan, do_atomic_virial=True)
    args = _arguments(graph, plan)
    shape = [None] * len(args)
    shape[-2] = {0: torch.export.Dim("swaps", min=1)}
    program = torch.export.export(
        traced, args, dynamic_shapes=tuple(shape), strict=False
    )
    path = tmp_path / "border.pt2"
    torch._inductor.aoti_compile_and_package(program, package_path=str(path))
    loaded = torch._inductor.aoti_load_package(str(path))
    for nswap in (1, 2, 6):
        actual = loaded(*_arguments(graph, self_exchange(owners, nloc, nswap)))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
    owners.copy_(owners.flip(0))
    swapped = loaded(*_arguments(graph, plan))
    assert not torch.allclose(swapped["energy"], expected["energy"], rtol=0, atol=1e-10)


@pytest.mark.native_ci
@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_bridged_trace_exchanges_features(kind: str) -> None:
    """Both directions of halo exchange survive the trace."""
    model = _bridged_model() if kind == "dpa4" else _dpa4c_model(bridged=True, blocks=2)
    sample = graph_example(
        model, nframes=1, nloc=7, dtype=torch.float64, device=torch.device("cpu")
    )
    plan = self_exchange(torch.tensor([0], dtype=torch.int32), 6, 1)
    traced = trace_graph(model, sample, border=plan)
    targets = {str(node.target) for node in traced.graph.nodes}
    assert "deepmd.border_exchange_backward.default" in targets
    assert "deepmd.border_exchange.default" in targets


@pytest.mark.native_ci
def test_graph_with_comm_n_local_is_separate_device_input() -> None:
    """Owned-node reductions use a device count and atom parameters use all rows."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["fitting_net"]["numb_aparam"] = 1
    model = build(config).eval()
    # Site three is part of the connected cluster. Removing it from the
    # owned prefix changes the reduction while the same two ghosts exchange.
    nlocal, nghost = 4, 2
    sample = graph_example(
        model,
        nframes=1,
        nloc=nlocal + nghost,
        dtype=torch.float64,
        device=default_device(),
    )
    aparam = sample.aparam
    assert aparam.shape == (nlocal + nghost, 1)
    owners = torch.arange(nghost, dtype=torch.int32, device=default_device())

    traced = trace_graph(
        model, sample, do_atomic_virial=True, border=self_exchange(owners, nlocal, 2)
    )

    def run(n_local_val: int, nswap: int) -> torch.Tensor:
        comm = self_exchange(owners, nlocal, nswap)
        sample.graph.n_local.fill_(n_local_val)
        out = traced(*_arguments(sample, comm))
        return out["energy"]

    e_full = run(nlocal, 1)
    torch.testing.assert_close(run(nlocal, 2), e_full)
    e_fewer = run(nlocal - 1, 2)
    assert torch.isfinite(e_full).all() and torch.isfinite(e_fewer).all()
    assert not torch.allclose(e_full, e_fewer), (
        "owned-energy reduction must consume the dedicated n_local input"
    )

    aparam[nlocal - 1] = 1.0
    assert not torch.allclose(run(nlocal, 1), e_full)
    torch.testing.assert_close(run(nlocal - 1, 2), e_fewer)
    aparam[nlocal - 1] = 0.0
    aparam[nlocal] = 1.0
    torch.testing.assert_close(run(nlocal, 1), e_full)


@pytest.mark.parametrize(
    ("kind", "blocks", "reads_border"),
    [
        pytest.param("dpa4", 2, True, marks=pytest.mark.native_ci),
        ("dpa4c", 1, False),
        pytest.param("dpa4c", 2, True, marks=pytest.mark.native_ci),
    ],
)
def test_native_spin_graph_lower_takes_border_plan(
    kind: str, blocks: int, reads_border: bool
) -> None:
    """The native-spin ABI includes the border plan for inter-block exchange."""
    if kind == "dpa4c":
        config = native_spin_config()
    else:
        config = dpa4_model_config()
        config.pop("type")
        config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    config["descriptor"]["n_blocks"] = blocks
    model = build(config).to(default_device()).eval()
    assert model.atomic_model.has_message_passing_across_ranks() is reads_border
    sample = graph_example(
        model,
        nframes=1,
        nloc=7,
        dtype=torch.float64,
        device=default_device(),
        spin=torch.ones(7, 3, dtype=torch.float64, device=default_device()),
    )
    plan = self_exchange(
        torch.tensor([0], device=default_device(), dtype=torch.int32), 6, 1
    )
    traced = trace_graph(model, sample, border=plan)
    targets = {str(node.target) for node in traced.graph.nodes}
    assert ("deepmd.border_exchange.default" in targets) is reads_border
    result = traced(*_arguments(sample, plan))
    assert {"energy", "force", "force_mag", "mask_mag"} <= result.keys()
