# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph program round trips with inter-rank communication.

The regular and MPI programs must agree when the single-rank exchange
reproduces the mapping from ghost atoms to their local owners.
"""

import copy
import json
import os
import zipfile
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.graph.selection import (
    ordered_edge_view,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.programs.layout import (
    graph_fields,
)
from deepmd.execution.programs.metadata import (
    Communication,
    communication,
    program_metadata,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.inputs import (
    TraceInputs,
    graph_inputs,
)
from deepmd.export.serialization import (
    deserialize_to_file,
)

from ...cases.data.exchange import (
    _self_exchange,
)
from ...cases.deployment.generators.gen_common import (
    model_record,
)
from ...cases.models.bounded_descriptors import (
    DPA2_CONFIG,
)
from ...cases.models.dpa1 import (
    DPA1_CONFIG,
)
from ...cases.models.dpa3 import (
    EXCHANGE_CONFIG,
)
from ...cases.models.dpa4 import (
    dpa4_model_config,
)
from ...cases.models.dpa4c import (
    native_spin_config,
)
from ..support.bridged import (
    _bridged_model,
    _dpa4c_model,
)
from .export_helpers import (
    graph_example,
    trace_model,
)


@pytest.mark.parametrize(
    "aoti",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.environ.get("CI") == "true",
                reason="AOTInductor compilation runs locally.",
            ),
        ),
    ],
    ids=["raw_program", "pt2_package"],
)
def test_border_program_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aoti: bool
) -> None:
    """Self exchange must reproduce the periodic image owners on all outputs."""
    model = get_model(copy.deepcopy(EXCHANGE_CONFIG)).to(DEVICE).eval()
    data = {"model": model.serialize()}

    # In a ten-angstrom cell each atom sees only the other atom's image.
    # Distinct species make a reversed exchange visible in the energy.
    nloc = 2
    coord = torch.zeros((1, 4, 3), dtype=torch.float64, device=DEVICE)
    coord[0, :, 0] = coord.new_tensor([1.0, 9.0, 11.0, -1.0])
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=DEVICE)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    (owned,) = torch.where(batch.graph.edge_index[1] < nloc)
    graph = GraphInputs.from_graph(
        ordered_edge_view(batch.graph, owned),
        batch.atype,
        n_local=atype.new_tensor([nloc]),
    )
    mapping = atype.new_tensor([0, 1, 0, 1])
    owners = mapping[nloc:].to(device="cpu", dtype=torch.int32)
    expected = graph.evaluate(
        model, {}, comm_dict={"owner_index": mapping}, do_atomic_virial=True
    )

    if aoti:
        from torch._inductor import (
            aoti_load_package,
        )

        path = str(tmp_path / "test_dpa3.pt2")
        deserialize_to_file(path, data, do_atomic_virial=True)
        border_path = tmp_path / "border.pt2"
        with zipfile.ZipFile(path) as archive:
            assert {name.partition("/")[0] for name in archive.namelist()} == {"model"}
            meta = json.loads(archive.read("model/extra/metadata.json"))
            border_path.write_bytes(
                archive.read("model/data/deepmd/forward_lower_with_comm.pt2")
            )
        regular = aoti_load_package(path)
        sample = graph_inputs(graph, owner_index=mapping)
        torch.testing.assert_close(regular(*sample.args), expected, rtol=0, atol=1e-10)
        monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
        with_comm = aoti_load_package(str(border_path))
    else:
        lower = trace_model(data, with_comm=True, do_atomic_virial=True)
        meta = lower.metadata
        # Round-trip the individual ExportedProgram outside a deployment package.
        border_path = tmp_path / "border.pte"
        torch.export.save(lower.program, border_path)
        with_comm = torch.export.load(border_path).module()

    assert meta["lower_input_kind"] == "graph"
    assert meta["bounded_neighbors"] and meta["graph_reads_owner"]
    assert meta["has_comm_artifact"] is True
    args = graph.tensor_args(magnetic=False)
    for nswap in (1, 2, 6):
        result = with_comm(*args, *_self_exchange(owners, nloc, nswap))
        torch.testing.assert_close(result, expected, rtol=0, atol=1e-10)

    owners.copy_(owners.flip(0))
    swapped = with_comm(*args, *_self_exchange(owners, nloc, 2))
    assert not torch.allclose(swapped["energy"], expected["energy"], rtol=0, atol=1e-10)


def test_border_inputs_without_ghosts() -> None:
    """Empty swaps retain valid host addresses and leave the node rows intact."""
    inputs = TraceInputs()
    inputs.add_communication(nloc=4, nghost=0, nswap=5)
    send_list, send_proc, recv_proc, send_num, recv_num, comm, nlocal, nghost = (
        inputs.args
    )
    assert all(value.device.type == "cpu" for value in inputs.args)
    for value in (send_list, send_proc, recv_proc, send_num, recv_num):
        assert value.shape == (5,)
    assert torch.all(send_list != 0)
    assert not send_num.any() and not recv_num.any()
    assert comm.shape == (1,)
    assert nlocal.item() == 4
    assert nghost.item() == 0

    rows = torch.arange(12, dtype=torch.float64, device=DEVICE).reshape(4, 3)
    result = torch.ops.deepmd_export.border_op(
        *inputs.args[:5], rows.clone(), *inputs.args[5:]
    )
    torch.testing.assert_close(result, rows)


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_bridged_export_traces_exchange(kind: str) -> None:
    """Both directions of the halo exchange survive the distributed trace."""
    model = _bridged_model() if kind == "dpa4" else _dpa4c_model(bridged=True, blocks=2)
    assert communication(model, "graph") is Communication.SEPARATE
    lower = trace_model(
        {"model": model.serialize()}, with_comm=True, lower_kind="graph"
    )
    targets = {str(node.target) for node in lower.program.graph.nodes}
    assert "deepmd_export.border_op_backward.default" in targets
    assert "deepmd_export.border_op.default" in targets


@pytest.mark.parametrize(
    ("model_kind", "lower_kind", "expected"),
    [
        ("hybrid", "graph", Communication.SEPARATE),
        ("dpa4-local", "graph", Communication.LOCAL),
        ("dpa4", "graph", Communication.SEPARATE),
        ("dpa4", "dpa_canonical", Communication.MAIN),
        ("dpa1", "graph", Communication.LOCAL),
        ("dpa2", "graph", Communication.SEPARATE),
        ("linear-two-dpa2", "graph", Communication.SEPARATE),
    ],
)
def test_communication_by_lower(
    model_kind: str, lower_kind: str, expected: Communication
) -> None:
    """The model and lower determine where cross-rank exchange takes place."""
    if model_kind == "hybrid":
        config = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "hybrid",
                "list": [
                    {
                        "type": "se_e2_a",
                        "sel": [12, 12],
                        "rcut": 4.0,
                        "rcut_smth": 0.5,
                        "neuron": [4, 8],
                        "axis_neuron": 4,
                        "seed": 1,
                    },
                    copy.deepcopy(EXCHANGE_CONFIG["descriptor"]),
                ],
            },
            "fitting_net": {"neuron": [8, 8], "seed": 1},
        }
        model = get_model(config).to("cpu").eval()
    elif model_kind == "linear-two-dpa2":
        model = get_model(
            {
                "type": "linear_ener",
                "type_map": DPA2_CONFIG["type_map"],
                "models": [copy.deepcopy(DPA2_CONFIG) for _ in range(2)],
                "weights": "mean",
            }
        )
    elif model_kind in ("dpa4", "dpa4-local"):
        config = dpa4_model_config()
        if model_kind == "dpa4-local":
            # Without the environment seed the first block needs only atom types.
            config["descriptor"].update(n_blocks=1, use_env_seed=False)
        model = get_model(config)
        metadata = program_metadata(model)
        assert metadata["has_message_passing"] is (model_kind == "dpa4")
    elif model_kind == "dpa1":
        model = get_model(copy.deepcopy(DPA1_CONFIG))
    else:
        model = get_model(copy.deepcopy(DPA2_CONFIG))
    assert communication(model, lower_kind) is expected


def test_graph_with_comm_n_local_is_separate_device_input() -> None:
    """Owned-node reductions use a device count and atom parameters use all rows."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["fitting_net"]["numb_aparam"] = 1
    model = get_model(config).eval()
    lower = trace_model(
        serialize_model(model, config),
        with_comm=True,
        do_atomic_virial=True,
        lower_kind="graph",
    )
    args, _ = lower.program.example_inputs
    assert lower.input_names[2] == "n_local"
    assert args[2].device.type == DEVICE.type
    assert all(t.device.type == "cpu" for t in args[-8:])
    loaded = lower.program.module()
    assert lower.input_names == (
        *graph_fields(magnetic=False),
        "send_list",
        "send_proc",
        "recv_proc",
        "send_num",
        "recv_num",
        "communicator",
        "nlocal",
        "nghost",
    )

    # Site three is part of the connected cluster. Removing it from the
    # owned prefix changes the reduction while the same two ghosts exchange.
    nlocal, nghost = 4, 2
    sample = graph_example(
        model, nframes=1, nloc=nlocal + nghost, dtype=torch.float64, device=DEVICE
    )
    aparam = sample.named()["aparam"]
    assert aparam.shape == (nlocal + nghost, 1)
    owners = torch.arange(nghost, dtype=torch.int32, device="cpu")

    def run(n_local_val: int, nswap: int) -> torch.Tensor:
        comm = _self_exchange(owners, nlocal, nswap)
        sample.named()["n_local"].fill_(n_local_val)
        out = loaded(*sample.args, *comm)
        return out["energy"]

    e_full = run(nlocal, 1)
    torch.testing.assert_close(run(nlocal, 2), e_full)
    e_fewer = run(nlocal - 1, 2)
    assert torch.isfinite(e_full).all() and torch.isfinite(e_fewer).all()
    assert not torch.allclose(e_full, e_fewer), (
        "owned-energy reduction must consume the dedicated n_local input"
    )

    aparam.fill_(1.0)
    assert not torch.allclose(run(nlocal, 1), e_full)


@pytest.mark.parametrize(
    ("kind", "blocks", "reads_border"),
    [("dpa4", 2, True), ("dpa4c", 1, False), ("dpa4c", 2, True)],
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
    data = model_record(config)
    lower = trace_model(data, lower_kind="graph")
    assert lower.metadata["graph_main_halo"] is reads_border
    assert lower.metadata["has_comm_artifact"] is False
    assert lower.metadata["has_message_passing"] is reads_border
    assert lower.metadata["spin_scheme"] == "native"
    assert "virtual_scale" not in lower.metadata
    expected = graph_fields(magnetic=True)
    if reads_border:
        expected += ("communicator", "halo_send", "halo_swaps")
    assert lower.input_names == expected
    for key in ("energy", "force", "force_mag", "mask_mag"):
        assert key in lower.metadata["output_keys"], (
            f"{key} missing from the graph-spin outputs"
        )
