# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect a portable model without loading the training backend."""

import json
import textwrap
import zipfile
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)


@pytest.mark.usefixtures("isolated_logging")
def test_serialization_tree(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    layer = {
        "activation_function": "tanh",
        "resnet": True,
        "@variables": {"w": np.full((3, 2), 3.0), "b": np.full((3,), 4.0)},
    }
    model = {"@class": "some_class", "type": "some_type", "layers": [layer, layer]}
    expected = textwrap.dedent("""\
        some_class some_type (size=18)
        └──layers -> ListNode (size=18)
           └──0, 1 -> Node (size=9)""")
    path = str(tmp_path / "model.dp")
    save_dp_model(path, {"model": model})
    main(["show", path, "serialization-tree", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["tasks"]["Default"]["serialization-tree"] == expected


@pytest.mark.usefixtures("isolated_logging")
def test_show_deployment_without_torch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Text omits unrecorded optional deployment fields; JSON retains null."""

    def tensor(dtype: str, shape: list[int | str], stride: list[int | str]) -> dict:
        return {"dtype": dtype, "device": "cpu", "shape": shape, "stride": stride}

    metadata = {
        "output_kind": "ener",
        "type_map": ["O", "H"],
        "rcut": 6.0,
        "sel": [999999],
        "sel_type": [0, 1],
        "bounded_neighbors": False,
        "mixed_types": True,
        "dim_fparam": 0,
        "dim_aparam": 0,
        "has_default_fparam": False,
        "default_fparam": None,
        "is_spin": False,
        "has_grid": False,
        "dim_chg_spin": 0,
        "has_chg_spin_ebd": False,
        "default_chg_spin": None,
        "var_name": None,
        "task_dim": None,
        "intensive": False,
        "supports_embedding": True,
        "ntypes": 2,
        "full_neighbor_list": True,
        "has_default_chg_spin": False,
        "lower_input_kind": "graph",
        "graph_edge_dtype": "float64",
        "pair_exclude_types": [],
        "fitting_output_defs": [
            {
                "name": "energy",
                "shape": [1],
                "reducible": True,
                "r_differentiable": True,
                "c_differentiable": True,
                "atomic": True,
                "category": 0,
                "r_hessian": False,
                "magnetic": False,
                "intensive": False,
                "query": False,
            }
        ],
        "has_comm_artifact": False,
        "graph_main_halo": False,
        "has_message_passing": False,
        "graph_reads_owner": False,
        "do_atomic_virial": True,
        "output_keys": [
            "atom_energy",
            "energy",
            "force",
            "virial",
            "atom_virial",
            "mask",
        ],
        "graph_source_csr": True,
        "program_layout": {
            "device": "cpu",
            "inputs": [
                {"name": "atype", "tensor": tensor("int64", ["s0"], [1])},
                {"name": "n_node", "tensor": tensor("int64", ["s1"], [1])},
                {"name": "n_local", "tensor": tensor("int64", ["s1"], [1])},
                {"name": "edge_index", "tensor": tensor("int64", [2, "s2"], ["s2", 1])},
                {"name": "edge_vec", "tensor": tensor("float64", ["s2", 3], [3, 1])},
                {"name": "edge_mask", "tensor": tensor("bool", ["s2"], [1])},
                {"name": "destination_order", "tensor": tensor("int64", ["s3"], [1])},
                {
                    "name": "destination_row_ptr",
                    "tensor": tensor("int64", ["s0 + 1"], [1]),
                },
                {"name": "source_order", "tensor": tensor("int64", ["s4"], [1])},
                {"name": "source_row_ptr", "tensor": tensor("int64", ["s0 + 1"], [1])},
                {"name": "fparam", "tensor": None},
                {"name": "aparam", "tensor": None},
                {"name": "charge_spin", "tensor": None},
            ],
            "outputs": [
                tensor("float64", ["s0", 1], [1, 1]),
                tensor("float64", ["s1", 1], [1, 1]),
                tensor("float64", ["s0", 3], [3, 1]),
                tensor("float64", ["s1", 9], [9, 1]),
                tensor("float64", ["s0", 9], [9, 1]),
                tensor("int32", ["s0"], [1]),
            ],
        },
    }
    path = tmp_path / "model.pt2"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model/extra/metadata.json", json.dumps(metadata))

    main(["show", str(path), "type-map", "deployment"])
    captured = capsys.readouterr()
    assert captured.out == ""
    text = captured.err
    assert "Deployment:" in text
    for line in (
        "format=pt2",
        "device=cpu",
        "lower_input_kind=graph",
        "do_atomic_virial=True",
        "rcut=6.0",
    ):
        assert line in text
    assert "not recorded" not in text
    for omitted in (
        "canonical_evaluator=",
        "spin_scheme=",
        "topologies=",
        "canonical_has_long_range=",
    ):
        assert omitted not in text

    main(["show", str(path), "type-map", "deployment", "--json"])
    report = json.loads(capsys.readouterr().out)
    task = report["tasks"]["Default"]
    assert task["type-map"] == ["O", "H"]
    deployment = task["deployment"]
    assert deployment["device"] == "cpu"
    assert deployment["lower_input_kind"] == "graph"
    assert deployment["do_atomic_virial"] is True
    assert deployment["canonical_evaluator"] is None
    assert deployment["spin_scheme"] is None
    assert deployment["topologies"] is None
    assert deployment["canonical_has_long_range"] is None
