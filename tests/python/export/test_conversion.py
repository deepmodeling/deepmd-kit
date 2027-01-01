# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preserve physical outputs and neighborhood selection through portable records."""

import copy
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
    save_dp_model,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.programs.archive import (
    read_archive,
)
from deepmd.export.serialization import (
    export_model_record,
    serialize_from_file,
)
from deepmd.export.snapshot import (
    resolve_export,
)

from ...cases.data.graphs import (
    atomic_energy_reference,
)
from ...cases.deployment.generators.gen_common import (
    model_record,
)
from ...cases.models.dpa1 import (
    DPA1_CONFIG,
)
from ...cases.models.dpa4 import (
    dpa4_model_config,
    four_atom_spin_inputs,
)


def test_checkpoint_export_through_portable_record(tmp_path: Path) -> None:
    """Preserve the model definition, neighbor statistic and physical outputs."""
    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.infer import (
        DeepPot,
    )

    from ...cases.training.checkpoints import (
        _build_model_and_params,
    )

    model, params = _build_model_and_params()
    model.min_nbor_dist = 0.625
    model.atomic_model.out_bias.fill_(1.75)
    source = tmp_path / "source.pt"
    portable = tmp_path / "model.dp"
    target = tmp_path / "target.pte"
    wrapper = ModelState(model, model_params=params)
    torch.save({"model": wrapper.state_dict()}, source)

    with mock.patch("torch.load", wraps=torch.load) as read:
        save_dp_model(str(portable), serialize_from_file(str(source)))
    read.assert_called_once_with(str(source), map_location="cpu", weights_only=True)
    export_model_record(str(target), load_dp_model(str(portable)))
    record = serialize_from_file(str(target))
    assert record["model_def_script"] == params
    assert record["min_nbor_dist"] == 0.625
    metadata = read_archive(str(target)).metadata
    layout = metadata["program_layout"]
    inputs = {field["name"]: field["tensor"] for field in layout["inputs"]}
    outputs = dict(zip(metadata["output_keys"], layout["outputs"], strict=True))
    edges = inputs["edge_index"]["shape"][1]
    assert isinstance(edges, str)
    assert inputs["edge_index"]["stride"] == [edges, 1]
    assert inputs["edge_vec"]["shape"] == [edges, 3]
    assert outputs["force"]["shape"] == [*inputs["atype"]["shape"], 3]
    assert outputs["force"]["dtype"] == "float64"

    eager = DeepPot(model)
    deployed = DeepPot(str(target))
    coords = np.array([[0.0, 0.0, 0.0], [0.8, 0.1, 0.3]])
    for frame in (coords, np.asfortranarray(coords)):
        expected = eager.eval(frame, None, [0, 1])
        actual = deployed.eval(frame, None, [0, 1])
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-10)


def test_dpa1_preserves_vacant_slots(tmp_path: Path) -> None:
    """A nonzero descriptor mean makes vacant neighbor slots observable."""
    from deepmd.infer import (
        DeepPot,
    )

    data = model_record({**DPA1_CONFIG, "pair_exclude_types": [[0, 1]]})
    descriptor_variables = data["model"]["descriptor"]["@variables"]
    descriptor_variables["davg"] = np.full_like(descriptor_variables["davg"], 0.01)
    # An excluded nearest neighbor leaves the surviving pair in a later slot.
    descriptor_variables["davg"][:, 0, :] *= 2
    source_model = tmp_path / "model.dp"
    converted_model = tmp_path / "model.pt2"
    save_dp_model(str(source_model), data)
    export_model_record(str(converted_model), load_dp_model(str(source_model)))
    meta = read_archive(str(converted_model)).metadata
    assert meta["lower_input_kind"] == "graph"
    assert meta["bounded_neighbors"] is True
    assert meta["graph_selection_limit"] == DPA1_CONFIG["descriptor"]["sel"]
    assert meta["graph_edge_dtype"] == "float64"
    assert "edge_capacity" not in meta
    with pytest.raises(ValueError, match="nlist_backend"):
        DeepPot(str(converted_model), neighbor_graph_method="vesin")

    # Each frame supplies its own first atom's type to vacant concat slots.
    order = np.array([[0, 1, 2, 3], [1, 0, 2, 3]])
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.2, 0.1],
            [0.3, 1.4, 0.2],
            [1.2, 1.1, 0.8],
        ],
        dtype=np.float64,
    )[order]
    atype = np.array([0, 1, 0, 1], dtype=np.int32)[order]
    reference = EnergyModel.deserialize(load_dp_model(str(source_model))["model"])
    expected_energy = atomic_energy_reference(reference, coord, atype, None)[
        "energy_redu"
    ]
    assert abs(expected_energy[0, 0] - expected_energy[1, 0]) > 1e-6
    # Dropping vacant slots changes the energy well beyond the parity tolerance.
    full_energy = reference.call_common(coord, atype, neighbor_graph_method="dense")[
        "energy_redu"
    ]
    assert np.max(np.abs(expected_energy - full_energy)) > 1e-6

    step = 5e-5
    shifts = np.eye(coord[0].size).reshape(-1, *coord.shape[1:])
    delta = np.concatenate([shifts, -shifts]) * step
    displaced = (coord[:, None] + delta).reshape(-1, *coord.shape[1:])
    displaced_energy = atomic_energy_reference(
        reference, displaced, np.repeat(atype, len(delta), axis=0), None
    )["energy_redu"].reshape(len(coord), 2, -1)
    expected_force = (
        (displaced_energy[:, 1] - displaced_energy[:, 0]) / (2.0 * step)
    ).reshape(coord.shape)

    potential = DeepPot(str(converted_model), auto_batch_size=False)
    energy, force, virial = potential.eval(coord, None, atype)
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(force, expected_force, rtol=1e-10, atol=1e-10)
    expected_virial = expected_force.transpose(0, 2, 1) @ coord
    np.testing.assert_allclose(
        virial, expected_virial.reshape(len(coord), 9), rtol=1e-10, atol=1e-10
    )


def test_dpa4_through_dp_preserves_graph(tmp_path: Path) -> None:
    """An FP32 DPA4 checkpoint retains all neighbors through a portable record."""
    from deepmd.infer import (
        DeepPot,
    )

    from ...cases.models.water_model import (
        _write_checkpoint,
    )

    config = dpa4_model_config()
    config["descriptor"].update(precision="float32", sel=1)
    config["fitting_net"]["precision"] = "float32"
    source_model = _write_checkpoint(tmp_path / "model.pt", config)
    intermediate_model = tmp_path / "model.dp"
    converted_model = tmp_path / "model.pte"

    source_data = serialize_from_file(str(source_model))
    assert source_data["lower_input_kind"] == "graph"

    save_dp_model(str(intermediate_model), source_data)
    assert load_dp_model(str(intermediate_model))["lower_input_kind"] == "graph"

    export_model_record(str(converted_model), load_dp_model(str(intermediate_model)))
    converted_data = serialize_from_file(str(converted_model))
    assert converted_data["lower_input_kind"] == "graph"
    assert converted_data["bounded_neighbors"] is False
    assert converted_data["do_atomic_virial"] is True

    # Each atom has three neighbors. The same weights with non-binding sel
    # distinguish full-graph inference from a truncation at the saved limit.
    wide = torch.load(source_model, map_location="cpu", weights_only=True)
    wide["model"]["_extra_state"]["model_params"]["descriptor"]["sel"] = 8
    wide_path = tmp_path / "wide.pt"
    torch.save(wide, wide_path)
    coord, atype, _, _ = four_atom_spin_inputs()
    expected = DeepPot(str(wide_path)).eval(coord, None, atype[0])
    source = DeepPot(str(source_model)).eval(coord, None, atype[0])
    assert np.max(np.abs(expected[1])) > 1e-6
    converted = DeepPot(str(converted_model)).eval(coord, None, atype[0])
    for actual in (source, converted):
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("descriptor", ["dpa1", "dpa4"])
def test_property_auto_export(tmp_path: Path, descriptor: str) -> None:
    """An unmarked portable model uses its limits unless it needs every neighbor."""
    from deepmd.infer import (
        DeepProperty,
    )

    config = dpa4_model_config() if descriptor == "dpa4" else copy.deepcopy(DPA1_CONFIG)
    config.pop("type", None)
    config["fitting_net"] = {
        "type": "property",
        "task_dim": 2,
        "neuron": [16],
        "precision": "float64",
        "seed": 1,
    }
    config["descriptor"]["sel"] = 1
    model = get_model(config).eval()
    if descriptor == "dpa4":
        from ..support.dpa4_parity import (
            message_sensitive_descriptor,
        )

        model.atomic_model.descriptor = message_sensitive_descriptor(
            model.get_descriptor()
        )
    source_model = tmp_path / "property.dp"
    converted_model = tmp_path / "property.pte"
    save_dp_model(str(source_model), {"model": model.serialize()})

    source = load_dp_model(str(source_model))
    export_model_record(str(converted_model), source)
    record = serialize_from_file(str(converted_model))
    bounded = descriptor == "dpa1"
    assert record["lower_input_kind"] == "graph"
    assert record["bounded_neighbors"] is bounded

    # All four atoms have three neighbors inside the cutoff.
    coord, atype, _, _ = four_atom_spin_inputs()
    if bounded:
        model.get_descriptor().select_ranked_neighbors()
    expected = model.cpu()(torch.from_numpy(coord), torch.from_numpy(atype))
    isolated = model(torch.from_numpy(coord * 20), torch.from_numpy(atype))
    for name in ("property", "atom_property"):
        assert not torch.allclose(expected[name], isolated[name])
    for item in (str(source_model), source, str(converted_model)):
        with DeepProperty(item) as evaluator:
            actual = evaluator.eval(coord, None, atype[0], atomic=True)
        for result, key in zip(actual, ("property", "atom_property"), strict=True):
            np.testing.assert_allclose(
                result, expected[key].detach().numpy(), rtol=1e-10, atol=1e-10
            )


def test_native_spin_auto_pte_preserves_full_graph(tmp_path: Path) -> None:
    """A native-spin DPModel without lower metadata retains all in-cutoff pairs."""
    from deepmd.infer import (
        DeepPot,
    )

    from ...cases.models.native_spin import (
        build_response_model,
    )

    model = build_response_model()
    data = {"model": model.serialize()}
    # Each atom has three neighbors. Only the exported copy has a smaller sel.
    data["model"]["descriptor"]["config"]["sel"] = [1]
    snapshot = resolve_export("native_spin.pt2", data, "auto")
    assert snapshot.lower_kind == "graph"
    assert snapshot.model.get_sel() == [1]
    source_model = tmp_path / "native_spin.dp"
    converted_model = tmp_path / "native_spin.pte"
    save_dp_model(str(source_model), data)
    export_model_record(str(converted_model), load_dp_model(str(source_model)))
    converted_data = serialize_from_file(str(converted_model))
    assert converted_data["lower_input_kind"] == "graph"
    assert converted_data["bounded_neighbors"] is False
    assert converted_data["do_atomic_virial"] is True

    coord, atype, spin, _ = four_atom_spin_inputs()
    reference = model(
        torch.from_numpy(coord), torch.from_numpy(atype), torch.from_numpy(spin)
    )
    potential = DeepPot(str(converted_model), auto_batch_size=False)
    result = potential.eval(coord, None, atype[0], spin=spin)
    for index, key in enumerate(("energy", "force", "virial", "force_mag")):
        expected = reference[key].detach().numpy()
        assert np.abs(expected).max() > 1e-6
        np.testing.assert_allclose(
            result[index].reshape(expected.shape), expected, rtol=1e-10, atol=1e-10
        )
