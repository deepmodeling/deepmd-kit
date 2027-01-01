# SPDX-License-Identifier: LGPL-3.0-or-later
"""Component declaration, composition and reload from an installed distribution."""

import json
import subprocess
import sys
from contextlib import (
    redirect_stdout,
)
from io import (
    StringIO,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest


def test_atomic_extension_folds_its_own_vacuum_energy() -> None:
    """An atomic extension can add a site term to a built-in descriptor."""
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.atomic_model import (
        DPAtomicModel,
    )

    from ...cases.models.dpa4c import (
        water_model,
    )

    class SiteEnergy(DPAtomicModel):
        def _vacuum_descriptor_and_energy(self) -> tuple[torch.Tensor, torch.Tensor]:
            desc, _ = super()._vacuum_descriptor_and_energy()
            return desc, desc.new_full((self.get_ntypes(), 1), 1.25)

    params = water_model()
    model = build(params)
    fitting = model.get_fitting_net()
    atomic = SiteEnergy(
        model.get_descriptor(), fitting, model.get_type_map(), recorded_vacuum_ref=True
    )
    reference = fitting.vacuum_property(atomic.vacuum_descriptor())
    expected = fitting.bias_atom_e - reference.to(fitting.bias_atom_e) - 1.25
    atomic.fold_vacuum_reference()
    torch.testing.assert_close(fitting.bias_atom_e, expected)


def test_installed_components(tmp_path: Path) -> None:
    """Use the same alias in two categories and reload by canonical name."""
    from ...cases.data.columns import (
        write_system,
    )
    from ...cases.training.config import (
        _make_config,
        se_a_water_model,
    )

    package = Path(__file__).parents[2] / "cases/models/extension"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--target",
            "installed",
            str(package),
        ],
        cwd=tmp_path,
        check=True,
    )
    coords = np.array([[0, 0, 0, 1.0, 0, 0], [0, 0, 0, 1.2, 0, 0]])
    labels = np.array([[1.0, -3.0], [4.0, 1.0]])
    write_system(
        tmp_path / "samples",
        np.array([0, 1]),
        [{"coord": coords, "responses": labels}],
        type_map=["O", "H"],
    )
    (tmp_path / "samples/nopbc").touch()
    model = se_a_water_model()
    model["descriptor"]["type"] = "external_alias"
    model["fitting_net"] = {"type": "external_alias"}
    model["info"] = {"type": "unused"}
    config = _make_config("samples", numb_steps=1, model=model)
    del config["training"]["validation_data"]
    config["training"]["training_data"]["batch_size"] = 2
    config["loss"] = {"type": "property", "loss_func": "mse"}
    (tmp_path / "input.json").write_text(json.dumps(config))
    for action in ("train", "test"):
        subprocess.run([sys.executable, __file__, action], cwd=tmp_path, check=True)
    results = np.loadtxt(tmp_path / "result.property.out")
    np.testing.assert_array_equal(results[:, :2], [[0, 0], [0, 1]])
    np.testing.assert_allclose(results[:, -4:-2], labels)
    np.testing.assert_allclose(results[:, -2:], np.load(tmp_path / "predictions.npy"))


def _check_descriptor() -> None:
    import torch

    from deepmd import (
        checkpoint,
    )
    from deepmd.dpmodel.descriptor import (
        BaseDescriptor,
        DescrptSeA,
    )

    # A concrete class can be constructed before the first registry lookup.
    params = {"sel": [4], "rcut": 6.0, "rcut_smth": 0.5, "exclude_types": [[0, 0]]}
    DescrptSeA(**params)
    assert BaseDescriptor.get_class_by_type("se_t") is BaseDescriptor.get_class_by_type(
        "se_e3"
    )

    external = BaseDescriptor(type="external", **params)
    assert isinstance(external, DescrptSeA)
    with pytest.raises(ValueError, match="se_a"):
        BaseDescriptor.register("se_a")(type(external))
    assert BaseDescriptor.get_class_by_type("se_a") is DescrptSeA

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.composition import (
        BaseModel,
    )
    from deepmd.execution.programs.graph import (
        forward_graph,
    )

    # Folding the isolated-atom reference preserves the extension and leaves
    # the source checkpoint with its original training bias.
    config = {
        "type_map": ["H"],
        "descriptor": {
            "type": "external",
            "sel": [1],
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "precision": "float32",
            "seed": 5,
        },
        "fitting_net": {"type": "ener", "neuron": [4], "seed": 6, "vacuum_ref": True},
        "preset_out_bias": {"energy": {"H": 0.5}},
    }
    model = build(config).eval()
    with torch.inference_mode():
        restored = BaseModel.deserialize(model.serialize()).eval()
    assert type(restored.get_descriptor()) is type(external)
    device = next(model.parameters()).device
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64, device=device
    )
    atype = torch.zeros((1, 2), dtype=torch.int64, device=device)
    expected = forward_graph(model, coord, atype)
    torch.testing.assert_close(forward_graph(restored, coord, atype), expected)
    model.min_nbor_dist = 0.5
    path = Path("external.pt")
    checkpoint.write(path, model)
    restored.fold_vacuum_reference()
    assert not restored.atomic_model.fitting_net.vacuum_ref
    torch.testing.assert_close(forward_graph(restored, coord, atype), expected)
    with torch.inference_mode():
        recovered = checkpoint.read(path).restore().eval().to(device)
    assert type(recovered.get_descriptor()) is type(external)
    assert recovered.atomic_model.fitting_net.vacuum_ref
    assert recovered.get_min_nbor_dist() == 0.5
    torch.testing.assert_close(forward_graph(recovered, coord, atype), expected)
    recovered.load_state_dict(model.state_dict())

    class MissingGraph(DescrptSeA):
        call_graph = BaseDescriptor.call_graph

    with pytest.raises(TypeError, match="call_graph"):
        BaseDescriptor.register("missing_graph")(MissingGraph)


def test_graph_only_descriptor_omits_explicit_slot_call() -> None:
    """A custom descriptor can implement call_graph without implementing call."""
    import numpy as np
    import pytest

    from deepmd.dpmodel.descriptor.base_descriptor import (
        BaseDescriptor,
    )
    from deepmd.dpmodel.descriptor.features import (
        GraphFeatures,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
        build_neighbor_graph,
    )

    class GraphOnlyDescriptor(BaseDescriptor):
        precision = "float64"

        def get_rcut(self) -> float:
            return 4.0

        def get_rcut_smth(self) -> float:
            return 0.5

        def get_sel(self) -> list[int]:
            return [4]

        def get_ntypes(self) -> int:
            return 1

        def get_type_map(self) -> list[str]:
            return ["H"]

        def get_dim_out(self) -> int:
            return 1

        def get_dim_emb(self) -> int:
            return 1

        def mixed_types(self) -> bool:
            return True

        def has_message_passing(self) -> bool:
            return False

        def need_sorted_nlist_for_lower(self) -> bool:
            return False

        def get_env_protection(self) -> float:
            return 0.0

        def supports_full_neighbors(self) -> bool:
            return True

        def set_stat_mean_and_stddev(self, mean: object, stddev: object) -> None:
            del mean, stddev

        def get_stat_mean_and_stddev(self) -> tuple[object, object]:
            return (), ()

        def change_type_map(
            self, type_map: list[str], model_with_new_type_stat: object = None
        ) -> None:
            del type_map, model_with_new_type_stat

        def serialize(self) -> dict:
            return {"@class": "Descriptor", "type": "graph_only_test", "@version": 1}

        def call_graph(
            self,
            graph: NeighborGraph,
            atype: np.ndarray,
            *,
            type_embedding: np.ndarray | None = None,
            comm_dict: dict | None = None,
            **kwargs: object,
        ) -> GraphFeatures:
            del type_embedding, comm_dict, kwargs
            degree = np.bincount(
                graph.edge_index[1, graph.edge_mask], minlength=atype.shape[0]
            )
            return GraphFeatures(degree[:, None].astype(np.float64))

    BaseDescriptor._validate_plugin(GraphOnlyDescriptor)
    descriptor = GraphOnlyDescriptor()
    assert descriptor.supports_full_neighbors()
    assert descriptor.uses_full_neighbors()
    assert descriptor.requires_full_neighbors()
    assert not descriptor.supports_ranked_neighbors()
    assert not descriptor.uses_ranked_neighbors()
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    atype = np.array([[0, 0]], dtype=np.int64)
    graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
    features = descriptor(graph, atype.ravel())
    np.testing.assert_array_equal(features.invariant, [[1.0], [1.0]])
    with pytest.raises(NotImplementedError, match="call_graph"):
        descriptor(coord, atype, np.array([[[1], [0]]]))


if __name__ == "__main__":
    sys.path.insert(0, str(Path("installed").resolve()))
    from deepmd import (
        dpmodel,
    )
    from deepmd.cli.main import (
        main,
    )

    if sys.argv[1] == "train":
        with redirect_stdout(StringIO()):
            main(["doc-train-input", "--out-type", "json"])
        assert "torch" not in sys.modules
        assert "sample_model" not in sys.modules
        selected = dpmodel.lookup("fitting", "external_alias")
        assert selected is dpmodel.lookup("fitting", "paired")
        assert "sample_model.descriptor" not in sys.modules
        with pytest.raises(KeyError, match=r"descriptor.*paired"):
            dpmodel.lookup("descriptor", "paired")
        with pytest.raises(
            ValueError, match=r"descriptor.*se_r.*deepmd-kit.*sample-model"
        ):
            dpmodel.lookup("descriptor", "se_e2_r")
        with pytest.raises(
            ValueError, match=r"model.*native_spin.*deepmd-kit.*sample-model"
        ):
            dpmodel.lookup("model", "native_spin")
        with pytest.raises(TypeError, match="call_graph"):
            dpmodel.lookup("descriptor", "call_only")
        with pytest.raises(TypeError, match=r"interaction_kernel.*mislabeled"):
            dpmodel.lookup("interaction_kernel", "mislabeled")
        main(["train", "input.json"])
        _check_descriptor()
    else:
        import torch

        from deepmd.checkpoint import (
            read,
        )
        from deepmd.dpmodel import (
            build,
        )
        from deepmd.execution.programs.graph import (
            forward_graph,
        )

        path = "model.ckpt-1.pt"
        source = read(path)
        model = source.restore().eval()
        params = source.definition
        assert params["descriptor"]["type"] == "external"
        assert params["fitting_net"]["type"] == "paired"
        assert params["fitting_net"]["label"] == "responses"
        paired = dpmodel.lookup("fitting", "paired")
        readout = model.get_fitting_net()
        assert type(readout) is paired.constructor
        initial = build(params).get_fitting_net()
        assert any(
            not torch.equal(before, after)
            for before, after in zip(
                initial.parameters(), readout.parameters(), strict=True
            )
        )
        device = next(model.parameters()).device
        coords = np.load("samples/set.000/coord.npy").reshape(2, 2, 3)
        coord = torch.as_tensor(coords, device=device)
        atype = torch.tensor([[0, 1], [0, 1]], device=device)
        prediction = forward_graph(model, coord, atype)["responses"]
        np.save("predictions.npy", prediction.detach().cpu().numpy())
        main(["test", "-m", path, "-s", "samples", "-d", "result"])
