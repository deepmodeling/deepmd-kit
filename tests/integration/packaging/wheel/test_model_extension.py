# SPDX-License-Identifier: LGPL-3.0-or-later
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


@pytest.mark.parametrize(
    "whole_model",
    [
        pytest.param(False, id="components"),
        pytest.param(True, id="model", marks=pytest.mark.cpu_ci),
    ],
)
def test_installed_components(tmp_path: Path, whole_model: bool) -> None:
    """Train installed components by alias and a whole model by canonical name."""
    from tests.cases.model_inputs.se_a import (
        se_a_water_model,
    )
    from tests.cases.sources.npy import (
        write_system,
    )
    from tests.cases.training.config import (
        _make_config,
    )

    package = Path(__file__).parents[1] / "extension"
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
    if whole_model:
        model["type"] = "paired_model"
        model["descriptor"]["type"] = "external"
        model["fitting_net"] = {"type": "paired"}
    else:
        model["descriptor"]["type"] = "external_alias"
        model["fitting_net"] = {"type": "external_alias"}
        model["info"] = {"type": "unused"}
    config = _make_config("samples", numb_steps=2 if whole_model else 1, model=model)
    config["training"]["save_freq"] = 1
    del config["training"]["validation_data"]
    config["training"]["training_data"]["batch_size"] = 2
    config["loss"] = {"type": "property", "loss_func": "mse"}
    (tmp_path / "input.json").write_text(json.dumps(config))
    actions = (
        ("train_model", "freeze", "deployed") if whole_model else ("train", "test")
    )
    for action in actions:
        if action == "deployed":
            (tmp_path / "installed").rename(tmp_path / "removed")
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
    from deepmd.dpmodel.descriptor.representation.backbone import (
        BaseDescriptor,
    )
    from deepmd.dpmodel.descriptor.se.se_a import (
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
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )
    from deepmd.execution.geometry.frames import (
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


def _check_deployed() -> None:
    from importlib.util import (
        find_spec,
    )

    from deepmd import (
        checkpoint,
        infer,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )

    assert find_spec("sample_model") is None
    with pytest.raises(RuntimeError, match="Unknown model type: paired_model"):
        checkpoint.read("model.ckpt-2.pt").restore()
    coords = np.load("samples/set.000/coord.npy").reshape(2, 2, 3)
    with infer.open_session("paired.pt2", device="cpu") as session:
        actual = session.predict(AtomicFrames(coords, [0, 1]), outputs=("responses",))
    np.testing.assert_allclose(
        actual["responses"], np.load("predictions.npy"), rtol=1e-10, atol=1e-10
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path("installed").resolve()))
    from deepmd import (
        dpmodel,
    )
    from deepmd.cli.main import (
        main,
    )

    if sys.argv[1] == "train_model":
        main(["train", "input.json"])
    elif sys.argv[1] == "deployed":
        _check_deployed()
    elif sys.argv[1] == "train":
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
        assert "sample_model.model" not in sys.modules
        _check_descriptor()
    else:
        import torch

        from deepmd.checkpoint import (
            read,
        )
        from deepmd.dpmodel import (
            build,
        )
        from deepmd.execution.geometry.frames import (
            forward_graph,
        )

        path = "model.ckpt-2.pt" if sys.argv[1] == "freeze" else "model.ckpt-1.pt"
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
        values = forward_graph(model, coord, atype)
        prediction = values["responses"]
        if sys.argv[1] == "freeze":
            from deepmd import (
                deploy,
                execution,
            )

            assert params["type"] == "paired_model"
            assert params["average"] is True
            assert type(model) is dpmodel.lookup("model", "paired_model").constructor
            sites = values["atom_responses"]
            torch.testing.assert_close(prediction, sites.mean(dim=1))
            extensive = build({**params, "average": False}).eval()
            extensive.load_state_dict(model.state_dict())
            total = forward_graph(extensive, coord, atype)["responses"]
            torch.testing.assert_close(total, sites.sum(dim=1))
            first = read("model.ckpt-1.pt").restore().eval()
            previous = forward_graph(first, coord, atype)["responses"]
            assert torch.all(previous != prediction)
            request = execution.Request(("responses",))
            target = execution.Target(torch.device("cpu"))
            entries = ((request, target),)
            artifact = deploy.freeze(path, "paired.pt2", entries=entries)
            assert all(not entry.requires_native for entry in artifact.info.entries)

            # An external operator can run with its provider installed, but
            # the deployed program cannot require the provider to be present.
            head = {**params["fitting_net"], "type": "paired_kernel"}
            dependent = build({**params, "fitting_net": head}).eval()
            dependent.load_state_dict(model.state_dict())
            doubled = forward_graph(dependent, coord, atype)["responses"]
            torch.testing.assert_close(doubled, 2 * prediction)
            with pytest.raises(
                ValueError,
                match=r"Unsupported deployment operator sample_model\.double_value",
            ):
                deploy.freeze(dependent, "dependent.pt2", entries=entries)
            assert not Path("dependent.pt2").exists()
        np.save("predictions.npy", prediction.detach().cpu().numpy())
        main(["test", "-m", path, "-s", "samples", "-d", "result"])
