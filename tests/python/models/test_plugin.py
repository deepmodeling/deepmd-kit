# SPDX-License-Identifier: LGPL-3.0-or-later
"""A component is discovered by its requested type and registers its own schema."""

import json
import subprocess
import sys
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)


def test_descriptor_loads_selected_component() -> None:
    """Use a fresh interpreter to exercise first use without resetting modules."""
    subprocess.run([sys.executable, __file__, "descriptor"], check=True)


def test_training_loads_selected_component(tmp_path: Path) -> None:
    """An entry point can supply both a descriptor and its training schema."""
    from ...cases.training.config import (
        _make_config,
    )

    config = _make_config(numb_steps=1)
    config["model"]["descriptor"]["type"] = "external_alias"
    config["model"]["info"] = {"type": "unused"}
    (tmp_path / "input.json").write_text(json.dumps(config))
    subprocess.run([sys.executable, __file__, "train"], cwd=tmp_path, check=True)
    assert (tmp_path / "model.ckpt-1.pt").is_file()


def _register_descriptor() -> None:
    from deepmd.config.arguments.descriptor import (
        descrpt_args_plugin,
        descrpt_se_a_args,
    )
    from deepmd.execution.descriptors import (
        BaseDescriptor,
    )

    # Plugin initialization can itself query a built-in class.
    @BaseDescriptor.register("external")
    class ExternalDescriptor(BaseDescriptor.get_class_by_type("se_e2_a")):
        def serialize(self) -> dict:
            return {**super().serialize(), "type": "external"}

    descrpt_args_plugin.register("external", alias=["external_alias"])(
        descrpt_se_a_args
    )


def _check_descriptor(plugin: Mock) -> None:
    import pytest
    import torch

    from deepmd.execution.descriptors import (
        BaseDescriptor,
        DescrptSeA,
    )

    # A concrete class can be constructed before the first registry lookup.
    params = {"sel": [4], "rcut": 6.0, "rcut_smth": 0.5, "exclude_types": [[0, 0]]}
    DescrptSeA(**params)
    assert BaseDescriptor.get_class_by_type("se_t") is BaseDescriptor.get_class_by_type(
        "se_e3"
    )
    plugin.load.assert_not_called()

    external = BaseDescriptor(type="external", **params)
    assert isinstance(external, DescrptSeA)
    with pytest.raises(ValueError, match="se_a"):
        BaseDescriptor.register("se_a")(type(external))
    assert BaseDescriptor.get_class_by_type("se_a") is DescrptSeA
    with pytest.raises(RuntimeError, match=r"Multiple entry points.*unused"):
        BaseDescriptor.get_class_by_type("unused")

    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

    # A backend-specific plugin can inherit the graph implementation and
    # preserve its own type in a model record.
    model = get_model(
        {
            "type_map": ["H"],
            "descriptor": {
                "type": "external",
                "sel": [1],
                "rcut": 6.0,
                "rcut_smth": 0.5,
                "seed": 5,
            },
            "fitting_net": {"type": "ener", "neuron": [4], "seed": 6},
        }
    )
    restored = BaseModel.deserialize(model.serialize())
    assert type(restored.get_descriptor()) is type(external)
    device = next(model.parameters()).device
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64, device=device
    )
    atype = torch.zeros((1, 2), dtype=torch.int64, device=device)
    torch.testing.assert_close(restored(coord, atype), model(coord, atype))

    class MissingGraph(DescrptSeA):
        call_graph = BaseDescriptor.call_graph

    with pytest.raises(TypeError, match="call_graph"):
        BaseDescriptor.register("missing_graph")(MissingGraph)


if __name__ == "__main__":
    plugin = Mock()
    plugin.name = "external_alias" if sys.argv[1] == "train" else "external"
    plugin.load.side_effect = _register_descriptor
    unused = Mock()
    unused.name = "unused"
    duplicate = metadata.EntryPoint(
        name="unused", value="other_module", group="deepmd.components"
    )
    builtin = Mock()
    builtin.name = "ener"
    entry_points = metadata.entry_points

    def _discover(**kwargs: str) -> object:
        if kwargs.get("group") == "deepmd.components":
            return [plugin, unused, duplicate, builtin]
        return entry_points(**kwargs)

    with patch.object(metadata, "entry_points", _discover):
        import deepmd.execution  # noqa: F401
        from deepmd.config.input import (
            gen_json,
        )
        from deepmd.dpmodel.descriptor import DescrptSeA as NumPySeA
        from deepmd.dpmodel.descriptor.base_descriptor import (
            BaseDescriptor as NumPyDescriptor,
        )

        assert NumPyDescriptor.get_class_by_type("se_e2_a") is NumPySeA
        gen_json()
        assert "torch" not in sys.modules
        plugin.load.assert_not_called()

        if sys.argv[1] == "train":
            from deepmd.cli.main import (
                main,
            )

            main(["train", "input.json"])
        else:
            _check_descriptor(plugin)

        from deepmd.execution.bindings.models import (
            BaseModel,
            EnergyModel,
        )

        assert BaseModel.get_plugins()["ener"] is EnergyModel
        plugin.load.assert_called_once_with()
        unused.load.assert_not_called()
        builtin.load.assert_not_called()
