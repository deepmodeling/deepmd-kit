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
    from .test_training import (
        EXAMPLE_DIR,
        _make_config,
    )

    config = _make_config(str(Path(EXAMPLE_DIR) / "data"), numb_steps=1)
    config["model"]["descriptor"]["type"] = "external"
    config["model"]["info"] = {"type": "unused"}
    (tmp_path / "input.json").write_text(json.dumps(config))
    subprocess.run([sys.executable, __file__, "train"], cwd=tmp_path, check=True)
    assert (tmp_path / "model.ckpt-1.pt").is_file()


def _register_descriptor() -> None:
    from deepmd.pt_expt.descriptor import (
        BaseDescriptor,
    )
    from deepmd.utils.argcheck import (
        descrpt_args_plugin,
        descrpt_se_a_args,
    )

    # Plugin initialization can itself query a built-in class.
    BaseDescriptor.register("external")(BaseDescriptor.get_class_by_type("se_e2_a"))
    descrpt_args_plugin.register("external")(descrpt_se_a_args)


def _check_descriptor(plugin: Mock) -> None:
    from deepmd.pt_expt.descriptor import (
        BaseDescriptor,
        DescrptSeA,
    )

    # A concrete class can be constructed before the first registry lookup.
    params = {"sel": [4], "rcut": 6.0, "rcut_smth": 0.5, "exclude_types": [[0, 0]]}
    first = DescrptSeA(**params)
    second = DescrptSeA(**params)
    assert first.state_dict()["emask.type_mask"].tolist() == [0, 1, 1, 1]
    second.load_state_dict(first.state_dict(), strict=True)
    first.load_state_dict(second.state_dict(), strict=True)
    second.share_params(first, shared_level=0, resume=True)
    assert second.emask is first.emask
    plugin.load.assert_not_called()

    assert isinstance(BaseDescriptor(type="external", **params), DescrptSeA)


if __name__ == "__main__":
    plugin = Mock()
    plugin.name = "external"
    plugin.load.side_effect = _register_descriptor
    unused = Mock()
    unused.name = "unused"
    entry_points = metadata.entry_points

    def _discover(**kwargs: str) -> object:
        if kwargs.get("group") == "deepmd.components":
            return [plugin, unused]
        return entry_points(**kwargs)

    with patch.object(metadata, "entry_points", _discover):
        import deepmd.pt_expt.runtime  # noqa: F401
        from deepmd.dpmodel.descriptor import DescrptSeA as NumPySeA
        from deepmd.dpmodel.descriptor.base_descriptor import (
            BaseDescriptor as NumPyDescriptor,
        )
        from deepmd.utils.argcheck import (
            gen_json,
        )

        assert NumPyDescriptor.get_class_by_type("se_e2_a") is NumPySeA
        gen_json()
        assert "torch" not in sys.modules
        plugin.load.assert_not_called()

        if sys.argv[1] == "train":
            from deepmd.main import (
                main,
            )

            main(["train", "input.json"])
        else:
            _check_descriptor(plugin)

        from deepmd.pt_expt.model import (
            BaseModel,
            EnergyModel,
        )

        assert BaseModel.get_plugins()["ener"] is EnergyModel
        plugin.load.assert_called_once_with()
        unused.load.assert_not_called()
