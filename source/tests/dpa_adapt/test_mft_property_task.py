# SPDX-License-Identifier: LGPL-3.0-or-later
"""Property-head configuration and MFTFineTuner argument validation."""

from __future__ import (
    annotations,
)

from typing import (
    ClassVar,
)

import pytest

from dpa_adapt.config.manager import (
    MFTConfigManager,
)
from dpa_adapt.mft import (
    MFTFineTuner,
)


class _FakePropertyTuner:
    """Tuner-shaped object configured for downstream_task_type='property'.

    Bypasses MFTFineTuner.__init__ so tests don't need a real ckpt.
    """

    pretrained = "/share/DPA-3.1-3M.pt"
    aux_branch = "SPICE2"
    aux_prob = 0.5
    type_map: ClassVar[list[str]] = ["H", "C", "N", "O"]
    # aux fitting_net pulled from ckpt — an ener config (the actual SPICE2 head)
    fitting_net_params: ClassVar[dict[str, object]] = {
        "type": "ener",
        "neuron": [240, 240, 240],
    }
    downstream_task_type = "property"
    property_name = "homo"
    task_dim = 1
    intensive = True
    learning_rate = 1e-3
    stop_lr = 1e-5
    max_steps = 1000
    batch_size = "auto:32"
    seed = 42
    output_dir = "/tmp/mft_property_test"
    save_freq = 500
    disp_freq = 100
    train_data = "/data/qm9_train"
    aux_data = "/data/spice2"
    valid_data = None


def test_property_task_heads() -> None:
    config = MFTConfigManager(_FakePropertyTuner()).build()
    models = config["model"]["model_dict"]
    fitting = models["property"]["fitting_net"]
    assert fitting["type"] == "property"
    assert fitting["property_name"] == "homo"
    assert fitting["task_dim"] == 1
    assert fitting["intensive"] is True
    assert fitting["neuron"] == [240, 240, 240]
    assert fitting["activation_function"] == "tanh"
    assert fitting["seed"] == 42
    assert fitting["dim_case_embd"] == 31
    assert models["SPICE2"]["fitting_net"] == {"type": "ener", "neuron": [240] * 3}

    # Only the auxiliary energy task supervises force and virial. The
    # property name belongs to the fitting network, outside the loss schema.
    loss = config["loss_dict"]["property"]
    assert loss["type"] == "property"
    assert loss["loss_func"] == "mse"
    assert "mae" in loss["metric"]
    assert "rmse" in loss["metric"]
    assert "property_name" not in loss
    for key in ("f", "v", "e"):
        assert f"start_pref_{key}" not in loss
        assert f"limit_pref_{key}" not in loss
    aux_loss = config["loss_dict"]["SPICE2"]
    assert aux_loss["type"] == "ener"
    assert "start_pref_f" in aux_loss


def test_property_task_extensive_property():
    """When intensive=False, the property head reflects that — extensive
    properties like total dipole moment use sum-pool.
    """

    class _T(_FakePropertyTuner):
        property_name = "total_dipole"
        intensive = False

    config = MFTConfigManager(_T()).build()
    fn = config["model"]["model_dict"]["property"]["fitting_net"]
    assert fn["intensive"] is False
    assert fn["property_name"] == "total_dipole"


def test_property_task_multidim_task_dim():
    """task_dim > 1 is honored (e.g. multitask HOMO+LUMO regression)."""

    class _T(_FakePropertyTuner):
        task_dim = 2
        property_name = "homo_lumo"

    config = MFTConfigManager(_T()).build()
    fn = config["model"]["model_dict"]["property"]["fitting_net"]
    assert fn["task_dim"] == 2


@pytest.mark.parametrize("name", [None, "homo lumo"])
def test_property_task_requires_identifier(name: str | None) -> None:
    with pytest.raises(ValueError, match="property_name"):
        MFTFineTuner(
            pretrained="/does/not/exist.pt",
            aux_branch="SPICE2",
            downstream_task_type="property",
            property_name=name,
        )


def test_invalid_downstream_task_type_raises() -> None:
    with pytest.raises(ValueError, match="downstream_task_type"):
        MFTFineTuner(
            pretrained="/does/not/exist.pt",
            aux_branch="SPICE2",
            downstream_task_type="properties",
        )


@pytest.mark.parametrize("aux_prob", [-0.1, 1.2, "not-a-number"])
def test_aux_prob_must_be_probability(aux_prob):
    """Invalid MFT branch probabilities must fail at construction time."""
    with pytest.raises(ValueError, match="aux_prob"):
        MFTFineTuner(
            pretrained="/does/not/exist.pt",
            aux_branch="SPICE2",
            downstream_task_type="property",
            property_name="homo",
            aux_prob=aux_prob,
        )


def test_property_task_stores_attrs() -> None:
    tuner = MFTFineTuner(
        pretrained="/does/not/exist.pt",
        aux_branch="SPICE2",
        downstream_task_type="property",
        property_name="lumo",
        task_dim=1,
        intensive=True,
    )
    assert tuner.downstream_task_type == "property"
    assert tuner.property_name == "lumo"
    assert tuner.task_dim == 1
    assert tuner.intensive is True


def test_explicit_energy_task() -> None:
    tuner = MFTFineTuner(
        pretrained="/does/not/exist.pt", aux_branch="Foo", downstream_task_type="ener"
    )
    assert tuner.downstream_task_type == "ener"
    assert tuner.property_name is None
