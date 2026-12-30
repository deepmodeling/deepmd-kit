# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest

from deepmd.config.arguments.loss import (
    loss_args,
)


def test_energy_hessian_loss_type_is_energy_alias() -> None:
    """The legacy Hessian loss type must normalize to the energy schema."""
    canonical = loss_args().normalize_value(
        {
            "type": "ener",
            "start_pref_h": 2.0,
            "limit_pref_h": 1.0,
        }
    )
    legacy = loss_args().normalize_value(
        {
            "type": "ener_hess",
            "start_pref_h": 2.0,
            "limit_pref_h": 1.0,
        }
    )

    loss_args().check_value(legacy, strict=True)
    assert legacy == canonical
    assert legacy["type"] == "ener"
    assert "hvp" not in legacy


def test_hvp_options() -> None:
    """Only a finite difference takes a positive Cartesian displacement."""
    schema = loss_args()
    loss = {"start_pref_h": 1.0, "hvp": {}}
    assert schema.normalize_value(loss)["hvp"] == {"method": "exact", "num_probes": 1}
    fd = {"method": "finite_difference", "displacement": 0.002, "num_probes": 2}
    schema.check_value({**loss, "hvp": fd}, strict=True)
    for invalid in (
        {"method": "other"},
        {"num_probes": 0},
        {"num_probes": True},
        {"displacement": 0.002},
        {"method": "finite_difference"},
        {**fd, "displacement": -0.001},
        {**fd, "displacement": float("inf")},
    ):
        with pytest.raises(ValueError, match="hvp"):
            schema.check_value({**loss, "hvp": invalid}, strict=True)


def test_residual_weights_and_scales() -> None:
    schema = loss_args()
    for key, invalid in (
        ("start_pref_e", -1.0),
        ("limit_pref_f", float("inf")),
        ("relative_f", 0.0),
        ("huber_delta", [1.0, 0.0, 1.0]),
    ):
        with pytest.raises(ValueError, match="finite"):
            schema.check({"loss": {key: invalid, "use_huber": key == "huber_delta"}})


@pytest.mark.parametrize("spin", [False, True])
def test_loss_schema_defaults_to_full_virial(spin: bool) -> None:
    from dargs import (
        Argument,
    )

    from deepmd.config.arguments.loss import (
        loss_ener,
        loss_ener_spin,
    )

    schema = Argument("loss", dict, (loss_ener_spin if spin else loss_ener)())
    assert schema.normalize_value({})["symm_virial"] is False
    enabled = schema.normalize_value({"symm_virial": True})
    schema.check_value(enabled, strict=True)
    assert enabled["symm_virial"] is True
