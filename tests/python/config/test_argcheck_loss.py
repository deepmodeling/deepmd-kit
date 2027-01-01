# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
from dargs.dargs import (
    ArgumentError,
    ArgumentKeyError,
)

from deepmd.config.arguments.loss import (
    loss_args,
)

pytestmark = pytest.mark.cpu_ci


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
    with pytest.raises(ArgumentKeyError, match=r"loss_dict/water/hvp.*num_probe"):
        loss_args(multi_task=True).check(
            {"loss_dict": {"water": {"hvp": {"num_probe": 2}}}}, strict=True
        )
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
    schema.check_value({"loss_func": "huber"}, strict=True)
    for invalid in ({"use_huber": False}, {"type": "ener_spin", "loss_func": "huber"}):
        with pytest.raises(ArgumentError, match=r"use_huber|loss_func"):
            schema.check_value(invalid, strict=True)
    for key, invalid in (
        ("start_pref_e", -1.0),
        ("limit_pref_f", False),
        ("limit_pref_f", float("inf")),
        ("relative_f", 0.0),
        ("huber_delta", [1.0, 0.0, 1.0]),
    ):
        with pytest.raises(ValueError, match="finite"):
            schema.check({"loss": {key: invalid}})


@pytest.mark.parametrize("kind", ["ener", "ener_spin"])
def test_loss_schema_defaults_to_full_virial(kind: str) -> None:
    schema = loss_args()
    assert schema.normalize_value({"type": kind})["symm_virial"] is False
    enabled = schema.normalize_value({"type": kind, "symm_virial": True})
    schema.check_value(enabled, strict=True)
    assert enabled["symm_virial"] is True
