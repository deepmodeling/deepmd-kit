# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest

from deepmd.utils.argcheck import (
    loss_args,
    normalize,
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
    with pytest.raises(ValueError, match=r"loss\.hvp"):
        normalize({"loss": loss}, backend="pt")
