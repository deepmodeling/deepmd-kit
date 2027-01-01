# SPDX-License-Identifier: LGPL-3.0-or-later
"""Condition axes, missing values and feature dependencies in source prediction."""

from dataclasses import (
    replace,
)

import numpy as np
import pytest
import torch

from deepmd import (
    infer,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.quantities import (
    ObservedValues,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.models.dpa3 import (
    deployment_config,
)
from ...cases.models.energy import (
    energy_model_params,
)


def test_shared_atomic_conditions_across_a_short_tail() -> None:
    """A shared cell and site parameters keep their axes when frames equal sites."""
    model = get_model(energy_model_params()).eval()
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=np.uint8)
    frames = AtomicFrames(
        np.broadcast_to(positions, (3, 3, 3)),
        np.array([0, 1, 1]),
        type_map=("O", "H"),
        cell=3.75 * np.eye(3),
        pbc=True,
    )
    fparam = np.array([[0.25], [-0.5], [0.0]])[::-1]
    aparam = np.array([[0.1], [0.2], [0.3]])
    shared = replace(frames, conditions={"fparam": fparam, "aparam": aparam})
    expanded = replace(
        frames,
        positions=frames.positions.astype(np.float64),
        cell=np.stack([frames.cell] * 3),
        conditions={"fparam": fparam.copy(), "aparam": np.stack([aparam] * 3)},
    )
    with infer.open_session(model, device="cpu") as session:
        descriptor = session.predict(frames, features=("descriptor",))
        outputs = ("energy", "force", "atom_energy")
        expected = session.predict(expanded, outputs=outputs)
        actual = session.predict(
            shared, outputs=outputs, features=("descriptor",), batch_size=2
        )
        changed = session.predict(
            replace(frames, conditions={"fparam": fparam, "aparam": aparam + 0.5}),
            outputs=("energy",),
        )
        with pytest.raises(ValueError, match="aparam"):
            session.predict(
                replace(frames, conditions={"fparam": fparam}), outputs=outputs
            )

    assert not np.isclose(expected["energy"][0], expected["energy"][1])
    assert not np.allclose(expected["energy"], changed["energy"])
    for name, value in expected.items():
        np.testing.assert_allclose(
            actual.outputs[name], value, atol=1e-11, rtol=1e-11, equal_nan=False
        )
    np.testing.assert_allclose(
        actual.features["descriptor"], descriptor["descriptor"], atol=1e-11, rtol=1e-11
    )


def test_missing_frame_parameter_belongs_to_each_model() -> None:
    """A shared input retains its missing row and its explicitly measured zero."""
    positions = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    parameter = ObservedValues(np.array([[np.nan], [0.0]]), frame_present=[False, True])
    frames = AtomicFrames(
        np.stack([positions] * 2),
        np.array([0, 1]),
        type_map=("O", "H"),
        conditions={"fparam": parameter},
    )
    energies = []
    for default in (0.25, -0.5):
        definition = energy_model_params()
        definition["fitting_net"].update(numb_aparam=0, default_fparam=[default])
        model = get_model(definition).eval()
        complete = replace(frames, conditions={"fparam": np.array([[default], [0.0]])})
        with infer.open_session(model, device="cpu") as session:
            expected = session.predict(complete, outputs=("energy",))
            actual = session.predict(frames, outputs=("energy",), batch_size=1)
        np.testing.assert_allclose(
            actual["energy"],
            expected["energy"],
            atol=1e-11,
            rtol=1e-11,
            equal_nan=False,
        )
        energies.append(actual["energy"])
    assert not np.isclose(energies[0][0], energies[1][0])
    np.testing.assert_allclose(energies[0][1], energies[1][1], atol=1e-11)


def test_channel_width_cannot_broadcast() -> None:
    """Each explicit value must supply the entire two-channel vector."""
    definition = energy_model_params()
    definition["fitting_net"].update(numb_aparam=2, numb_fparam=2)
    model = get_model(definition).eval()
    frames = AtomicFrames(
        np.stack([np.eye(3)] * 2),
        np.array([0, 1, 0]),
        type_map=("O", "H"),
    )
    conditions = {"fparam": np.ones((2, 2)), "aparam": np.ones((2, 3, 2))}
    with infer.open_session(model, device="cpu") as session:
        for name, values in conditions.items():
            invalid = {**conditions, name: values[..., :1]}
            with pytest.raises(ValueError, match=name):
                session.predict(
                    replace(frames, conditions=invalid), outputs=("energy",)
                )


def test_charge_and_multiplicity_condition_the_descriptor() -> None:
    """The backbone reads each electronic state, even without a fitting request."""
    definition = deployment_config()
    definition["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    model = get_model(definition).cpu().eval()
    states = np.array([[-100.0, 0.0], [99.0, 99.0], [0.0, 1.0]])
    frames = AtomicFrames(
        np.stack([np.eye(3)] * 3),
        np.array([0, 1, 0]),
        type_map=("O", "H"),
        conditions={"charge_spin": states},
    )
    with infer.open_session(model, device="cpu") as session:
        assert session.default_values["charge_spin"] == (0, 1)
        assert session.cutoff == model.get_rcut() and session.bounded_neighbors
        descriptor = session.predict(frames, features=("descriptor",), batch_size=2)
        default = session.predict(
            replace(frames, conditions={}), features=("descriptor",)
        )
        actual = descriptor["descriptor"]
        assert torch.from_numpy(actual).dtype == session.descriptor_dtype
        assert not np.allclose(actual[0], actual[1])
        np.testing.assert_allclose(actual[2], default["descriptor"][2])
        invalid = states.copy()
        invalid[2, 0] = 1.0 + 1e-9
        with pytest.raises(ValueError, match="charge"):
            session.predict(
                replace(frames, conditions={"charge_spin": invalid}),
                features=("descriptor",),
                batch_size=2,
            )

        identity = session.state_digest()
        model.get_descriptor().default_chg_spin[:] = states[0].tolist()
        assert session.state_digest() != identity
        changed = session.predict(
            replace(frames, conditions={}), features=("descriptor",)
        )
        np.testing.assert_allclose(changed["descriptor"][2], actual[0])
        explicit = session.predict(frames, features=("descriptor",))
        np.testing.assert_allclose(explicit["descriptor"], actual)
