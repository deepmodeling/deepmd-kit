# SPDX-License-Identifier: LGPL-3.0-or-later
"""Label dpdata systems through the installed driver plugin."""

from unittest.mock import (
    Mock,
)

import dpdata
import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    VIRIAL,
    ModelOutputs,
    QuantitySpec,
)
from tests.cases.data.paths import (
    REFERENCE,
)

_MODEL = REFERENCE / "pt_expt" / "hybrid.pt"


def _system() -> dpdata.LabeledSystem:
    """Two configurations of C-N-C with reversed names and an unused element."""
    return dpdata.LabeledSystem(
        data={
            "coords": np.array(
                [
                    [[0, 0, 0], [1.25, 0, 0], [0, 1.1, 0.1]],
                    [[0, 0, 0], [1.2, 0, 0], [0.2, 1.3, 0]],
                ]
            ),
            "cells": np.array([np.eye(3) * 5, np.eye(3) * 8]),
            "orig": np.zeros(3),
            "atom_names": ["N", "C", "Xe"],
            "atom_numbs": [1, 2, 0],
            "atom_types": np.array([1, 0, 1]),
            "energies": np.full(2, 11.0),
            "forces": np.full((2, 3, 3), 12.0),
            "virials": np.full((2, 3, 3), 13.0),
        }
    )


def test_label_in_input_order() -> None:
    """The input, first labeling and subsequent labeling are independent."""
    system = _system()
    system.data["charge"] = np.arange(6).reshape(2, 3)
    first = system.predict(_MODEL, driver="dp")
    with infer.open_session(_MODEL) as session:
        second = system.predict(session, driver="dp")
        for i, (positions, cell) in enumerate(
            zip(system["coords"], system["cells"], strict=True)
        ):
            expected = session.predict(
                AtomicFrames(positions, [0, 1, 0], cell=cell, pbc=True),
                outputs=("energy", "force", "virial"),
            )
            for labels in (first, second):
                np.testing.assert_allclose(labels["energies"][i], expected["energy"][0])
                np.testing.assert_allclose(labels["forces"][i], expected["force"][0])
                np.testing.assert_allclose(labels["virials"][i], expected["virial"][0])
    second["atom_names"][0] = "O"
    for name in (
        "coords",
        "cells",
        "atom_types",
        "charge",
        "energies",
        "forces",
        "virials",
    ):
        second[name][...] = -1
        assert not np.shares_memory(second[name], first[name])
        assert not np.shares_memory(second[name], system[name])
    assert first["atom_names"] == system["atom_names"] == ["N", "C", "Xe"]
    for name in ("coords", "cells", "atom_types", "charge"):
        np.testing.assert_array_equal(first[name], system[name])
    np.testing.assert_array_equal(system["energies"], 11)
    np.testing.assert_array_equal(system["forces"], 12)
    np.testing.assert_array_equal(system["virials"], 13)


def test_geometry_only() -> None:
    """A failure on a second system leaves the first system's labels intact."""
    system = _system()
    nitrogen = system.remove_atom_names("C")
    nitrogen.data["nopbc"] = True
    nitrogen["cells"][:] = 0
    systems = dpdata.MultiSystems(system, nitrogen)
    with infer.open_session(_MODEL) as session:
        labeled = systems.predict(session, driver="dp")
        assert labeled[1]["forces"].shape == (2, 1, 3)
        for name, value in (
            ("real_atom_types", np.array([[0], [1]])),
            ("charge", np.zeros((2, 1))),
            ("charge_spin", np.array([[0, 1], [1, 2]])),
            ("multiplicity", np.array([1, 2])),
            ("fparam", np.ones((2, 1))),
            ("aparam", np.ones((2, 1, 1))),
            ("magnetic_moments", np.zeros((2, 1, 3))),
        ):
            systems[1].data[name] = value
            with pytest.raises(ValueError, match=rf"session\.predict.*{name}"):
                systems.predict(session, driver="dp")
            np.testing.assert_array_equal(systems[0]["energies"], 11)
            np.testing.assert_array_equal(systems[1].data.pop(name), value)
        system["atom_names"][0] = "O"
        with pytest.raises(ValueError, match="O"):
            system.predict(session, driver="dp")


@pytest.mark.parametrize(
    ("force_spec", "missing"),
    [(FORCE, True), (QuantitySpec(("atom", "xyz"), "Ha/bohr"), False)],
)
def test_unusable_force(force_spec: QuantitySpec, missing: bool) -> None:
    """A missing force row or incompatible unit prevents publishing labels."""
    system = _system()
    session = Mock(spec=infer.Session)
    session.predict.return_value = ModelOutputs(
        {
            "energy": np.zeros(2),
            "force": np.zeros((2, 3, 3)),
            "virial": np.zeros((2, 3, 3)),
        },
        {"energy": ENERGY, "force": force_spec, "virial": VIRIAL},
        {"force": np.array([[True, True, True], [True, not missing, True]])},
    )
    with pytest.raises(ValueError, match="force"):
        system.predict(session, driver="dp")
    np.testing.assert_array_equal(system["forces"], 12)
