# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment fixture selection and native reference values."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from tests.cases.reference.inference.values import (
    inference_reference,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
    write_expected_ref,
)
from tests.support.deployment.energy import long_range as gen_dpa4c_long_range
from tests.support.deployment.spin import virtual_spin as gen_spin

_DPA3 = ("deeppot_dpa3_spin.pt2", "deeppot_dpa3_spin_mpi.pt2")
_BASE = "deeppot_dpa_spin.pt2"
_DEVIATION = "deeppot_dpa_spin_md1.pt2"


@pytest.mark.native_cpu_ci
def test_spin_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The chosen spin models supply independent native references and domain plans."""
    from deepmd import (
        deploy,
        infer,
    )

    # The SDK generator compiles these models separately. Capture the actual
    # sources and selection policy, then evaluate the selected weights here.
    models = {}
    domain = set()

    def collect(
        model: torch.nn.Module, destination: str | Path, *, accept: object = None
    ) -> None:
        path = Path(destination)
        assert path.parent == tmp_path and path.name not in models
        models[path.name] = model
        if accept is not None:
            domain.add(path.name)

    open_session = infer.open_session

    def predict(path: Path) -> infer.Session:
        return open_session(models[path.name], device="cpu")

    monkeypatch.setenv("DEEPMD_TEST_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(deploy, "freeze", collect)
    monkeypatch.setattr(infer, "open_session", predict)

    gen_spin.main(task="dpa3")
    assert set(models) == set(_DPA3)
    assert domain == {_DPA3[1]}
    for index, name in enumerate(_DPA3):
        descriptor = models[name].backbone_model.get_descriptor()
        assert descriptor.use_loc_mapping is (index == 0)
    gen_spin.main(task="base")
    assert set(models) == {_BASE, *_DPA3}
    gen_spin.main(task="deviation")
    assert set(models) == {_BASE, _DEVIATION, *_DPA3}
    for model in models.values():
        assert "spin" in model.input_specs
        assert {"atom_virial", "force_mag"} <= model.output_specs.keys()

    # Compare the values actually written in native atom order with the
    # independent PBC and isolated-frame predictions.
    sections = read_expected_ref(tmp_path / "deeppot_dpa_spin.expected")
    assert set(sections) == {"pbc", "nopbc"}
    for section, fields in sections.items():
        expected = inference_reference()["spin"][section]
        for field, output in (
            ("expected_e", "atomic_energy"),
            ("expected_f", "force"),
            ("expected_fm", "force_mag"),
            ("expected_tot_v", "virial"),
            ("expected_atom_v", "atomic_virial"),
        ):
            np.testing.assert_allclose(
                fields[field], expected[output], rtol=0, atol=1e-10
            )


def test_compressed_fixtures_require_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVICE", "cpu")
    with pytest.raises(ValueError, match="requires a CUDA device"):
        gen_dpa4c_long_range.main(task="compressed")


def test_reference_rejects_nonfinite_fields(tmp_path: Path) -> None:
    path = tmp_path / "model.expected"
    fields = {"zero": np.zeros(1), "empty": np.empty(0)}
    write_expected_ref(path, {"gas": fields}, __file__)
    for invalid in (np.inf, np.nan):
        with pytest.raises(ValueError, match=r"gas.*virial\[1\]"):
            write_expected_ref(
                path, {"gas": {"virial": np.array([0.0, invalid])}}, __file__
            )
    np.testing.assert_equal(read_expected_ref(path), {"gas": fields})
