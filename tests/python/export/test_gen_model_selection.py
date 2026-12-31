# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment fixture selection and native reference values."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.deployment.expected import (
    read_expected_ref,
)
from ...cases.deployment.generators import (
    gen_dpa4c_long_range,
    gen_spin,
)
from ...cases.deployment.generators.gen_common import (
    _inference_reference,
)

_DPA3 = ("deeppot_dpa3_spin.pt2", "deeppot_dpa3_spin_mpi.pt2")
_BASE = "deeppot_dpa_spin.pt2"


def test_spin_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Separate exports deliver the expected archives and native reference data."""
    pytest.importorskip("torch")
    from deepmd import (
        infer,
    )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
    )
    from deepmd.execution.programs.archive import (
        archive_extra_files,
        read_archive,
        write_pt2_entries,
    )
    from deepmd.execution.programs.metadata import (
        program_metadata,
    )
    from deepmd.export import (
        serialization,
    )

    # Exercise the production records and the eager evaluation of their
    # weights. Compiling the native programs belongs to the SDK build.
    def export(path: str, record: dict, *, do_atomic_virial: bool) -> None:
        assert not Path(path).exists()
        metadata = program_metadata(deserialize_export_model(record))
        metadata["do_atomic_virial"] = do_atomic_virial
        files, _ = archive_extra_files(record, metadata)
        write_pt2_entries(path, files, {})

    potential = infer.DeepPot
    monkeypatch.setenv("DEEPMD_TEST_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(gen_spin, "prepare_runtime", lambda: None)
    monkeypatch.setattr(serialization, "deserialize_to_file", export)
    monkeypatch.setattr(
        infer,
        "DeepPot",
        lambda path: potential(read_archive(path).model_record(), device="cpu"),
    )

    gen_spin.main(task="dpa3")
    assert {path.name for path in tmp_path.iterdir()} == set(_DPA3)
    gen_spin.main(task="base")
    assert {path.name for path in tmp_path.glob("*.pt2")} == {_BASE, *_DPA3}
    for name in (_BASE, *_DPA3):
        records = read_archive(str(tmp_path / name))
        assert records.metadata["do_atomic_virial"]
        assert records.metadata["spin_scheme"] == "deepspin"
        assert records.metadata["has_comm_artifact"] is (name == _DPA3[1])

    # Compare the values actually written in native atom order with the
    # independent PBC and isolated-frame predictions.
    sections = read_expected_ref(tmp_path / "deeppot_dpa_spin.expected")
    assert set(sections) == {"pbc", "nopbc"}
    for section, fields in sections.items():
        expected = _inference_reference()["spin"][section]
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
    monkeypatch.setenv("DP_VARIANT", "cpu")
    with pytest.raises(ValueError, match="requires DP_VARIANT=cuda"):
        gen_dpa4c_long_range.main(task="compressed")
