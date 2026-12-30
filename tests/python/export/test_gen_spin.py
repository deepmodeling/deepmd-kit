# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-spin fixture generation, reuse and native reference values."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.deployment.generators import (
    gen_spin,
)
from ...cases.deployment.generators.gen_common import (
    _inference_reference,
)
from ...cases.paths import (
    DEPLOYMENT_INPUTS,
)

_DPA3 = ("deeppot_dpa3_spin.pt2", "deeppot_dpa3_spin_mpi.pt2")
_BASE = "deeppot_dpa_spin.pt2"
_DEVI = "deeppot_dpa_spin_md0.pt2"


@pytest.mark.parametrize("reuse", [False, True])
def test_spin_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reuse: bool
) -> None:
    """Both producer schedules deliver the same reference data to the native tests."""
    pytest.importorskip("torch")
    from deepmd import (
        infer,
    )
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
    )
    from deepmd.execution.programs.archive import (
        archive_extra_files,
        read_archive,
        write_pt2_entries,
    )
    from deepmd.export import (
        serialization,
    )
    from deepmd.export.metadata import (
        archive_metadata,
    )

    # Exercise the production records and the eager evaluation of their
    # weights. Compiling the native programs belongs to the SDK build.
    def export(path: str, record: dict, *, do_atomic_virial: bool) -> None:
        assert not Path(path).exists()
        metadata = archive_metadata(deserialize_export_model(record))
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

    if reuse:
        with pytest.raises(ValueError, match="mutually exclusive"):
            gen_spin.main(dpa3_only=True, reuse_model_devi=True)
        gen_spin.main(dpa3_only=True)
        assert {path.name for path in tmp_path.iterdir()} == set(_DPA3)
        source = tmp_path / _DEVI
        with pytest.raises(FileNotFoundError, match=_DEVI):
            gen_spin.main(reuse_model_devi=True)
        # Equal shapes with independently seeded weights cannot be reused.
        other = load_dp_model(str(DEPLOYMENT_INPUTS / "deeppot_dpa_spin_md1.yaml"))
        export(str(source), other, do_atomic_virial=True)
        with pytest.raises(ValueError, match="architecture or weights"):
            gen_spin.main(reuse_model_devi=True)
        assert not (tmp_path / _BASE).exists()
        source.unlink()
        original = load_dp_model(str(DEPLOYMENT_INPUTS / "deeppot_dpa_spin.yaml"))
        export(str(source), original, do_atomic_virial=True)
        for missing in _DPA3:
            pending = (tmp_path / missing).rename(tmp_path / "pending")
            with pytest.raises(FileNotFoundError, match=missing):
                gen_spin.main(reuse_model_devi=True)
            pending.rename(tmp_path / missing)

    gen_spin.main(reuse_model_devi=reuse)
    if reuse:
        assert (tmp_path / _BASE).read_bytes() == (tmp_path / _DEVI).read_bytes()
    for name in (_BASE, *_DPA3):
        records = read_archive(str(tmp_path / name))
        assert records.metadata["do_atomic_virial"]
        assert records.metadata["spin_scheme"] == "deepspin"
        assert records.metadata["has_comm_artifact"] is (name == _DPA3[1])

    # Compare the values actually written in native atom order with the
    # independent PBC and isolated-frame predictions.
    lines = iter((tmp_path / "deeppot_dpa_spin.expected").read_text().splitlines())
    for section in ("pbc", "nopbc"):
        assert next(line for line in lines if line.startswith("[")) == f"[{section}]"
        expected = _inference_reference()["spin"][section]
        for field, output in (
            ("expected_e", "atomic_energy"),
            ("expected_f", "force"),
            ("expected_fm", "force_mag"),
            ("expected_tot_v", "virial"),
            ("expected_atom_v", "atomic_virial"),
        ):
            name, size = next(lines).split()
            assert name == field
            values = [float(next(lines)) for _ in range(int(size))]
            np.testing.assert_allclose(values, expected[output], rtol=0, atol=1e-10)
