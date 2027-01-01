# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional Hessian labels and frame order in dataset evaluation."""

from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest

from deepmd.data import (
    open_dataset,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.infer import (
    Session,
    evaluate_dataset,
    open_session,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.models.dpa4c import (
    water_model,
)
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
)


def test_dp_test_optional_hessian(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluate selected labels and preserve the atom order on both axes."""
    params = water_model(precision="float64")
    params["type_map"] = ["H", "O"]
    path = tmp_path / "model.pt"
    _save_pt_checkpoint(get_model(params), params, str(path))
    types = np.array([1, 0, 1])
    system = tmp_path / "data"
    system.mkdir()
    with open_session(path) as dp:
        (system / "nopbc").touch()
        np.savetxt(system / "type.raw", types, fmt="%d")
        # Consecutive Hessians can have different force availability.
        # A second labeled run checks detail ordering across missing frames.
        offsets = [None, 1, 2, 3, None, 4, 5]
        references = []
        for index, offset in enumerate(offsets):
            folder = system / f"set.{index:03d}"
            folder.mkdir()
            coords = np.array([[0.0, 0.0, 0.0, 1.0, 0.2 * index, 0.0, -0.4, 1.3, 0.1]])
            np.save(folder / "coord.npy", coords)
            if offset is not None:
                prediction = dp.predict(
                    AtomicFrames(coords.reshape(1, 3, 3), types),
                    outputs=("force", "hessian"),
                )
                force, matrix = prediction["force"], prediction["hessian"]
                references.append((matrix + offset).reshape(9, 9))
                np.save(folder / "hessian.npy", references[-1].reshape(1, -1))
                if offset in (1, 3):
                    np.save(folder / "force.npy", force + offset)

        detail = system / "test.h.out"
        for budget in (81, 1_000_000):
            detail.write_text("stale\n")
            monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", str(budget))
            with (
                open_dataset(system) as data,
                mock.patch.object(
                    Session, "predict", autospec=True, side_effect=Session.predict
                ) as evaluate,
            ):
                errors = evaluate_dataset(dp, data, detail_file=system / "test").metrics
            assert [
                "hessian" in call.kwargs["outputs"]
                for call in evaluate.call_args_list
                for _ in range(call.args[1].nframes)
            ] == [offset is not None for offset in offsets]
            for key, value, count in (
                ("mae_f", 2.0, 18),
                ("rmse_f", np.sqrt(5), 18),
                ("mae_h", 3.0, 405),
                ("rmse_h", np.sqrt(11), 405),
            ):
                np.testing.assert_allclose(errors[key].value, value)
                assert errors[key].weight == count
            rows = np.genfromtxt(detail, names=True, skip_header=2)
            np.testing.assert_equal(rows["frame"], np.repeat([1, 2, 3, 5, 6], 81))
            np.testing.assert_equal(rows["row"], np.tile(np.repeat(np.arange(9), 9), 5))
            np.testing.assert_equal(rows["column"], np.tile(np.arange(9), 45))
            reference, prediction = rows["data_h"], rows["pred_h"]
            np.testing.assert_allclose(reference, np.stack(references).ravel())
            np.testing.assert_allclose(
                reference - prediction, np.repeat([1, 2, 3, 4, 5], 81)
            )
