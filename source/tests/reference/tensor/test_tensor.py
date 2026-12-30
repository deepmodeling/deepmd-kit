# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare tensor values and dipole derivatives with fixed periodic predictions."""

import json
from pathlib import (
    Path,
)

import pytest

REFERENCE = Path(__file__).parent


@pytest.mark.parametrize("task", ["dipole", "polar"])
def test_tensor_prediction(task: str) -> None:
    """Preserve site order and image contributions for both neighbor sources."""
    import torch

    from deepmd.pt_expt.export.archive import (
        decode_model_record,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_model,
    )
    from deepmd.pt_expt.runtime.env import (
        DEVICE,
    )

    record = decode_model_record((REFERENCE / f"{task}.json").read_text())
    model = deserialize_model(record).to(DEVICE).eval()
    case = json.loads((REFERENCE / "case.json").read_text())
    coord = torch.tensor(case["coord"], dtype=torch.float64, device=DEVICE)
    box = torch.tensor(case["box"], dtype=torch.float64, device=DEVICE)
    atype = torch.tensor(case["atype"], device=DEVICE)
    mapping = torch.tensor(case["mapping"], device=DEVICE)
    shifts = torch.tensor(case["shifts"], dtype=coord.dtype, device=DEVICE)
    nlist = torch.tensor(case["nlist"], device=DEVICE)

    local = model(coord[None], atype[None], box[None], do_atomic_virial=True)
    extended = model.forward_lower(
        (coord[mapping] + shifts @ box)[None],
        atype[mapping][None],
        nlist[None],
        mapping[None],
        do_atomic_virial=True,
    )
    for result, derivatives in (
        (local, ("force", "atom_virial")),
        (extended, ("extended_force", "extended_virial")),
    ):
        assert result["mask"][0].tolist() == case["mask"]
        keys = [task, f"global_{task}"]
        if task == "dipole":
            keys.extend(("virial", *derivatives))
        for key in keys:
            actual = result[key][0]
            if key in derivatives:
                actual = actual.transpose(0, 1)
            elif key in ("polar", "global_polar"):
                actual = actual.flatten(-2)
            expected = torch.tensor(case[key], dtype=torch.float64, device=DEVICE)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-11)
