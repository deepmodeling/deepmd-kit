# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise parameter shorthand through the pt_expt DeepEval adapter."""

import numpy as np
import pytest

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)

_COORDS = np.array(
    [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
    ]
)
_TYPES = np.array([0, 1, 0], dtype=np.int32)
_FPARAM = np.array([0.25, -0.5])
_APARAM = np.array([[0.1], [0.2], [0.3]])


def _backend(descriptor: str, *, auto_batch_size: bool = False) -> DeepEval:
    model = get_model(
        {
            "type_map": ["Ni", "O"],
            "descriptor": {
                "type": descriptor,
                "sel": [8, 6] if descriptor == "se_e2_a" else 14,
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "seed": 17,
            },
            "fitting_net": {
                "neuron": [8, 8],
                "numb_fparam": 2,
                "numb_aparam": 1,
                "seed": 17,
            },
        }
    )
    return DeepEval(
        model,
        DeepPot._energy_output_def(),
        auto_batch_size=auto_batch_size,
        device="cpu",
    )


def test_eval_parameter_shorthand() -> None:
    """Shared parameters produce the same energy and derivatives as explicit rows."""
    backend = _backend("se_e2_a")
    args = _COORDS, None, _TYPES
    shared = {"fparam": _FPARAM, "aparam": _APARAM}
    per_frame = {
        "fparam": np.tile(_FPARAM, (len(_COORDS), 1)),
        "aparam": np.tile(_APARAM, (len(_COORDS), 1, 1)),
    }
    shorthand = backend.eval(*args, **shared)
    expanded = backend.eval(*args, **per_frame)
    assert shorthand.keys() == {"energy_redu", "energy_derv_r", "energy_derv_c_redu"}
    for key, value in shorthand.items():
        np.testing.assert_allclose(value, expanded[key], err_msg=key)
    for evaluate in (backend.eval_descriptor, backend.eval_fitting_last_layer):
        np.testing.assert_allclose(
            evaluate(*args, **shared), evaluate(*args, **per_frame)
        )
    with pytest.raises(ValueError, match="aparam is required"):
        backend.eval_descriptor(*args, fparam=_FPARAM)


def test_eval_embedding_standardizes_parameter_shorthand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The full batch and single-frame batches preserve shared and distinct inputs."""
    nframes, natoms, _ = _COORDS.shape
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(natoms))
    full = _backend("dpa1")
    split = _backend("dpa1", auto_batch_size=True)
    args = _COORDS, None, _TYPES

    def check_parameters(fparam: np.ndarray, aparam: np.ndarray) -> np.ndarray:
        reference = full.eval_embedding(
            *args,
            fparam=np.broadcast_to(fparam, (nframes, 2)).copy(),
            aparam=np.broadcast_to(aparam, (nframes, natoms, 1)).copy(),
            dtype="fp64",
        )
        params = {"fparam": fparam, "aparam": aparam}
        desc = split.eval_descriptor(*args, **params)
        atomic = split.eval_fitting_last_layer(*args, **params)
        for result in (
            full.eval_embedding(*args, **params, dtype="fp64"),
            split.eval_embedding(*args, **params, dtype="fp64"),
            (desc, atomic, atomic.sum(axis=1)),
        ):
            for actual, expected in zip(result, reference, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert not np.allclose(desc[0], desc[1])
        assert not np.allclose(atomic[0, 0], atomic[0, 1])
        return atomic

    shared = check_parameters(_FPARAM, _APARAM)
    check_parameters(_FPARAM, np.array([0.7]))
    # Change only the frame parameter in frame zero and only atomic parameters
    # in frame one. Both must reach the fitting network.
    varied = check_parameters(
        np.stack([-_FPARAM, _FPARAM]), np.stack([_APARAM, -_APARAM])
    )
    for frame in range(nframes):
        assert not np.allclose(shared[frame], varied[frame])

    # A full-graph descriptor does not consume fitting parameters.
    np.testing.assert_allclose(
        split.eval_descriptor(*args),
        full.eval_descriptor(*args, fparam=_FPARAM, aparam=_APARAM),
    )
    with pytest.raises(ValueError, match="fparam is required"):
        split.eval_embedding(*args, aparam=_APARAM)
    with pytest.raises(ValueError, match="aparam is required"):
        split.eval_embedding(*args, fparam=_FPARAM)
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        split.eval_embedding(*args, fparam=_FPARAM[:1], aparam=_APARAM)
