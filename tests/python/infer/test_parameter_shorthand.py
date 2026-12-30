# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check frame and site parameters before and after automatic batching."""

from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.config.factory import get_model as get_reference_model
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.infer import (
    DeepEval,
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


def _config(descriptor: str, dim_aparam: int = 1) -> dict:
    return {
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
            "numb_aparam": dim_aparam,
            "seed": 17,
        },
    }


def _backend(descriptor: str, *, auto_batch_size: bool = False) -> DeepEval:
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    return DeepEval(
        get_model(_config(descriptor)), auto_batch_size=auto_batch_size, device="cpu"
    )


def test_batch_views_and_parameter_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared inputs stay views until the current batch is selected."""
    params = _config("se_e2_a", dim_aparam=2)
    path = str(tmp_path / "model.dp")
    save_dp_model(path, {"model": get_reference_model(params).serialize()})
    atoms = len(_TYPES)
    full = DeepEval(path, auto_batch_size=False)
    split = DeepEval(path, auto_batch_size=atoms)
    inputs = _COORDS, np.tile(np.eye(3) * 10, (2, 1, 1)), _TYPES
    site = np.arange(atoms * 2, dtype=float).reshape(atoms, 2) / 10
    fparam = np.stack((_FPARAM, -_FPARAM))
    aparam = np.stack((site, site + 0.35))
    actual = split.predict(*inputs, fparam=fparam, aparam=aparam, output="energy")
    expected = full.predict(*inputs, fparam=fparam, aparam=aparam, output="energy")
    np.testing.assert_allclose(
        actual["energy"], expected["energy"], rtol=1e-10, atol=1e-10
    )
    assert not np.allclose(actual["energy"][0], actual["energy"][1])

    for invalid, message in (
        ("fparam", "wrong size of frame param"),
        ("aparam", "wrong size of atomic param"),
    ):
        data = {"fparam": fparam, "aparam": aparam, invalid: np.zeros(3)}
        with pytest.raises(RuntimeError, match=message):
            split.predict(*inputs, **data)

    evaluate = split.session._eval_model
    frames = []

    def check_views(
        coords: np.ndarray,
        cells: np.ndarray,
        types: np.ndarray,
        fp: np.ndarray,
        ap: np.ndarray,
        keys: tuple[str, ...],
    ) -> dict[str, Any]:
        frames.append(len(coords))
        assert np.shares_memory(fp, _FPARAM) and not fp.flags.writeable
        assert np.shares_memory(ap, site) and not ap.flags.writeable
        return evaluate(coords, cells, types, fp, ap, keys)

    monkeypatch.setattr(split.session, "_eval_model", check_views)
    for shared in (site, site[0]):
        actual = split.predict(*inputs, fparam=_FPARAM, aparam=shared)
        expected = full.predict(
            *inputs,
            fparam=np.tile(_FPARAM, (2, 1)),
            aparam=np.broadcast_to(shared, (2, atoms, 2)).copy(),
        )
        assert actual.keys() == expected.keys() == {"energy", "force", "virial"}
        for name in actual:
            np.testing.assert_allclose(
                actual[name], expected[name], rtol=1e-10, atol=1e-10
            )
    assert frames == [1, 1, 1, 1]


def test_eval_parameter_shorthand() -> None:
    """Shared parameters produce the same energy and derivatives as explicit rows."""
    backend = _backend("se_e2_a")
    args = _COORDS, None, _TYPES
    shorthand = backend.predict(*args, fparam=_FPARAM.tolist(), aparam=_APARAM.tolist())
    expanded = backend.predict(
        *args,
        fparam=np.tile(_FPARAM, (len(_COORDS), 1)),
        aparam=np.tile(_APARAM, (len(_COORDS), 1, 1)),
    )
    assert shorthand.keys() == {"energy", "force", "virial"}
    for key, value in shorthand.items():
        np.testing.assert_allclose(value, expanded[key], err_msg=key)


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_eval_embedding_standardizes_parameter_shorthand(
    descriptor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The full batch and single-frame batches preserve shared and distinct inputs."""
    nframes, natoms, _ = _COORDS.shape
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(natoms))
    full = _backend(descriptor)
    split = _backend(descriptor, auto_batch_size=True)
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

    if descriptor == "dpa1":
        # A full-graph descriptor does not consume fitting parameters.
        np.testing.assert_allclose(
            split.eval_descriptor(*args),
            full.eval_descriptor(*args, fparam=_FPARAM, aparam=_APARAM),
        )
    else:
        with pytest.raises(ValueError, match="aparam is required"):
            split.eval_descriptor(*args, fparam=_FPARAM)
    with pytest.raises(ValueError, match="fparam is required"):
        split.eval_embedding(*args, aparam=_APARAM)
    with pytest.raises(ValueError, match="aparam is required"):
        split.eval_embedding(*args, fparam=_FPARAM)
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        split.eval_embedding(*args, fparam=_FPARAM[:1], aparam=_APARAM)
