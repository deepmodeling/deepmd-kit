# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise parameter shorthand through the pt_expt DeepEval adapter."""

from unittest import (
    mock,
)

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


@pytest.mark.parametrize(
    ("method", "dispatch"),
    [
        ("eval", "_eval_model"),
        ("eval_descriptor", "_prepare_nlist_inputs"),
        ("eval_fitting_last_layer", "_prepare_nlist_inputs"),
    ],
)
def test_parameter_shorthand_before_dispatch(method: str, dispatch: str) -> None:
    """Each route expands shared parameters before dispatch or reshaping."""
    backend = _backend("se_e2_a")
    nframes = len(_COORDS)
    with mock.patch.object(backend, dispatch, wraps=getattr(backend, dispatch)) as call:
        result = getattr(backend, method)(
            _COORDS, None, _TYPES, fparam=_FPARAM, aparam=_APARAM
        )

    call.assert_called_once()
    np.testing.assert_array_equal(
        call.call_args.args[3], np.tile(_FPARAM, (nframes, 1))
    )
    np.testing.assert_array_equal(
        call.call_args.args[4], np.tile(_APARAM, (nframes, 1, 1))
    )
    if method == "eval":
        assert result.keys() == {"energy_redu", "energy_derv_r", "energy_derv_c_redu"}


@pytest.mark.parametrize("use_forced_batch", [False, True])
def test_eval_embedding_standardizes_parameter_shorthand(
    use_forced_batch: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embedding route must normalize shorthand before batching and lowering."""
    nframes, natoms, _ = _COORDS.shape
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(natoms))
    backend = _backend("dpa1", auto_batch_size=use_forced_batch)
    atomic_model = backend._dpmodel.atomic_model
    expected_batches = [1, 1] if use_forced_batch else [nframes]

    def evaluate(
        fparam: np.ndarray, aparam: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with mock.patch.object(
            atomic_model,
            "forward_common_embedding_graph",
            wraps=atomic_model.forward_common_embedding_graph,
        ) as forward:
            result = backend.eval_embedding(
                _COORDS, None, _TYPES, fparam=fparam, aparam=aparam, dtype="fp64"
            )
        calls = forward.call_args_list
        assert [len(call.args[0].n_node) for call in calls] == expected_batches
        assert all(call.kwargs["charge_spin"] is None for call in calls)
        np.testing.assert_array_equal(
            np.concatenate([call.kwargs["fparam"].numpy() for call in calls]),
            np.broadcast_to(fparam, (nframes, 2)),
        )
        np.testing.assert_array_equal(
            np.concatenate([call.kwargs["aparam"].numpy() for call in calls]),
            np.broadcast_to(aparam, (nframes, natoms, 1)).reshape(-1, 1),
        )
        return result

    for aparam in (_APARAM, np.array([0.7])):
        reference = evaluate(
            np.tile(_FPARAM, (nframes, 1)),
            np.broadcast_to(aparam, (nframes, natoms, 1)).copy(),
        )
        shorthand = evaluate(_FPARAM, aparam)
        for actual, expected in zip(shorthand, reference, strict=True):
            np.testing.assert_allclose(actual, expected)
        assert not np.allclose(shorthand[0][0], shorthand[0][1])
        assert not np.allclose(shorthand[1][0, 0], shorthand[1][0, 1])

    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        backend.eval_embedding(
            _COORDS, None, _TYPES, fparam=_FPARAM[:1], aparam=_APARAM, dtype="fp64"
        )
