# SPDX-License-Identifier: LGPL-3.0-or-later
"""AOTInductor profile selection and compilation retry policy."""

from unittest import (
    mock,
)

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.programs.contract import (
    CUDAFreezeProfile,
)
from deepmd.export import (
    aoti,
)


def test_hybrid_freeze_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The widest trace and the most conservative fusion policy win independently."""
    leaf = {
        "type": "se_e2_a",
        "sel": [4],
        "rcut": 4.0,
        "rcut_smth": 3.5,
        "neuron": [4, 8],
        "axis_neuron": 2,
    }
    model = get_model(
        {
            "type_map": ["H"],
            "descriptor": {"type": "hybrid", "list": [leaf.copy(), leaf.copy()]},
            "fitting_net": {"neuron": [4]},
        }
    )
    children = model.atomic_model.descriptor.descrpt_list
    tuned = CUDAFreezeProfile(
        sample_atoms=127, realize_opcount_threshold=30, autotune_gemm=True
    )
    prepare = mock.Mock(return_value=tuned)
    monkeypatch.setattr(children[0], "prepare_cuda_freeze", prepare, raising=False)
    assert aoti.prepare_cuda_freeze(model) == CUDAFreezeProfile(sample_atoms=127)
    prepare.assert_called_once_with()

    children[1] = children[0]
    prepare.reset_mock()
    shared = torch.nn.ModuleList([model.atomic_model.descriptor, children[0]])
    assert aoti.prepare_cuda_freeze(shared) == tuned
    prepare.assert_called_once_with()

    # A different trace size alone does not opt the model into GEMM tuning.
    prepare.return_value = CUDAFreezeProfile(sample_atoms=19)
    assert not aoti.prepare_cuda_freeze(model).autotune_gemm


@pytest.mark.parametrize("wrapped", [False, True])
def test_gemm_epilogue_retry(monkeypatch: pytest.MonkeyPatch, wrapped: bool) -> None:
    """A failed epilogue retries once with the same GEMM candidates."""
    from torch._inductor import (
        exc,
    )

    if wrapped:
        failure = exc.InductorError(AssertionError("range"), None)
    else:
        failure = exc.CppWrapperCodegenError("epilogue")
    compiler = mock.Mock(side_effect=[failure, None])
    monkeypatch.setattr("torch._inductor.aoti_compile_and_package", compiler)
    options = {
        "epilogue_fusion": True,
        "max_autotune_gemm": True,
        "max_autotune_gemm_backends": "ATEN,TRITON",
    }
    monkeypatch.setattr(
        torch._C._aoti.AOTIModelPackageLoader,
        "load_metadata_from_package",
        lambda path, name: {"AOTI_DEVICE_KEY": "cuda"},
    )
    aoti.compile_lower_package(None, "unused.pt2", options, device="cuda")
    assert [call.kwargs["inductor_configs"] for call in compiler.call_args_list] == [
        options,
        {**options, "epilogue_fusion": False},
    ]
    assert options["epilogue_fusion"]


@pytest.mark.parametrize(
    "failure", [RuntimeError("invalid package"), AssertionError("inputs")]
)
def test_gemm_epilogue_does_not_retry_packaging(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    compiler = mock.Mock(side_effect=failure)
    monkeypatch.setattr("torch._inductor.aoti_compile_and_package", compiler)
    with pytest.raises(type(failure)) as caught:
        aoti.compile_lower_package(
            None, "unused.pt2", {"epilogue_fusion": True}, device="cuda"
        )
    assert caught.value is failure
    compiler.assert_called_once()
