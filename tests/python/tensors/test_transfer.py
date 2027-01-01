# SPDX-License-Identifier: LGPL-3.0-or-later
import warnings

import numpy as np
import pytest
import torch

from deepmd.tensors.device import (
    resolve_device,
)
from deepmd.tensors.transfer import (
    host_tensor,
    to_torch_tensor,
)


def test_execution_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit index overrides the local rank and must refer to a visible GPU."""
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == torch.device("cpu")
    monkeypatch.setenv("DEVICE", "cuda")
    with pytest.raises(RuntimeError, match=r"cuda.*unavailable"):
        resolve_device()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert resolve_device() == torch.device("cuda:1")
    assert resolve_device("cuda") == torch.device("cuda:0")
    monkeypatch.setenv("DEVICE", "cuda:0")
    assert resolve_device() == torch.device("cuda:0")
    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="cuda:256"):
        resolve_device("cuda:256")
    with pytest.raises(ValueError, match="meta"):
        resolve_device("meta")


def test_explicit_mps(
    monkeypatch: pytest.MonkeyPatch, mps_target: torch.device
) -> None:
    """Apple GPU selection is explicit, independent of CUDA and the rank."""
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == torch.device("cpu")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("DEVICE", "mps")
    assert resolve_device() == mps_target
    assert resolve_device("cpu") == torch.device("cpu")
    for transfer in (host_tensor, to_torch_tensor):
        for device in (mps_target, "mps"):
            with pytest.raises(ValueError, match=r"transfer.*float64.*MPS"):
                transfer(np.ones(2), device=device)
    with pytest.raises(ValueError, match="mps:1"):
        resolve_device("mps:1")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(RuntimeError, match="PYTORCH_ENABLE_MPS_FALLBACK"):
        resolve_device()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"mps.*unavailable"):
        resolve_device(torch.device("mps:0"))


def test_host_tensor_storage() -> None:
    """Borrow Torch-compatible arrays and normalize unsupported host views."""
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    staged = host_tensor(arr, device="cpu")
    assert staged.dtype == torch.float32 and staged.data_ptr() == arr.ctypes.data
    strided = arr[:, ::2]
    view = host_tensor(strided, device="cpu")
    assert view.data_ptr() == strided.ctypes.data
    np.testing.assert_array_equal(view.numpy(), strided)
    reversed_rows = arr[::-1]
    np.testing.assert_array_equal(
        host_tensor(reversed_rows, device="cpu").numpy(), reversed_rows
    )
    column = np.ndarray((6, 1), dtype=arr.dtype, buffer=arr, strides=(4, 1))
    packed = host_tensor(column, device="cpu")
    assert packed.data_ptr() == column.ctypes.data
    np.testing.assert_array_equal(packed.numpy(), column)

    ro, be = np.broadcast_to(arr[:1], (2, 3)), arr.astype(">f4")[::-1][1:2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ro_t, be_t = host_tensor(ro, device="cpu"), host_tensor(be, device="cpu")
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert ro_t.dtype == be_t.dtype == torch.float32
    np.testing.assert_array_equal(ro_t.numpy(), ro)
    np.testing.assert_array_equal(be_t.numpy(), be)
